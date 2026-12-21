"""Rattle-native training layer: Rattle is the source of truth.

Gurvir, Dec 20, 2026: "Cant we train in rattle rather than python?"

Honest state of the world:

- Rattle upstream is a research preview: dependently-typed contracts
  (``ensures``), x86-64 Linux, no registry, no GPU backend, no tensor
  library, no autodiff.  Nothing can train on a GPU *inside* Rattle
  today, and this module does not claim otherwise.
- What CAN be Rattle-native today is everything that decides what
  training means: the dataset contract, model shape, loss, optimizer,
  held-out gate, checkpoint format, and promotion/rollback verdict.
  Those live in a ``.rt`` spec (``rattle-train/src/lib.rt``) with
  ``ensures`` clauses, mirrored by pure verdict functions here.
- Python becomes a generated executor only: ``transpile_pytorch``
  emits the PyTorch GPU script (the current ``gpu_max_human.py``
  shape) deterministically from the spec.  Hand-editing the generated
  script is a bug; change the spec and regenerate.  A spec hash is
  stamped into every generated file and receipt.
- Inference weights come back as JSON lists and run in the stdlib
  factory (``forward`` below): no torch in the app path.
- A small stdlib smoke trainer implements the same teacher / ridge /
  MLP-Adam math at tiny scale, proving the spec is executable and
  the gate verdicts are real without a GPU.  It is a proof harness,
  not a training backend: pure Python is orders of magnitude slower
  than the generated GPU executor.

Path to a native Rattle GPU backend (not built, not claimed):
1. Rattle tensor/ndarray types with shape contracts (ensures on dims).
2. Autodiff as a contract-checked graph rewrite (reverse mode).
3. Codegen: Rattle -> PTX/CUDA or SPIR-V kernels for matmul/elementwise,
   fused AdamW; deterministic reduction order for reproducibility.
4. Checkpoint/weights format already defined here carries over, so
   promoted weights stay valid when the backend swaps.
Until then: spec in Rattle, execution generated, gates enforced here.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

# ---------------------------------------------------------------- spec


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset contract. Teacher is analytic/synthetic, licence-clean."""

    teacher: str = "analytic_synthetic_licence_clean"
    input_dim: int = 18          # 12 latent + 2 local + 4 expression
    output_dim: int = 80         # 8 children x 10 floats
    train_n: int = 262_144
    heldout_divisor: int = 5     # held-out = train_n // 5, disjoint stream
    seed_base: int = 1000        # seed = seed_base * round + region_i
    student_renders_allowed: bool = False  # never train on student output


@dataclass(frozen=True)
class ModelSpec:
    architecture: str = "mlp_silu_2hidden"
    hidden_sweep: tuple[int, ...] = (24, 48, 96, 192)
    activation: str = "silu"
    output_standardized: bool = True


@dataclass(frozen=True)
class LossSpec:
    kind: str = "mse_standardized"
    baseline: str = "ridge_closed_form"
    ridge_lambda: float = 1e-3


@dataclass(frozen=True)
class OptimizerSpec:
    kind: str = "adamw"
    lr_sweep: tuple[float, ...] = (3e-3, 2e-3, 1e-3, 7e-4)
    weight_decay: float = 1e-4
    schedule: str = "cosine_annealing"
    epochs: int = 60
    batch_size: int = 8192
    amp: bool = True
    data_parallel: bool = True


@dataclass(frozen=True)
class GateSpec:
    """Held-out promotion gate. Mirrors lib.rt ensures clauses."""

    max_rmse_vs_ridge: float = 0.90
    max_rmse_vs_incumbent: float = 0.97
    zero_violations_required: bool = True


@dataclass(frozen=True)
class CheckpointSpec:
    filename: str = "checkpoint.json"
    receipt_filename: str = "gpu_max_receipt.json"
    weights_format: str = "json_lists_stdlib"
    resume: bool = True


@dataclass(frozen=True)
class TrainSpec:
    """One Rattle training program. Defaults reproduce gpu_max exactly."""

    name: str = "rattle_human_gpu_max"
    regions: tuple[str, ...] = (
        "hair", "eye", "nose", "lips", "ear", "skin_collar",
        "neural_cloth", "neural_skin", "neural_bible",
        "neural_calibration", "neural_text", "neural_code",
        "neural_vision", "factory_gepa", "factory_routing_heal",
        "distillation_quant", "arch_search",
    )
    hours: float = 11.0
    dataset: DatasetSpec = field(default_factory=DatasetSpec)
    model: ModelSpec = field(default_factory=ModelSpec)
    loss: LossSpec = field(default_factory=LossSpec)
    optimizer: OptimizerSpec = field(default_factory=OptimizerSpec)
    gate: GateSpec = field(default_factory=GateSpec)
    checkpoint: CheckpointSpec = field(default_factory=CheckpointSpec)

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def spec_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def validate(self) -> list[str]:
        """Contract checks mirrored from lib.rt ensures. Empty = valid."""
        errs: list[str] = []
        d, m, o, g = self.dataset, self.model, self.optimizer, self.gate
        if not self.regions:
            errs.append("regions must be non-empty")
        if len(set(self.regions)) != len(self.regions):
            errs.append("regions must be unique")
        if d.input_dim <= 0 or d.output_dim <= 0:
            errs.append("input/output dims must be positive")
        if d.train_n <= 0 or d.heldout_divisor <= 1:
            errs.append("train_n positive and heldout_divisor > 1 required")
        if d.student_renders_allowed:
            errs.append("training on student renders is forbidden")
        if len(m.hidden_sweep) != len(o.lr_sweep):
            errs.append("hidden_sweep and lr_sweep must pair up")
        if any(h <= 0 for h in m.hidden_sweep):
            errs.append("hidden sizes must be positive")
        if any(lr <= 0 for lr in o.lr_sweep):
            errs.append("learning rates must be positive")
        if o.epochs <= 0 or o.batch_size <= 0:
            errs.append("epochs and batch_size must be positive")
        if not (0 < g.max_rmse_vs_ridge <= 1):
            errs.append("gate max_rmse_vs_ridge must be in (0, 1]")
        if not (0 < g.max_rmse_vs_incumbent <= 1):
            errs.append("gate max_rmse_vs_incumbent must be in (0, 1]")
        if self.hours <= 0:
            errs.append("hours must be positive")
        return errs


DEFAULT_SPEC = TrainSpec()

# ------------------------------------------------- verdict core (.rt mirror)
# These pure functions mirror rattle-train/src/lib.rt one-for-one, the
# same pattern as rattle-anything: Rattle specifies, harness mirrors,
# research-preview toolchain does not compile it yet.


def promotion_is_allowed(
    rmse: float,
    ridge_rmse: float,
    incumbent_rmse: float | None,
    violations: int,
    spec: TrainSpec = DEFAULT_SPEC,
) -> bool:
    """ensures promote: rmse <= 0.90*ridge AND <= 0.97*incumbent (if any)
    AND zero violations. Default-deny on non-positive ridge."""
    if ridge_rmse <= 0 or rmse < 0:
        return False
    if spec.gate.zero_violations_required and violations != 0:
        return False
    if rmse > spec.gate.max_rmse_vs_ridge * ridge_rmse:
        return False
    if incumbent_rmse is not None and rmse > spec.gate.max_rmse_vs_incumbent * incumbent_rmse:
        return False
    return True


def checkpoint_is_valid(rounds: int, regions_done: int, spec_hash_matches: bool) -> bool:
    return rounds > 0 and regions_done > 0 and spec_hash_matches


@dataclass
class Checkpoint:
    spec_hash: str
    round: int = 0
    best: dict[str, dict[str, Any]] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def apply_candidate(
        self,
        region: str,
        rmse: float,
        ridge_rmse: float,
        weights: Any,
        violations: int = 0,
        spec: TrainSpec = DEFAULT_SPEC,
    ) -> dict[str, Any]:
        """Promote or roll back one candidate; always returns a receipt."""
        incumbent = self.best.get(region, {}).get("rmse")
        allowed = promotion_is_allowed(rmse, ridge_rmse, incumbent, violations, spec)
        rec = {
            "region": region, "rmse": rmse, "ridge": ridge_rmse,
            "ratio": (rmse / ridge_rmse) if ridge_rmse else None,
            "incumbent_rmse": incumbent, "violations": violations,
            "promote": allowed,
            "action": "promoted" if allowed else "rolled_back",
            "spec_hash": self.spec_hash,
        }
        self.history.append(rec)
        if allowed:
            self.best[region] = {**rec, "weights": weights}
        return rec

    def to_json(self) -> str:
        return json.dumps(
            {"spec_hash": self.spec_hash, "round": self.round,
             "best": self.best, "history": self.history},
            sort_keys=True,
        )


# ------------------------------------------------------------ .rt emitter


def emit_rattle(spec: TrainSpec = DEFAULT_SPEC) -> str:
    """Emit the .rt spec. Deterministic: same spec, same bytes."""
    errs = spec.validate()
    if errs:
        raise ValueError(f"invalid TrainSpec: {errs}")
    d, m, o, g, c = spec.dataset, spec.model, spec.optimizer, spec.gate, spec.checkpoint
    regions = ", ".join(f'"{r}"' for r in spec.regions)
    hidden = ", ".join(str(h) for h in m.hidden_sweep)
    lrs = ", ".join(repr(lr) for lr in o.lr_sweep)
    return f'''#![targets("x86_64-linux")]

// Rattle Train verdict + spec core, written in Rattle (.rt).
// GENERATED from TrainSpec "{spec.name}" -- spec_hash {spec.spec_hash()}
// Rattle is the source of truth for what training means; the PyTorch
// GPU script and stdlib inference weights are generated executors.
// Research-preview toolchain does not compile this yet; the factory
// harness mirrors every ensures clause (software_factory/rattle_train.py).
// @assumed(review-by: 2027-01-20) No native Rattle GPU/autodiff backend yet.

pub const SPEC_NAME: &str = "{spec.name}";
pub const SPEC_HASH: &str = "{spec.spec_hash()}";
pub const HOURS: f64 = {spec.hours!r};
pub const REGIONS: &[&str] = &[{regions}];

// Dataset contract: analytic/synthetic teacher, licence-clean,
// held-out stream disjoint, never train on student renders.
pub const TEACHER: &str = "{d.teacher}";
pub const INPUT_DIM: u32 = {d.input_dim};
pub const OUTPUT_DIM: u32 = {d.output_dim};
pub const TRAIN_N: u32 = {d.train_n};
pub const HELDOUT_DIVISOR: u32 = {d.heldout_divisor};
pub const SEED_BASE: u32 = {d.seed_base};
pub const STUDENT_RENDERS_ALLOWED: bool = {str(d.student_renders_allowed).lower()};

// Model + loss + optimizer contract.
pub const ARCHITECTURE: &str = "{m.architecture}";
pub const HIDDEN_SWEEP: &[u32] = &[{hidden}];
pub const ACTIVATION: &str = "{m.activation}";
pub const LOSS: &str = "{spec.loss.kind}";
pub const BASELINE: &str = "{spec.loss.baseline}";
pub const RIDGE_LAMBDA: f64 = {spec.loss.ridge_lambda!r};
pub const OPTIMIZER: &str = "{o.kind}";
pub const LR_SWEEP: &[f64] = &[{lrs}];
pub const WEIGHT_DECAY: f64 = {o.weight_decay!r};
pub const SCHEDULE: &str = "{o.schedule}";
pub const EPOCHS: u32 = {o.epochs};
pub const BATCH_SIZE: u32 = {o.batch_size};
pub const AMP: bool = {str(o.amp).lower()};
pub const DATA_PARALLEL: bool = {str(o.data_parallel).lower()};

// Held-out gate + checkpoint contract.
pub const GATE_MAX_RMSE_VS_RIDGE: f64 = {g.max_rmse_vs_ridge!r};
pub const GATE_MAX_RMSE_VS_INCUMBENT: f64 = {g.max_rmse_vs_incumbent!r};
pub const ZERO_VIOLATIONS_REQUIRED: bool = {str(g.zero_violations_required).lower()};
pub const CHECKPOINT_FILE: &str = "{c.filename}";
pub const RECEIPT_FILE: &str = "{c.receipt_filename}";
pub const WEIGHTS_FORMAT: &str = "{c.weights_format}";

#[total]
pub fn promotion_is_allowed(
    rmse_milli: u32,
    ridge_rmse_milli: u32,
    incumbent_rmse_milli: u32,
    violations: u32,
) -> bool
    ensures promote {{
        result ≡ true →
            ridge_rmse_milli > 0 ∧
            violations ≡ 0 ∧
            rmse_milli * 100 ≤ ridge_rmse_milli * {int(round(g.max_rmse_vs_ridge * 100))} ∧
            (incumbent_rmse_milli ≡ 0 ∨
             rmse_milli * 100 ≤ incumbent_rmse_milli * {int(round(g.max_rmse_vs_incumbent * 100))})
    }}
    ensures default_deny {{
        ridge_rmse_milli ≡ 0 ∨ violations > 0 → result ≡ false
    }}
{{
    ridge_rmse_milli > 0 && violations == 0
        && rmse_milli * 100 <= ridge_rmse_milli * {int(round(g.max_rmse_vs_ridge * 100))}
        && (incumbent_rmse_milli == 0
            || rmse_milli * 100 <= incumbent_rmse_milli * {int(round(g.max_rmse_vs_incumbent * 100))})
}}

#[total]
pub fn checkpoint_is_valid(
    rounds: u32,
    regions_done: u32,
    spec_hash_matches: bool,
) -> bool
    ensures valid {{
        result ≡ true →
            rounds > 0 ∧ regions_done > 0 ∧ spec_hash_matches ≡ true
    }}
    ensures default_deny {{
        rounds ≡ 0 ∨ regions_done ≡ 0 ∨ spec_hash_matches ≡ false
            → result ≡ false
    }}
{{
    rounds > 0 && regions_done > 0 && spec_hash_matches
}}
'''


def parse_rattle(source: str) -> TrainSpec:
    """Parse an emitted .rt spec back. Round-trip must be exact."""
    def s(name: str) -> str:
        m = re.search(rf'pub const {name}: &str = "([^"]*)";', source)
        if not m:
            raise ValueError(f"missing const {name}")
        return m.group(1)

    def num(name: str, cast: type) -> Any:
        m = re.search(rf"pub const {name}: (?:u32|f64) = ([0-9.eE+-]+);", source)
        if not m:
            raise ValueError(f"missing const {name}")
        return cast(m.group(1))

    def boolean(name: str) -> bool:
        m = re.search(rf"pub const {name}: bool = (true|false);", source)
        if not m:
            raise ValueError(f"missing const {name}")
        return m.group(1) == "true"

    def str_list(name: str) -> tuple[str, ...]:
        m = re.search(rf"pub const {name}: &\[&str\] = &\[(.*?)\];", source)
        if not m:
            raise ValueError(f"missing const {name}")
        return tuple(re.findall(r'"([^"]*)"', m.group(1)))

    def num_list(name: str, cast: type) -> tuple[Any, ...]:
        m = re.search(rf"pub const {name}: &\[.*?\] = &\[(.*?)\];", source)
        if not m:
            raise ValueError(f"missing const {name}")
        return tuple(cast(v.strip()) for v in m.group(1).split(",") if v.strip())

    spec = TrainSpec(
        name=s("SPEC_NAME"),
        regions=str_list("REGIONS"),
        hours=num("HOURS", float),
        dataset=DatasetSpec(
            teacher=s("TEACHER"), input_dim=num("INPUT_DIM", int),
            output_dim=num("OUTPUT_DIM", int), train_n=num("TRAIN_N", int),
            heldout_divisor=num("HELDOUT_DIVISOR", int),
            seed_base=num("SEED_BASE", int),
            student_renders_allowed=boolean("STUDENT_RENDERS_ALLOWED"),
        ),
        model=ModelSpec(
            architecture=s("ARCHITECTURE"),
            hidden_sweep=num_list("HIDDEN_SWEEP", int),
            activation=s("ACTIVATION"),
        ),
        loss=LossSpec(kind=s("LOSS"), baseline=s("BASELINE"),
                      ridge_lambda=num("RIDGE_LAMBDA", float)),
        optimizer=OptimizerSpec(
            kind=s("OPTIMIZER"), lr_sweep=num_list("LR_SWEEP", float),
            weight_decay=num("WEIGHT_DECAY", float), schedule=s("SCHEDULE"),
            epochs=num("EPOCHS", int), batch_size=num("BATCH_SIZE", int),
            amp=boolean("AMP"), data_parallel=boolean("DATA_PARALLEL"),
        ),
        gate=GateSpec(
            max_rmse_vs_ridge=num("GATE_MAX_RMSE_VS_RIDGE", float),
            max_rmse_vs_incumbent=num("GATE_MAX_RMSE_VS_INCUMBENT", float),
            zero_violations_required=boolean("ZERO_VIOLATIONS_REQUIRED"),
        ),
        checkpoint=CheckpointSpec(
            filename=s("CHECKPOINT_FILE"), receipt_filename=s("RECEIPT_FILE"),
            weights_format=s("WEIGHTS_FORMAT"),
        ),
    )
    if s("SPEC_HASH") != spec.spec_hash():
        raise ValueError("spec hash mismatch: .rt was hand-edited or corrupted")
    return spec


# ------------------------------------------------- PyTorch transpiler

_TORCH_TEMPLATE = '''#!/usr/bin/env python3
"""GENERATED by software_factory.rattle_train -- DO NOT HAND-EDIT.
Rattle spec "{name}" spec_hash {spec_hash}
Source of truth: rattle-train/src/lib.rt (TrainSpec). Change the spec
and regenerate. Python/PyTorch here is a generated GPU executor only;
dataset/model/loss/optimizer/gate/checkpoint are Rattle contracts.
Teacher analytic/synthetic licence-clean, never student renders.
Gate: promote only RMSE <= {gate_ridge}x ridge AND <= {gate_inc}x incumbent.
Usage Kaggle (2xT4):  python gpu_max_human.py --hours {hours} --out /kaggle/working
Usage Colab L4/G4:    python gpu_max_human.py --hours {hours} --out /content/drive/MyDrive/rattle-gpu
Resume: rerun same command; {ckpt} in --out resumes round counter.
"""
import argparse, json, math, os, subprocess, time

SPEC_HASH = "{spec_hash}"
REGIONS = {regions!r}
SWEEP = {sweep!r}
INPUT_DIM = {input_dim}
OUTPUT_DIM = {output_dim}
TRAIN_N = {train_n}
HELDOUT_DIVISOR = {heldout_divisor}
SEED_BASE = {seed_base}
EPOCHS = {epochs}
BATCH_SIZE = {batch_size}
WEIGHT_DECAY = {weight_decay!r}
RIDGE_LAMBDA = {ridge_lambda!r}
GATE_MAX_RMSE_VS_RIDGE = {gate_ridge!r}
GATE_MAX_RMSE_VS_INCUMBENT = {gate_inc!r}

def log_gpu(tag):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader"], text=True, timeout=10).strip()
    except Exception as e:
        out = f"no nvidia-smi ({{e}})"
    print(f"[gpu {{tag}}] {{out}}", flush=True)
    return out

def teacher(x, region):
    """Analytic fine-detail teacher. x: (N,INPUT_DIM) latent+local+expression.
    Returns (N,OUTPUT_DIM) 8 children x 10 floats, mirroring Anchor-MoE."""
    import torch
    z, u, v, e = x[:, :12], x[:, 12:13], x[:, 13:14], x[:, 14:18]
    base = torch.sin(z @ torch.arange(1, 13, device=x.device, dtype=x.dtype).view(12, 1) * 0.37 + region)
    cols = []
    for k in range(8):
        ph = 0.6 * k + region
        off = torch.tanh(base * 0.4 + torch.sin(u * (3 + k) + ph) * 0.3 + e[:, :1] * 0.2)
        rad = 0.2 + 0.15 * torch.sigmoid(torch.cos(v * (2 + k) + ph) + z[:, k % 12:k % 12 + 1] * 0.3)
        csg = torch.tanh(torch.sin((u + v) * (4 + k) + ph) + e[:, 1:2] * 0.5)
        opt = torch.sigmoid(base * 0.2 + k * 0.1)
        cols += [off, off * 0.7, off * 0.5, rad, rad * 0.8, rad * 0.6, csg,
                 opt, opt * 0.9, 1 - opt]
    return torch.cat(cols, dim=1)

def ridge_rmse(Xtr, Ytr, Xte, Yte, lam=RIDGE_LAMBDA):
    import torch
    Xa = torch.cat([Xtr, torch.ones(len(Xtr), 1, device=Xtr.device)], 1)
    Xb = torch.cat([Xte, torch.ones(len(Xte), 1, device=Xte.device)], 1)
    A = Xa.T @ Xa + lam * torch.eye(Xa.shape[1], device=Xa.device)
    W = torch.linalg.solve(A, Xa.T @ Ytr)
    return float(torch.sqrt(torch.mean((Xb @ W - Yte) ** 2)))

def train_expert(region, hidden, lr, epochs, n, dev, seed):
    import torch, torch.nn as nn
    g = torch.Generator(device="cpu").manual_seed(seed)
    X = torch.randn(n, INPUT_DIM, generator=g).to(dev)
    Xte = torch.randn(n // HELDOUT_DIVISOR, INPUT_DIM, generator=g).to(dev)
    Y, Yte = teacher(X, region), teacher(Xte, region)
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(INPUT_DIM, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, OUTPUT_DIM)).to(dev)
    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    bs = BATCH_SIZE
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                pred = net(X[idx])
                loss = torch.mean(((pred - Y[idx]) / ys) ** 2)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
    with torch.no_grad():
        rmse = float(torch.sqrt(torch.mean((net(Xte) - Yte) ** 2)))
    core = net.module if hasattr(net, "module") else net
    weights = [p.detach().cpu().tolist() for p in core.parameters()]
    return rmse, ridge_rmse(X, Y, Xte, Yte), weights

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default={hours!r})
    ap.add_argument("--out", default=".")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {{torch.__version__}} device {{dev}} gpus {{torch.cuda.device_count()}} spec {{SPEC_HASH}}", flush=True)
    log_gpu("start")
    ckpt_path = os.path.join(a.out, "{ckpt}")
    state = {{"round": 0, "best": {{}}, "history": [], "spec_hash": SPEC_HASH}}
    if os.path.exists(ckpt_path):
        state = json.load(open(ckpt_path))
        assert state.get("spec_hash") in (None, SPEC_HASH), "checkpoint spec mismatch: regenerate or fresh out dir"
        print(f"resumed round {{state['round']}}", flush=True)
    deadline = time.time() + (60 if a.smoke else a.hours * 3600)
    sweep = SWEEP if not a.smoke else SWEEP[:1]
    n = 4096 if a.smoke else TRAIN_N
    epochs = 3 if a.smoke else EPOCHS
    while time.time() < deadline:
        state["round"] += 1
        for region_i, region in enumerate(REGIONS):
            for hidden, lr in sweep:
                if time.time() >= deadline: break
                t0 = time.time()
                rmse, ridge, weights = train_expert(
                    region_i, hidden, lr, epochs, n, dev,
                    seed=SEED_BASE * state["round"] + region_i)
                incumbent = state["best"].get(region, {{}}).get("rmse")
                promote = bool(ridge and rmse <= GATE_MAX_RMSE_VS_RIDGE * ridge
                               and (incumbent is None
                                    or rmse <= GATE_MAX_RMSE_VS_INCUMBENT * incumbent))
                rec = {{"round": state["round"], "region": region, "hidden": hidden,
                       "lr": lr, "rmse": rmse, "ridge": ridge,
                       "ratio": rmse / ridge if ridge else None,
                       "incumbent_rmse": incumbent, "promote": promote,
                       "action": "promoted" if promote else "rolled_back",
                       "spec_hash": SPEC_HASH,
                       "seconds": round(time.time() - t0, 2)}}
                state["history"].append(rec)
                print(json.dumps(rec), flush=True)
                if promote:
                    state["best"][region] = {{**rec, "weights": weights}}
                json.dump(state, open(ckpt_path, "w"))
                log_gpu(f"r{{state['round']}} {{region}} h{{hidden}}")
        if a.smoke: break
    summary = {{r: {{k: v for k, v in b.items() if k != "weights"}}
               for r, b in state["best"].items()}}
    json.dump({{"summary": summary, "rounds": state["round"],
               "spec_hash": SPEC_HASH,
               "teacher": "analytic_synthetic_licence_clean",
               "gate": "promote only rmse<={gate_ridge}x ridge and <={gate_inc}x incumbent"}},
              open(os.path.join(a.out, "{receipt}"), "w"), indent=2)
    log_gpu("end")
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def transpile_pytorch(spec: TrainSpec = DEFAULT_SPEC) -> str:
    """Generate the PyTorch GPU executor from the Rattle spec.

    Deterministic: same spec -> identical bytes.  Equivalent in shape
    and constants to the hand-written gpu_max_human.py it replaces;
    the one deliberate upgrade is the incumbent gate (<=0.97x) and
    spec-hash checkpoint guard, both from the Rattle contract.
    """
    errs = spec.validate()
    if errs:
        raise ValueError(f"invalid TrainSpec: {errs}")
    return _TORCH_TEMPLATE.format(
        name=spec.name, spec_hash=spec.spec_hash(), hours=spec.hours,
        regions=list(spec.regions),
        sweep=list(zip(spec.model.hidden_sweep, spec.optimizer.lr_sweep)),
        input_dim=spec.dataset.input_dim, output_dim=spec.dataset.output_dim,
        train_n=spec.dataset.train_n, heldout_divisor=spec.dataset.heldout_divisor,
        seed_base=spec.dataset.seed_base, epochs=spec.optimizer.epochs,
        batch_size=spec.optimizer.batch_size,
        weight_decay=spec.optimizer.weight_decay,
        ridge_lambda=spec.loss.ridge_lambda,
        gate_ridge=spec.gate.max_rmse_vs_ridge,
        gate_inc=spec.gate.max_rmse_vs_incumbent,
        ckpt=spec.checkpoint.filename, receipt=spec.checkpoint.receipt_filename,
    )


def generated_constants(source: str) -> dict[str, Any]:
    """Extract spec constants from a generated script (equivalence check)."""
    out: dict[str, Any] = {}
    for name in ("SPEC_HASH", "REGIONS", "SWEEP", "INPUT_DIM", "OUTPUT_DIM",
                 "TRAIN_N", "HELDOUT_DIVISOR", "SEED_BASE", "EPOCHS",
                 "BATCH_SIZE", "WEIGHT_DECAY", "RIDGE_LAMBDA",
                 "GATE_MAX_RMSE_VS_RIDGE", "GATE_MAX_RMSE_VS_INCUMBENT"):
        m = re.search(rf"^{name} = (.+)$", source, re.M)
        if not m:
            raise ValueError(f"generated script missing {name}")
        out[name] = eval(m.group(1), {"__builtins__": {}}, {})  # literals only
    return out


def check_generated_equivalence(spec: TrainSpec, source: str) -> list[str]:
    """Generated executor must carry exactly the spec. Empty = equivalent."""
    errs: list[str] = []
    try:
        compile(source, "<generated gpu executor>", "exec")
    except SyntaxError as e:  # pragma: no cover - template bug guard
        return [f"generated script does not compile: {e}"]
    c = generated_constants(source)
    expect = {
        "SPEC_HASH": spec.spec_hash(), "REGIONS": list(spec.regions),
        "SWEEP": list(zip(spec.model.hidden_sweep, spec.optimizer.lr_sweep)),
        "INPUT_DIM": spec.dataset.input_dim, "OUTPUT_DIM": spec.dataset.output_dim,
        "TRAIN_N": spec.dataset.train_n,
        "HELDOUT_DIVISOR": spec.dataset.heldout_divisor,
        "SEED_BASE": spec.dataset.seed_base, "EPOCHS": spec.optimizer.epochs,
        "BATCH_SIZE": spec.optimizer.batch_size,
        "WEIGHT_DECAY": spec.optimizer.weight_decay,
        "RIDGE_LAMBDA": spec.loss.ridge_lambda,
        "GATE_MAX_RMSE_VS_RIDGE": spec.gate.max_rmse_vs_ridge,
        "GATE_MAX_RMSE_VS_INCUMBENT": spec.gate.max_rmse_vs_incumbent,
    }
    for k, v in expect.items():
        if c[k] != v:
            errs.append(f"{k}: generated {c[k]!r} != spec {v!r}")
    for needle in ("nn.SiLU", "AdamW", "CosineAnnealingLR", "DataParallel",
                   "GATE_MAX_RMSE_VS_INCUMBENT * incumbent", "rolled_back"):
        if needle not in source:
            errs.append(f"generated script missing {needle}")
    return errs


# ------------------------------------------- stdlib inference + smoke train


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x)) if x > -30 else 0.0


def forward(weights: Sequence[Any], x: Sequence[float]) -> list[float]:
    """Stdlib inference for exported JSON weights (app path, no torch).

    weights = [W1, b1, W2, b2, W3, b3] as nested lists, PyTorch layout
    (out x in).  SiLU hidden layers, linear output -- spec architecture.
    """
    if len(weights) != 6:
        raise ValueError("expected 6 weight tensors [W1,b1,W2,b2,W3,b3]")
    h = list(x)
    for layer in range(3):
        W, b = weights[2 * layer], weights[2 * layer + 1]
        out = []
        for row, bias in zip(W, b):
            acc = bias + sum(w * v for w, v in zip(row, h))
            out.append(_silu(acc) if layer < 2 else acc)
        h = out
    return h


def teacher_row(x: Sequence[float], region: int) -> list[float]:
    """Pure-Python mirror of the generated teacher (same formula)."""
    base = math.sin(sum(x[i] * (i + 1) for i in range(12)) * 0.37 + region)
    u, v, e0, e1 = x[12], x[13], x[14], x[15]
    cols: list[float] = []
    for k in range(8):
        ph = 0.6 * k + region
        off = math.tanh(base * 0.4 + math.sin(u * (3 + k) + ph) * 0.3 + e0 * 0.2)
        rad = 0.2 + 0.15 / (1.0 + math.exp(-(math.cos(v * (2 + k) + ph) + x[k % 12] * 0.3)))
        csg = math.tanh(math.sin((u + v) * (4 + k) + ph) + e1 * 0.5)
        opt = 1.0 / (1.0 + math.exp(-(base * 0.2 + k * 0.1)))
        cols += [off, off * 0.7, off * 0.5, rad, rad * 0.8, rad * 0.6,
                 csg, opt, opt * 0.9, 1 - opt]
    return cols


def _solve(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Gaussian elimination, multiple RHS. Small systems only."""
    n, m = len(A), len(B[0])
    M = [row[:] + B[i][:] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [v - f * w for v, w in zip(M[r], M[col])]
    return [row[n:n + m] for row in M]


def ridge_rmse_stdlib(X: list[list[float]], Y: list[list[float]],
                      Xte: list[list[float]], Yte: list[list[float]],
                      lam: float = 1e-3) -> float:
    d = len(X[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    B = [[0.0] * len(Y[0]) for _ in range(d)]
    for x, y in zip(X, Y):
        xa = x + [1.0]
        for i in range(d):
            for j in range(d):
                A[i][j] += xa[i] * xa[j]
            for j in range(len(y)):
                B[i][j] += xa[i] * y[j]
    for i in range(d):
        A[i][i] += lam
    W = _solve(A, B)
    se, cnt = 0.0, 0
    for x, y in zip(Xte, Yte):
        xa = x + [1.0]
        for j in range(len(y)):
            pred = sum(xa[i] * W[i][j] for i in range(d))
            se += (pred - y[j]) ** 2
            cnt += 1
    return math.sqrt(se / cnt)


def smoke_train(spec: TrainSpec = DEFAULT_SPEC, region: int = 0,
                hidden: int = 24, n: int = 512, epochs: int = 30,
                lr: float = 3e-3, seed: int = 1000) -> dict[str, Any]:
    """Tiny stdlib training run proving spec math + gate without GPU.

    Deterministic.  Returns held-out RMSE, ridge RMSE, gate verdict and
    exported weights in the same JSON layout the GPU executor emits.
    """
    rng = random.Random(seed)
    din, dout = spec.dataset.input_dim, spec.dataset.output_dim
    X = [[rng.gauss(0, 1) for _ in range(din)] for _ in range(n)]
    Xte = [[rng.gauss(0, 1) for _ in range(din)]
           for _ in range(n // spec.dataset.heldout_divisor)]
    Y = [teacher_row(x, region) for x in X]
    Yte = [teacher_row(x, region) for x in Xte]
    ys = []
    for j in range(dout):
        mean = sum(y[j] for y in Y) / n
        var = sum((y[j] - mean) ** 2 for y in Y) / n
        ys.append(math.sqrt(var) + 1e-6)

    def init(fan_in: int, fan_out: int) -> list[list[float]]:
        s = math.sqrt(2.0 / fan_in)
        return [[rng.gauss(0, s) for _ in range(fan_in)] for _ in range(fan_out)]

    W1, b1 = init(din, hidden), [0.0] * hidden
    W2, b2 = init(hidden, hidden), [0.0] * hidden
    W3, b3 = init(hidden, dout), [0.0] * dout
    params: list[Any] = [W1, b1, W2, b2, W3, b3]
    # Adam state, same shapes
    def zeros_like(p: Any) -> Any:
        return [zeros_like(v) for v in p] if isinstance(p, list) else 0.0
    mt = [zeros_like(p) for p in params]
    vt = [zeros_like(p) for p in params]
    step = 0
    wd = spec.optimizer.weight_decay

    def fwd_cache(x: list[float]):
        h1_pre = [b1[i] + sum(W1[i][j] * x[j] for j in range(din)) for i in range(hidden)]
        h1 = [_silu(v) for v in h1_pre]
        h2_pre = [b2[i] + sum(W2[i][j] * h1[j] for j in range(hidden)) for i in range(hidden)]
        h2 = [_silu(v) for v in h2_pre]
        out = [b3[i] + sum(W3[i][j] * h2[j] for j in range(hidden)) for i in range(dout)]
        return h1_pre, h1, h2_pre, h2, out

    def silu_grad(v: float) -> float:
        s = 1.0 / (1.0 + math.exp(-v)) if v > -30 else 0.0
        return s * (1.0 + v * (1.0 - s))

    bs = 64
    for ep in range(epochs):
        order = list(range(n))
        rng.shuffle(order)
        cur_lr = lr * 0.5 * (1 + math.cos(math.pi * ep / max(epochs, 1)))
        for start in range(0, n, bs):
            batch = order[start:start + bs]
            grads = [zeros_like(p) for p in params]
            gW1, gb1, gW2, gb2, gW3, gb3 = grads
            for idx in batch:
                x, y = X[idx], Y[idx]
                h1_pre, h1, h2_pre, h2, out = fwd_cache(x)
                d_out = [2.0 * (out[j] - y[j]) / (ys[j] ** 2) / dout for j in range(dout)]
                for i in range(dout):
                    gb3[i] += d_out[i]
                    for j in range(hidden):
                        gW3[i][j] += d_out[i] * h2[j]
                d_h2 = [sum(d_out[i] * W3[i][j] for i in range(dout)) * silu_grad(h2_pre[j])
                        for j in range(hidden)]
                for i in range(hidden):
                    gb2[i] += d_h2[i]
                    for j in range(hidden):
                        gW2[i][j] += d_h2[i] * h1[j]
                d_h1 = [sum(d_h2[i] * W2[i][j] for i in range(hidden)) * silu_grad(h1_pre[j])
                        for j in range(hidden)]
                for i in range(hidden):
                    gb1[i] += d_h1[i]
                    for j in range(din):
                        gW1[i][j] += d_h1[i] * x[j]
            step += 1
            scale = 1.0 / len(batch)
            def adam(p: Any, g: Any, m: Any, v: Any) -> None:
                for i in range(len(p)):
                    if isinstance(p[i], list):
                        adam(p[i], g[i], m[i], v[i])
                    else:
                        grad = g[i] * scale + wd * p[i]
                        m[i] = 0.9 * m[i] + 0.1 * grad
                        v[i] = 0.999 * v[i] + 0.001 * grad * grad
                        m_hat = m[i] / (1 - 0.9 ** step)
                        v_hat = v[i] / (1 - 0.999 ** step)
                        p[i] -= cur_lr * m_hat / (math.sqrt(v_hat) + 1e-8)
            for p, g, m, v in zip(params, grads, mt, vt):
                adam(p, g, m, v)

    se = sum((forward(params, x)[j] - y[j]) ** 2
             for x, y in zip(Xte, Yte) for j in range(dout))
    rmse = math.sqrt(se / (len(Xte) * dout))
    ridge = ridge_rmse_stdlib(X, Y, Xte, Yte, spec.loss.ridge_lambda)
    return {
        "region": spec.regions[region], "hidden": hidden, "n": n,
        "epochs": epochs, "rmse": rmse, "ridge": ridge,
        "ratio": rmse / ridge if ridge else None,
        "promote": promotion_is_allowed(rmse, ridge, None, 0, spec),
        "weights": params, "spec_hash": spec.spec_hash(),
        "backend": "stdlib_smoke_proof_not_gpu",
    }


def demo() -> dict[str, Any]:
    spec = DEFAULT_SPEC
    rt = emit_rattle(spec)
    gen = transpile_pytorch(spec)
    smoke = smoke_train(spec, epochs=10)
    return {
        "spec": spec.name, "spec_hash": spec.spec_hash(),
        "regions": len(spec.regions),
        "rt_roundtrip_ok": parse_rattle(rt) == spec,
        "generated_equivalence_errors": check_generated_equivalence(spec, gen),
        "generated_bytes": len(gen.encode()),
        "smoke_rmse": smoke["rmse"], "smoke_ridge": smoke["ridge"],
        "smoke_promote": smoke["promote"],
        "trains_in_rattle_today": "spec/contracts/gate/checkpoint only; "
                                 "GPU execution is generated PyTorch",
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
