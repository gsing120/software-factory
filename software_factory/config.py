"""Configuration models, TOML loading, and environment overrides."""

from __future__ import annotations

import difflib
import os
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, TypeAlias, TypeVar

# Everything a TOML document can hold.
TomlValue: TypeAlias = "str | int | float | bool | datetime | date | time | list[TomlValue] | dict[str, TomlValue]"
FieldValue: TypeAlias = "str | int | float | bool | tuple[str, ...]"


class ConfigError(ValueError):
    """A policy file that cannot be trusted as written."""

    def __init__(self, table: str, setting: str, hint: str) -> None:
        self.table, self.setting, self.hint = table, setting, hint
        where = " ".join(part for part in (f"[{table}]" if table else "", setting) if part)
        super().__init__(f"{where} {hint}".strip())

    @property
    def key(self) -> str:
        return self.setting


def nearest(name: str, known: Iterable[str]) -> str:
    """The tail of an unknown-name message: the closest known name, or all of them."""
    names = sorted(known)
    close = difflib.get_close_matches(name, names, n=1, cutoff=0.6)
    return f" Did you mean {close[0]}?" if close else f" Known: {', '.join(names)}."


_KINDS: dict[str, tuple[type | tuple[type, ...], str]] = {
    "str": (str, "a string"),
    "bool": (bool, "true or false"),
    "int": (int, "a whole number"),
    "float": ((int, float), "a number"),
    "tuple[str, ...]": (list, "a list of strings"),
}


def typed_value(table: str, setting: str, value: TomlValue, annotation: str) -> FieldValue:
    """Check a TOML value against a field annotation. Nothing is coerced between kinds."""
    kind, label = _KINDS[annotation]
    good = isinstance(value, kind) and (annotation == "bool" or not isinstance(value, bool))
    if good and annotation == "tuple[str, ...]":
        good = all(isinstance(item, str) for item in value)
    if not good:
        raise ConfigError(table, setting, f"must be {label}, got {type(value).__name__}")
    if annotation == "float":
        return float(value)
    return tuple(value) if annotation == "tuple[str, ...]" else value


@dataclass(frozen=True)
class ModelProfile:
    """Model routing profile and cost estimates (USD per 1M tokens)."""

    tier: str
    model_id: str
    effort: str = "medium"
    max_prompt_tokens: int = 12_000
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    cache_read_cost_per_1m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "model_id": self.model_id,
            "effort": self.effort,
            "max_prompt_tokens": self.max_prompt_tokens,
            "input_cost_per_1m": self.input_cost_per_1m,
            "output_cost_per_1m": self.output_cost_per_1m,
            "cache_read_cost_per_1m": self.cache_read_cost_per_1m,
        }

    @classmethod
    def from_dict(cls, tier: str, data: dict[str, Any]) -> ModelProfile:
        return cls(
            tier=str(data.get("tier", tier)),
            model_id=str(data["model_id"]),
            effort=str(data.get("effort", "medium")),
            max_prompt_tokens=int(data.get("max_prompt_tokens", 12_000)),
            input_cost_per_1m=float(data.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(data.get("output_cost_per_1m", 0.0)),
            cache_read_cost_per_1m=float(data.get("cache_read_cost_per_1m", 0.0)),
        )


VALID_SPINES = ("none", "icm", "icm-rattle")
VALID_ROUTING_PRESETS = ("antigravity", "hybrid-claude", "claude")


def default_model_profiles() -> dict[str, ModelProfile]:
    """Default 3-tier (+ triage) Antigravity model routing profiles."""
    return {
        "orchestrator": ModelProfile(
            tier="orchestrator",
            model_id="gemini-4-neon-high",
            effort="high",
            max_prompt_tokens=24_000,
            input_cost_per_1m=1.25,
            output_cost_per_1m=10.0,
            cache_read_cost_per_1m=0.31,
        ),
        "coder": ModelProfile(
            tier="coder",
            model_id="gemini-helium-medium",
            effort="medium",
            max_prompt_tokens=12_000,
            input_cost_per_1m=0.35,
            output_cost_per_1m=2.5,
            cache_read_cost_per_1m=0.09,
        ),
        "coder_retry": ModelProfile(
            tier="coder_retry",
            model_id="gemini-helium-high",
            effort="high",
            max_prompt_tokens=14_000,
            input_cost_per_1m=0.50,
            output_cost_per_1m=3.5,
            cache_read_cost_per_1m=0.12,
        ),
        "hard": ModelProfile(
            tier="hard",
            model_id="gemini-4-carbon-high",
            effort="high",
            max_prompt_tokens=24_000,
            input_cost_per_1m=2.50,
            output_cost_per_1m=15.0,
            cache_read_cost_per_1m=0.62,
        ),
        "reviewer": ModelProfile(
            tier="reviewer",
            model_id="gemini-4-neon-high",
            effort="high",
            max_prompt_tokens=16_000,
            input_cost_per_1m=1.25,
            output_cost_per_1m=10.0,
            cache_read_cost_per_1m=0.31,
        ),
        "triage": ModelProfile(
            tier="triage",
            model_id="gemini-4-hydrogen-low",
            effort="low",
            max_prompt_tokens=6_000,
            input_cost_per_1m=0.10,
            output_cost_per_1m=0.40,
            cache_read_cost_per_1m=0.025,
        ),
    }


def get_preset_profiles(preset: str = "antigravity") -> dict[str, ModelProfile]:
    """Return model routing profiles for the selected preset.

    All model IDs are verified against ``agy models``:
    - ``antigravity``: Gemini Neon / Helium / Carbon / Hydrogen
    - ``hybrid-claude``: Gemini Neon + Helium fast path, Claude Sonnet 5.5 retries
      & cross-family cold review, Claude Opus 5.5 for hard/Rattle/contract work
    - ``claude``: Claude Sonnet 5.5 + Claude Opus 5.5 end to end
    """
    name = preset.strip().lower()
    if name == "antigravity":
        return default_model_profiles()
    if name == "hybrid-claude":
        return {
            "orchestrator": ModelProfile(
                tier="orchestrator",
                model_id="gemini-4-neon-high",
                effort="high",
                max_prompt_tokens=24_000,
                input_cost_per_1m=1.25,
                output_cost_per_1m=10.0,
                cache_read_cost_per_1m=0.31,
            ),
            "coder": ModelProfile(
                tier="coder",
                model_id="gemini-helium-medium",
                effort="medium",
                max_prompt_tokens=12_000,
                input_cost_per_1m=0.35,
                output_cost_per_1m=2.5,
                cache_read_cost_per_1m=0.09,
            ),
            "coder_retry": ModelProfile(
                tier="coder_retry",
                model_id="claude-sonnet-5-5-medium",
                effort="medium",
                max_prompt_tokens=16_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
            "hard": ModelProfile(
                tier="hard",
                model_id="claude-opus-5-5-high",
                effort="high",
                max_prompt_tokens=24_000,
                input_cost_per_1m=15.0,
                output_cost_per_1m=75.0,
                cache_read_cost_per_1m=1.50,
            ),
            "reviewer": ModelProfile(
                tier="reviewer",
                model_id="claude-sonnet-5-5-high",
                effort="high",
                max_prompt_tokens=16_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
            "reviewer_hard": ModelProfile(
                tier="reviewer_hard",
                model_id="claude-opus-5-5-high",
                effort="high",
                max_prompt_tokens=24_000,
                input_cost_per_1m=15.0,
                output_cost_per_1m=75.0,
                cache_read_cost_per_1m=1.50,
            ),
            "triage": ModelProfile(
                tier="triage",
                model_id="gemini-4-hydrogen-low",
                effort="low",
                max_prompt_tokens=6_000,
                input_cost_per_1m=0.10,
                output_cost_per_1m=0.40,
                cache_read_cost_per_1m=0.025,
            ),
        }
    if name == "claude":
        return {
            "orchestrator": ModelProfile(
                tier="orchestrator",
                model_id="claude-opus-5-5-medium",
                effort="medium",
                max_prompt_tokens=24_000,
                input_cost_per_1m=15.0,
                output_cost_per_1m=75.0,
                cache_read_cost_per_1m=1.50,
            ),
            "coder": ModelProfile(
                tier="coder",
                model_id="claude-sonnet-5-5-medium",
                effort="medium",
                max_prompt_tokens=16_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
            "coder_retry": ModelProfile(
                tier="coder_retry",
                model_id="claude-sonnet-5-5-high",
                effort="high",
                max_prompt_tokens=20_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
            "hard": ModelProfile(
                tier="hard",
                model_id="claude-opus-5-5-high",
                effort="high",
                max_prompt_tokens=24_000,
                input_cost_per_1m=15.0,
                output_cost_per_1m=75.0,
                cache_read_cost_per_1m=1.50,
            ),
            "reviewer": ModelProfile(
                tier="reviewer",
                model_id="claude-sonnet-5-5-high",
                effort="high",
                max_prompt_tokens=16_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
            "reviewer_hard": ModelProfile(
                tier="reviewer_hard",
                model_id="claude-opus-5-5-high",
                effort="high",
                max_prompt_tokens=24_000,
                input_cost_per_1m=15.0,
                output_cost_per_1m=75.0,
                cache_read_cost_per_1m=1.50,
            ),
            "triage": ModelProfile(
                tier="triage",
                model_id="claude-sonnet-5-5-low",
                effort="low",
                max_prompt_tokens=8_000,
                input_cost_per_1m=3.0,
                output_cost_per_1m=15.0,
                cache_read_cost_per_1m=0.30,
            ),
        }
    raise ValueError(f"Unknown routing preset {preset!r}; expected one of {VALID_ROUTING_PRESETS}")


@dataclass
class BudgetConfig:
    """Hard circuit breakers and concurrency caps."""

    max_total_tokens: int = 250_000
    max_cost_usd: float = 5.0
    max_wall_seconds: int = 1800
    max_attempts_per_order: int = 4
    max_helium_attempts: int = 2
    max_parallel: int = 2

    def validate(self) -> None:
        if self.max_total_tokens <= 0:
            raise ValueError("budget.max_total_tokens must be positive")
        if self.max_cost_usd <= 0:
            raise ValueError("budget.max_cost_usd must be positive")
        if self.max_wall_seconds <= 0:
            raise ValueError("budget.max_wall_seconds must be positive")
        if self.max_attempts_per_order < 1:
            raise ValueError("budget.max_attempts_per_order must be >= 1")
        if self.max_helium_attempts < 0:
            raise ValueError("budget.max_helium_attempts must be >= 0")
        if self.max_parallel < 1:
            raise ValueError("budget.max_parallel must be >= 1")


@dataclass
class GateConfig:
    """Deterministic verification commands executed after every coder run."""

    lint_cmd: str = ""
    typecheck_cmd: str = ""
    test_cmd: str = "python3 -m unittest discover -s tests -v"
    extra_cmds: tuple[str, ...] = ()
    gate_timeout_s: int = 180
    rattle_guard: bool = False
    fastlane_guard: bool = False
    ban_guard: bool = True
    ban_packs: tuple[str, ...] = ("agent-hygiene", "python-stdlib", "ts-react")
    rules_file: str = ".factory/rules.toml"
    diff_weakening_guard: bool = True
    unslop_guard: bool = False
    unslop_min_score: int = 80
    gate_cache: bool = False
    sandbox_gates: bool = False
    sandbox_network: str = "none"
    sandbox_filesystem: str = "workspace"
    sandbox_cpu_seconds: int = 30
    sandbox_memory_mb: int = 512


@dataclass
class CheckConfig:
    """``[check]``: how ``sf check`` runs."""

    typecheck: str = "auto"
    full_timeout_s: int = 1800
    strict: bool = False


@dataclass
class MemoryConfig:
    """``[memory]``: which instruction files the audit reads."""

    sources: tuple[str, ...] = ("AGENTS.md", "SKILL.md", "CONTRIBUTING.md")
    require_registration: bool = False
    judgment_cap_bps: int = 3000


@dataclass
class BrowseObscuraConfig:
    """``[browse.obscura]``: command templates for the optional engine.

    Defaults come from the upstream README (commit 508d54e) and have not been run
    against a binary; each is used only if the binary's own help confirms it.
    """

    version_argv: tuple[str, ...] = ("--version",)
    html_argv: tuple[str, ...] = ("fetch", "{url}", "--quiet", "--dump", "html")
    screenshot_argv: tuple[str, ...] = ("fetch", "{url}", "--quiet", "--screenshot", "{out}")
    pdf_argv: tuple[str, ...] = ()  # the README documents no PDF flag on the command line
    final_url_argv: tuple[str, ...] = ("fetch", "{url}", "--quiet", "--eval", "location.href")
    assets_argv: tuple[str, ...] = ("fetch", "{url}", "--quiet", "--dump", "assets")


TYPECHECK_MODES = ("auto", "required", "off")
_TIERS = ("orchestrator", "coder", "coder_retry", "hard", "reviewer", "reviewer_hard", "triage")


def _schema(cls: type, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    return {f.name: str(f.type) for f in fields(cls) if f.name not in skip}


def _read_table(
    table: str, data: TomlValue, homes: Mapping[str, Mapping[str, str]], strict: bool,
    schema: Mapping[str, str] | None = None,
) -> dict[str, FieldValue]:
    known = homes[table] if schema is None else schema
    if not isinstance(data, dict):
        raise ConfigError(table, "", "must be a table")
    out: dict[str, FieldValue] = {}
    for key, value in data.items():
        if key in known:
            out[key] = typed_value(table, key, value, known[key])
        elif strict:
            home = next((name for name, other in homes.items() if key in other), "")
            hint = (f"is not a setting in [{table}]. It belongs in [{home}]." if home
                    else f"is not a setting.{nearest(key, known)}")
            raise ConfigError(table, key, hint)
    return out


_Number = TypeVar("_Number", int, float)


def _env_number(environ: Mapping[str, str], name: str, cast: Callable[[str], _Number]) -> _Number:
    try:
        return cast(environ[name])
    except ValueError:
        raise ConfigError("", name, "must be a number") from None


def parse_factory_toml(text: str, *, strict: bool = True) -> FactoryConfig:
    """Build a config from TOML text alone: no files, no environment."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError("", "factory.toml", f"is not valid TOML: {exc}") from exc
    config = FactoryConfig._from_toml_dict(raw, strict=strict)
    config.validate()
    return config


@dataclass
class FactoryConfig:
    """Top-level configuration loaded from ``factory.toml`` and ``SF_*`` env vars."""

    mode: str = "light"
    runner: str = "agy"
    spine: str = "none"
    routing_preset: str = "antigravity"
    agy_bin: str = ""
    cmd_template: str = ""
    base_branch: str = "main"
    keep_failed_worktrees: bool = True
    transactional_dark: bool = False
    rebase_on_conflict: bool = True
    decay_context: bool = True
    decay_threshold: float = 0.20
    agent_timeout_s: int = 300
    sealed_files: tuple[str, ...] = ()
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    models: dict[str, ModelProfile] = field(default_factory=default_model_profiles)
    check: CheckConfig = field(default_factory=CheckConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    browse_obscura: BrowseObscuraConfig = field(default_factory=BrowseObscuraConfig)

    def validate(self) -> None:
        if self.mode not in {"light", "dark"}:
            raise ValueError(f"factory.mode must be 'light' or 'dark', got {self.mode!r}")
        if self.runner not in {"agy", "cmd", "mock"}:
            raise ValueError(f"factory.runner must be 'agy', 'cmd', or 'mock', got {self.runner!r}")
        if self.spine not in VALID_SPINES:
            raise ValueError(f"factory.spine must be one of {VALID_SPINES}, got {self.spine!r}")
        if self.routing_preset not in VALID_ROUTING_PRESETS:
            raise ValueError(
                f"factory.routing_preset must be one of {VALID_ROUTING_PRESETS}, got {self.routing_preset!r}"
            )
        if self.check.typecheck not in TYPECHECK_MODES:
            raise ConfigError("check", "typecheck", f"must be one of: {', '.join(TYPECHECK_MODES)}")
        if self.check.full_timeout_s <= 0:
            raise ConfigError("check", "full_timeout_s", "must be positive")
        if not 0 <= self.memory.judgment_cap_bps <= 10000:
            raise ConfigError("memory", "judgment_cap_bps", "must be between 0 and 10000")
        self.budget.validate()
        for required in ("orchestrator", "coder", "coder_retry", "hard", "reviewer"):
            if required not in self.models:
                raise ValueError(f"models.{required} profile is required")

    def get_model(self, tier: str) -> ModelProfile:
        if tier in self.models:
            return self.models[tier]
        if tier == "reviewer_hard":
            return self.models.get("hard", default_model_profiles()["hard"])
        return default_model_profiles()[tier]

    @classmethod
    def load(
        cls,
        repo_root: Path | None = None,
        config_path: Path | None = None,
        env: dict[str, str] | None = None,
        *,
        strict: bool = True,
    ) -> FactoryConfig:
        environ = dict(os.environ if env is None else env)
        cfg = cls()
        explicit_models = False

        target_path = config_path
        if target_path is None and repo_root is not None:
            candidate = Path(repo_root) / "factory.toml"
            if candidate.is_file():
                target_path = candidate

        if target_path is not None and target_path.is_file():
            text = target_path.read_text(encoding="utf-8")
            cfg = parse_factory_toml(text, strict=strict)
            explicit_models = bool(tomllib.loads(text).get("models"))

        # Environment overrides (SF_*)
        if environ.get("SF_SPINE"):
            cfg.spine = environ["SF_SPINE"].strip().lower()
        if environ.get("SF_ROUTING_PRESET"):
            new_preset = environ["SF_ROUTING_PRESET"].strip().lower()
            if new_preset != cfg.routing_preset:
                cfg.routing_preset = new_preset
                if not explicit_models:
                    cfg.models = get_preset_profiles(new_preset)
        if environ.get("SF_RUNNER"):
            cfg.runner = environ["SF_RUNNER"].strip().lower()
        if environ.get("SF_AGY_BIN"):
            cfg.agy_bin = environ["SF_AGY_BIN"].strip()
        if environ.get("SF_CMD_TEMPLATE"):
            cfg.cmd_template = environ["SF_CMD_TEMPLATE"]
        if environ.get("SF_MODE"):
            cfg.mode = environ["SF_MODE"].strip().lower()
        if environ.get("SF_MAX_TOKENS"):
            cfg.budget.max_total_tokens = _env_number(environ, "SF_MAX_TOKENS", int)
        if environ.get("SF_MAX_COST_USD"):
            cfg.budget.max_cost_usd = _env_number(environ, "SF_MAX_COST_USD", float)
        if environ.get("SF_MAX_PARALLEL"):
            cfg.budget.max_parallel = _env_number(environ, "SF_MAX_PARALLEL", int)
        if environ.get("SF_TRANSACTIONAL_DARK"):
            cfg.transactional_dark = environ["SF_TRANSACTIONAL_DARK"].strip().lower() in {"1", "true", "yes"}
        if environ.get("SF_REBASE_ON_CONFLICT"):
            cfg.rebase_on_conflict = environ["SF_REBASE_ON_CONFLICT"].strip().lower() in {"1", "true", "yes"}
        if environ.get("SF_GATE_CACHE"):
            cfg.gates.gate_cache = environ["SF_GATE_CACHE"].strip().lower() in {"1", "true", "yes"}
        if environ.get("SF_SANDBOX_GATES"):
            cfg.gates.sandbox_gates = environ["SF_SANDBOX_GATES"].strip().lower() in {"1", "true", "yes"}
        if environ.get("SF_DECAY_CONTEXT"):
            cfg.decay_context = environ["SF_DECAY_CONTEXT"].strip().lower() in {"1", "true", "yes"}

        cfg.validate()
        return cfg

    @classmethod
    def _from_toml_dict(cls, raw: dict[str, Any], *, strict: bool = True) -> FactoryConfig:
        homes = {
            "factory": _schema(cls, skip=("budget", "gates", "models", "check", "memory", "browse_obscura")),
            "budget": _schema(BudgetConfig),
            "gates": _schema(GateConfig),
            "check": _schema(CheckConfig),
            "memory": _schema(MemoryConfig),
        }
        tables = (*homes, "models", "browse")
        for name, value in raw.items():
            if name in tables or not strict:
                continue
            if isinstance(value, dict):
                close = difflib.get_close_matches(name, tables, n=1, cutoff=0.6)
                hint = f" Did you mean [{close[0]}]?" if close else ""
                raise ConfigError(name, "", f"is not a known table.{hint}")
            home = next((table for table, keys in homes.items() if name in keys), "factory")
            raise ConfigError("", name, f"is outside any table. It belongs in [{home}].")

        read = {table: _read_table(table, raw.get(table, {}), homes, strict) for table in homes}
        browse = raw.get("browse", {})
        if not isinstance(browse, dict):
            raise ConfigError("browse", "", "must be a table")
        unknown = [name for name in browse if name != "obscura"]
        if strict and unknown:
            raise ConfigError("browse", unknown[0], "is not a setting. The only table is [browse.obscura].")
        obscura_schema = _schema(BrowseObscuraConfig)
        obscura = _read_table("browse.obscura", browse.get("obscura", {}), {"browse.obscura": obscura_schema},
                              strict, obscura_schema)
        factory = read["factory"]
        for name in ("mode", "runner", "spine", "routing_preset"):
            if name in factory:
                factory[name] = factory[name].strip().lower()
        models = get_preset_profiles(factory.get("routing_preset", "antigravity"))
        profile_schema = _schema(ModelProfile)
        declared = raw.get("models", {})
        if not isinstance(declared, dict):
            raise ConfigError("models", "", "must be a table of tiers")
        for tier, data in declared.items():
            if strict and tier not in _TIERS:
                raise ConfigError("models", tier, f"is not a routing tier.{nearest(tier, _TIERS)}")
            values = _read_table(f"models.{tier}", data, {f"models.{tier}": profile_schema}, strict)
            if "model_id" not in values:
                raise ConfigError(f"models.{tier}", "model_id", "is required")
            models[tier] = ModelProfile(**{"tier": tier, **values})

        return cls(
            **factory,
            budget=BudgetConfig(**read["budget"]),
            gates=GateConfig(**read["gates"]),
            models=models,
            check=CheckConfig(**read["check"]),
            memory=MemoryConfig(**read["memory"]),
            browse_obscura=BrowseObscuraConfig(**obscura),
        )

    def to_toml(self) -> str:
        """Render configuration as valid TOML for ``sf init``."""
        lines = [
            "[factory]",
            f'mode = "{self.mode}"',
            f'runner = "{self.runner}"',
            f'spine = "{self.spine}"',
            f'routing_preset = "{self.routing_preset}"',
            f'base_branch = "{self.base_branch}"',
            f"keep_failed_worktrees = {'true' if self.keep_failed_worktrees else 'false'}",
            f"transactional_dark = {'true' if self.transactional_dark else 'false'}",
            f"rebase_on_conflict = {'true' if self.rebase_on_conflict else 'false'}",
            "",
            "[budget]",
            f"max_total_tokens = {self.budget.max_total_tokens}",
            f"max_cost_usd = {self.budget.max_cost_usd}",
            f"max_wall_seconds = {self.budget.max_wall_seconds}",
            f"max_attempts_per_order = {self.budget.max_attempts_per_order}",
            f"max_helium_attempts = {self.budget.max_helium_attempts}",
            f"max_parallel = {self.budget.max_parallel}",
            "",
            "[gates]",
            f'lint_cmd = "{_toml_escape(self.gates.lint_cmd)}"',
            f'typecheck_cmd = "{_toml_escape(self.gates.typecheck_cmd)}"',
            f'test_cmd = "{_toml_escape(self.gates.test_cmd)}"',
            f"ban_guard = {'true' if self.gates.ban_guard else 'false'}",
            "ban_packs = [" + ", ".join(f'"{_toml_escape(p)}"' for p in self.gates.ban_packs) + "]",
            f'rules_file = "{_toml_escape(self.gates.rules_file)}"',
            f"diff_weakening_guard = {'true' if self.gates.diff_weakening_guard else 'false'}",
        ]
        if self.gates.rattle_guard:
            lines.append("rattle_guard = true")
        if self.gates.fastlane_guard:
            lines.append("fastlane_guard = true")
        if self.gates.unslop_guard:
            lines.append("unslop_guard = true")
            lines.append(f"unslop_min_score = {self.gates.unslop_min_score}")
        elif self.gates.unslop_min_score != 80:
            lines.append(f"unslop_min_score = {self.gates.unslop_min_score}")
        if self.gates.gate_cache:
            lines.append("gate_cache = true")
        if self.gates.sandbox_gates:
            lines.append("sandbox_gates = true")
            lines.append(f'sandbox_network = "{_toml_escape(self.gates.sandbox_network)}"')
            lines.append(f'sandbox_filesystem = "{_toml_escape(self.gates.sandbox_filesystem)}"')
        lines.append("")
        for tier, profile in self.models.items():
            lines.extend(
                [
                    f"[models.{tier}]",
                    f'tier = "{profile.tier}"',
                    f'model_id = "{profile.model_id}"',
                    f'effort = "{profile.effort}"',
                    f"max_prompt_tokens = {profile.max_prompt_tokens}",
                    f"input_cost_per_1m = {profile.input_cost_per_1m}",
                    f"output_cost_per_1m = {profile.output_cost_per_1m}",
                    f"cache_read_cost_per_1m = {profile.cache_read_cost_per_1m}",
                    "",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
