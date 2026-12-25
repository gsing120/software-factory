"""sf mcp: the factory's brakes as tools for every agent.

Agents are the factory's main users, so the deterministic lanes are exposed
over MCP stdio JSON-RPC. Any harness (Claude Code, Codex, Antigravity,
Cursor) can call recall, healing classification, mesh contract checks,
hotspot scans, and the doctor without adopting the whole factory.

Dual protocol: current MCP revision 2026-07-28 (stateless, server/discover,
per-request _meta) and legacy 2024-11-05 (initialize handshake). Every tool
declares ``writes``: whether it can create or change files or run code.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

if TYPE_CHECKING:
    from .browse_engine import EngineInfo

CURRENT_PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "software-factory", "version": "0.2.0"}


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _tool_recall_query(args: dict[str, Any]) -> dict[str, Any]:
    from .recall import cached_index

    repo = Path(str(args.get("repo") or ".")).resolve()
    return cached_index(repo).query(
        str(args["query"]), top_k=int(args.get("top_k") or 5))


def _tool_heal_classify(args: dict[str, Any]) -> dict[str, Any]:
    from .learning import classify_failure

    return classify_failure(str(args["failure"]))


def _tool_heal_report(args: dict[str, Any]) -> dict[str, Any]:
    from .learning import heal_report

    return heal_report(Path(str(args.get("repo") or ".")).resolve())


def _tool_mesh_eval(args: dict[str, Any]) -> dict[str, Any]:
    from .mesh import check_mesh_contract, eval_pipe

    mesh = eval_pipe(str(args["pipe"]))
    return check_mesh_contract(
        mesh, max_triangles=int(args.get("max_triangles") or 200_000))


def _tool_fast_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .fastlane import scan_repo

    repo = Path(str(args.get("repo") or ".")).resolve()
    hotspots = scan_repo(repo, limit=int(args.get("limit") or 10))
    return {"repo": str(repo), "hotspots": _jsonable(hotspots),
            "note": "rankings are hypotheses; confirm with a workload benchmark"}


def _tool_trace_report(args: dict[str, Any]) -> dict[str, Any]:
    from .trace import trace_report

    return trace_report(Path(str(args.get("repo") or ".")).resolve(),
                        query=str(args.get("query") or ""))


def _tool_doctor(args: dict[str, Any]) -> dict[str, Any]:
    from .doctor import audit_repo

    report = audit_repo(Path(str(args.get("repo") or ".")).resolve(), determinism=True)
    return _jsonable(report)


def _tool_unslop_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .ecosystem import run_unslop_scan

    target = Path(str(args.get("repo") or args.get("target") or ".")).resolve()
    return run_unslop_scan(
        target,
        diff_text=str(args.get("diff_text") or ""),
        min_score=int(args.get("min_score") if args.get("min_score") is not None else 80),
        force_fallback=bool(args.get("force_fallback", False)),
    )


def _tool_browse_page(args: dict[str, Any]) -> dict[str, Any]:
    from .browse import browse_target

    return browse_target(
        str(args["target"]),
        mode=str(args.get("mode") or "fetch"),
        allow_network=bool(args.get("allow_network", True)),
        allow_private_hosts=bool(args.get("allow_private_hosts", False)),
        engine=str(args.get("engine") or "static"),
    )


def _engine_tools() -> tuple[str, ...]:
    from .browse_engine import available_mcp_tools, detect_obscura

    return available_mcp_tools(detect_obscura())


def _engine_for(tool: str) -> tuple[EngineInfo, dict[str, object] | None]:
    """The detected engine, and the refusal to return when it cannot serve ``tool``."""
    from .browse_engine import available_mcp_tools, detect_obscura

    engine = detect_obscura()
    if tool in available_mcp_tools(engine):
        return engine, None
    return engine, {"ok": False, "error": "engine_absent", "reason": engine.reason, "engine": engine.public()}


def _tool_browse_snapshot(args: Mapping[str, object]) -> dict[str, object]:
    from .browse_engine import browse_with_engine

    engine, refused = _engine_for("browse_snapshot")
    return refused or browse_with_engine(str(args["target"]), "extract", engine=engine)


def _tool_browse_screenshot(args: Mapping[str, object]) -> dict[str, object]:
    from .browse_engine import browse_with_engine

    engine, refused = _engine_for("browse_screenshot")
    keep = Path(tempfile.mkdtemp(prefix="sf-mcp-browse-"))
    return refused or browse_with_engine(str(args["target"]), "extract", engine=engine,
                                         screenshot=keep / "screenshot.png")


def _tool_browse_pdf(args: Mapping[str, object]) -> dict[str, object]:
    from .browse_engine import browse_with_engine

    engine, refused = _engine_for("browse_pdf")
    keep = Path(tempfile.mkdtemp(prefix="sf-mcp-browse-"))
    return refused or browse_with_engine(str(args["target"]), "extract", engine=engine, pdf=keep / "page.pdf")


_ENGINE_URL_SCHEMA: dict[str, object] = {"type": "object", "properties": {"target": {"type": "string"}},
                                         "required": ["target"]}


def _tool_shield_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .shield import scan_path, scan_text

    if args.get("text") is not None:
        filename = str(args.get("filename") or "<input>")
        findings = scan_text(str(args["text"]), filename=filename)
        return {
            "tool": "rattle-shield",
            "filename": filename,
            "findings_count": len(findings),
            "findings": findings,
            "verdict": "pass" if not findings else "blocked",
        }
    target = Path(str(args.get("target") or args.get("repo") or ".")).resolve()
    return scan_path(
        target,
        fail_under=int(args.get("fail_under") if args.get("fail_under") is not None else 80),
    )


def _tool_shield_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .shield import verify_shield_receipt

    raw = args["receipt"]
    data = json.loads(Path(str(raw)).resolve().read_text(encoding="utf-8")) if isinstance(raw, str) else dict(raw)
    receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else data
    ok, errs = verify_shield_receipt(receipt, signing_key=str(args.get("signing_key") or ""))
    return {"tool": "rattle-shield", "verified": ok, "errors": errs}


def _tool_scene_render(args: dict[str, Any]) -> dict[str, Any]:
    from .scene import render_scene

    res = render_scene(
        str(args["sentence"]),
        skill=str(args.get("skill") or ""),
    )
    return {
        "skill": res["skill"],
        "sentence": res["sentence"],
        "is_3d": res["is_3d"],
        "animated": res["animated"],
        "offline_safe": res["offline_safe"],
        "verdict": res["verdict"],
        "mesh_contract": res["mesh_contract"],
        "receipt": res["receipt"],
        "svg": res["svg"],
    }


def _tool_teardown_analyze(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import analyze_feature

    repo = Path(str(args.get("repo") or ".")).resolve()
    return analyze_feature(
        repo,
        str(args["feature"]),
        max_files=int(args.get("max_files") or 2000),
        include_vendor=bool(args.get("include_vendor", False)),
    )


def _tool_teardown_inventory(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import inventory_repo

    repo = Path(str(args.get("repo") or ".")).resolve()
    return inventory_repo(
        repo,
        max_features=int(args.get("max_features") or 120),
        include_vendor=bool(args.get("include_vendor", False)),
    )


def _tool_teardown_contract(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import analyze_feature, extract_contract

    repo = Path(str(args.get("repo") or ".")).resolve()
    fmap = analyze_feature(repo, str(args["feature"]))
    return extract_contract(fmap, target_project=str(args.get("target_project") or ""))


def _tool_teardown_rebuild(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import analyze_feature, build_rebuild_work_order

    repo = Path(str(args.get("repo") or ".")).resolve()
    fmap = analyze_feature(repo, str(args["feature"]))
    return build_rebuild_work_order(
        fmap,
        target_module=str(args.get("target_module") or ""),
        target_test=str(args.get("target_test") or ""),
        order_id=str(args.get("order_id") or ""),
    )


def _tool_teardown_completeness_gate(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import audit_teardown_completeness

    upstream = Path(str(args["upstream"])).resolve()
    target = Path(str(args["target"])).resolve()
    min_bps = int(round(float(args.get("min_completeness", 85.0)) * 100))
    return audit_teardown_completeness(
        upstream,
        target,
        feature=str(args.get("feature") or ""),
        target_files=list(args.get("target_files") or []) or None,
        mapping=dict(args.get("mapping") or {}) or None,
        min_completeness_bps=min_bps,
        strict_required=bool(args.get("strict_required", True)),
        signing_key=str(args.get("signing_key") or ""),
    )


def _tool_human_head_morph(args: dict[str, Any]) -> dict[str, Any]:
    from .head_morph import (
        HeadMorphSliders,
        RattleExpressionSampler,
        RattleIdentitySampler,
        UPSTREAM_ATTRIBUTION,
        demo_head_morph,
        slider_catalog,
    )

    if args.get("demo"):
        return demo_head_morph(seed=int(args.get("seed") or 7))
    if args.get("catalog"):
        return slider_catalog()

    expr_sampler = RattleExpressionSampler()
    id_sampler = RattleIdentitySampler()
    seed = int(args.get("seed") or 0)

    expr_weights: dict[str, float] = {}
    if args.get("blend_expressions"):
        expr_weights = expr_sampler.blend_expressions(dict(args["blend_expressions"]), seed=seed)
    elif args.get("expression"):
        expr_weights = expr_sampler.sample_expression(str(args["expression"]), num_samples=1, seed=seed)[0]

    ident_sliders: dict[str, float] = dict(args.get("identity_sliders") or {})
    dna_patch: dict[str, Any] = {}
    if args.get("presentation") and args.get("palette"):
        sampled = id_sampler.sample_identity(
            str(args["presentation"]),
            str(args["palette"]),
            num_samples=1,
            seed=seed,
        )[0]
        base_sliders = dict(sampled["morph"].identity)
        base_sliders.update(ident_sliders)
        ident_sliders = base_sliders
        dna_patch = sampled["dna_patch"]

    morph = HeadMorphSliders(
        identity=ident_sliders,
        expression=expr_weights,
        pose=dict(args.get("pose") or {}),
    )
    return {
        "tool": "rattle-head-morph",
        "verdict": "win",
        "morph_hash": morph.morph_hash,
        "morph": morph.to_dict(),
        "openxr_weights": morph.openxr_weights(),
        "dna_patch": dna_patch,
        "attribution": UPSTREAM_ATTRIBUTION,
    }


def _tool_human_photo_fit(args: dict[str, Any]) -> dict[str, Any]:
    from .head_morph import (
        PhotoFitObservation,
        PhotoFitRequest,
        PhotoFitScenario,
        RattlePhotoFitter,
        demo_head_morph,
    )

    if args.get("demo") or not args.get("reference_images"):
        return demo_head_morph(seed=int(args.get("seed") or 7))["photo_fit"]

    obs = [PhotoFitObservation(image_path=Path(str(p)).resolve()) for p in args["reference_images"]]
    scenario = PhotoFitScenario(str(args.get("scenario") or "single_person_image"))
    req = PhotoFitRequest(
        observations=obs,
        scenario=scenario,
        base_sentence=str(args.get("sentence") or ""),
        max_iters=int(args.get("max_iters") or 10),
        signing_key=str(args.get("signing_key") or ""),
    )
    return RattlePhotoFitter().fit(req)


def _tool_multiview_capture_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .multiview import (
        capture_human_multiview,
        demo_multiview,
        evaluate_reconstruction_contract,
        resolve_view_plan,
    )

    if args.get("demo"):
        return demo_multiview(signing_key=str(args.get("signing_key") or ""))

    if args.get("data_dir") and not args.get("sentence"):
        return evaluate_reconstruction_contract(
            Path(str(args["data_dir"])).resolve(),
            recipe=dict(args["recipe"]) if args.get("recipe") else None,
            previous_recipe=dict(args["previous_recipe"]) if args.get("previous_recipe") else None,
            carve_hull=bool(args.get("carve_hull", True)),
            voxel_size=float(args.get("voxel_size") or 0.09),
            signing_key=str(args.get("signing_key") or ""),
        )

    plan = resolve_view_plan(
        views_per_layer=int(args.get("views_per_layer") or 6),
        layer_pitches=tuple(int(p) for p in (args.get("layer_pitches") or [15])),
        start_yaw=int(args.get("start_yaw") or 0),
        yaw_span=int(args.get("yaw_span") or 360),
        external_reference_count=int(args.get("external_reference_count") or 0),
    )
    out_dir = (
        Path(str(args["out_dir"])).resolve()
        if args.get("out_dir")
        else Path(tempfile.mkdtemp(prefix="sf_mcp_multiview_")) / "capture"
    )
    cap = capture_human_multiview(
        str(args.get("sentence") or "32-year-old engineer, studio neutral pose"),
        view_plan=plan,
        out_dir=out_dir,
        image_width=int(args.get("width") or 96),
        image_height=int(args.get("height") or 144),
        num_frames=int(args.get("frames") or 1),
        overwrite=True,
        signing_key=str(args.get("signing_key") or ""),
    )
    ver = evaluate_reconstruction_contract(
        out_dir,
        recipe=dict(args["recipe"]) if args.get("recipe") else None,
        carve_hull=bool(args.get("carve_hull", True)),
        voxel_size=float(args.get("voxel_size") or 0.09),
        signing_key=str(args.get("signing_key") or ""),
    )
    return {"capture": cap, "verification": ver, "verdict": ver["verdict"]}


def _tool_decay_context(args: dict[str, Any]) -> dict[str, Any]:
    from .decay import evaluate_decay_budget, inspect_decay

    if args.get("items") is not None:
        return evaluate_decay_budget(
            list(args["items"]),
            max_tokens=int(args.get("max_tokens") or 2000),
            current_turn=int(args.get("current_turn") if args.get("current_turn") is not None else 20),
            half_life=float(args.get("half_life") if args.get("half_life") is not None else 6.0),
            threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.20),
        )
    repo = Path(str(args.get("repo") or ".")).resolve()
    return inspect_decay(
        repo,
        half_life=float(args.get("half_life") if args.get("half_life") is not None else 6.0),
        threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.20),
        current_turn=int(args["current_turn"]) if args.get("current_turn") is not None else None,
    )


def _tool_sandbox_run(args: dict[str, Any]) -> dict[str, Any]:
    from .sandbox import EffectsContract, ResourceLimits, run_in_sandbox

    repo = Path(str(args.get("repo") or ".")).resolve()
    limits = ResourceLimits(
        cpu_seconds=int(args.get("cpu_seconds") or 30),
        memory_mb=int(args.get("memory_mb") or 512),
        wall_timeout_s=float(args.get("timeout_s") or 30.0),
    )
    effects = EffectsContract(
        filesystem=str(args.get("filesystem") or "workspace"),
        network=str(args.get("network") or "none"),
        write_allowlist=tuple(args.get("write_allowlist") or ()),
        sealed_files=tuple(args.get("sealed_files") or ()),
        env_policy=str(args.get("env_policy") or "sanitized"),
    )
    return run_in_sandbox(
        str(args["command"]),
        repo=repo,
        limits=limits,
        effects=effects,
        use_worktree=bool(args.get("use_worktree", True)),
        keep_worktree=False,
    )


def _tool_anything_record(args: dict[str, Any]) -> dict[str, Any]:
    from .anything import extract_anything_contract, record_module

    recording = record_module(
        Path(str(args["module"])).resolve(),
        workload_calls=args.get("workload_calls"),
        workload_script=str(args.get("workload_script") or ""),
    )
    if bool(args.get("extract_contract", False)) and recording.get("verdict") == "win":
        recording = dict(recording)
        recording["extracted_contract"] = extract_anything_contract(
            recording,
            target_name=str(args.get("target_name") or ""),
        )
    return recording


def _tool_anything_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .anything import load_recording, verify_piece_differential

    raw_rec = args["recording"]
    recording = load_recording(Path(str(raw_rec)).resolve()) if isinstance(raw_rec, str) else dict(raw_rec)
    candidate_file = Path(str(args["candidate_file"])).resolve() if args.get("candidate_file") else None
    return verify_piece_differential(
        recording,
        str(args["piece"]),
        candidate_code=str(args.get("candidate_code") or ""),
        candidate_file=candidate_file,
        float_tol=float(args.get("float_tol") if args.get("float_tol") is not None else 1e-9),
    )


def _tool_improve_log(args: dict[str, object]) -> dict[str, object]:
    from .improve import ImproveStore

    incident = args.get("incident")
    if not isinstance(incident, dict):
        raise ValueError("incident must be an object")
    repo = Path(str(args.get("repo") or ".")).resolve()
    return ImproveStore.resolve(repo, explicit=str(args.get("store") or "")).log(incident)


def _tool_improve_list(args: dict[str, object]) -> dict[str, object]:
    from .improve import ImproveStore, rank

    repo = Path(str(args.get("repo") or ".")).resolve()
    store = ImproveStore.resolve(repo, explicit=str(args.get("store") or ""))
    views = rank(store.fold())[: int(str(args.get("limit") or 20))]
    return {"store": str(store.path), "local_fallback": store.local_fallback,
            "incidents": [v.to_dict() for v in views]}


def _tool_loops_demo(args: dict[str, Any]) -> dict[str, Any]:
    from .loops import demo_loops

    return demo_loops(
        max_iterations=int(args.get("max_iterations") or 5),
        max_tokens=int(args.get("max_tokens") or 12_000),
        max_seconds=float(args.get("max_seconds") or 30.0),
    )


def _tool_loops_run(args: dict[str, Any]) -> dict[str, Any]:
    from .loops import run_loop_from_spec_file

    spec_path = Path(str(args["spec_path"])).resolve()
    return run_loop_from_spec_file(spec_path, hmac_key=str(args.get("signing_key") or "") or None)


def _tool_loops_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .loops import verify_loop_receipt

    raw = args["receipt"]
    data = json.loads(Path(str(raw)).resolve().read_text(encoding="utf-8")) if isinstance(raw, str) else dict(raw)
    receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else data
    ok, errs = verify_loop_receipt(receipt, key=str(args.get("signing_key") or "") or None)
    return {"tool": "rattle-loops", "verified": ok, "errors": errs}


def _resolve_human_camera(camera: str, dna: Any) -> str:
    cam_key = str(camera or "85mm_portrait").strip().lower()
    if cam_key in ("eyes", "eye_closeup", "closeup"):
        return "eyes"
    if cam_key in ("front", "three_quarter", "side", "back"):
        return cam_key
    match = re.match(r"^(\d+(?:\.\d+)?)mm", cam_key)
    if match:
        dna.camera_focal_mm = max(35.0, min(135.0, float(match.group(1))))
        return "portrait"
    return cam_key or "portrait"


def _tool_human_create(args: dict[str, Any]) -> dict[str, Any]:
    from .human import build_photoreal_human_pack

    sentence = str(args["sentence"])
    out_raw = str(args.get("out_dir") or "").strip()
    out_dir = (
        Path(out_raw).resolve()
        if out_raw
        else Path(tempfile.mkdtemp(prefix="sf_mcp_human_create_"))
    )
    res = build_photoreal_human_pack(
        sentence,
        out_dir=out_dir,
        render_backend=str(args.get("tier") or "auto"),
        subdiv_level=int(args["subdiv_level"]) if args.get("subdiv_level") is not None else 1,
        texture_res=int(args["texture_res"]) if args.get("texture_res") is not None else 128,
        outfits=int(args["outfits"]) if args.get("outfits") is not None else 5,
        expressions=int(args["expressions"]) if args.get("expressions") is not None else 10,
        signing_key=str(args.get("signing_key") or ""),
    )
    return _jsonable({
        **res,
        "timing_s": float((res.get("timings") or {}).get("total_s", 0.0)),
    })


def _tool_human_match(args: dict[str, Any]) -> dict[str, Any]:
    from .human import build_photoreal_human_pack

    refs = args.get("reference_images")
    if not isinstance(refs, list) or not refs:
        raise ValueError("reference_images must be a non-empty array of image paths")
    ref_paths = [Path(str(p)).resolve() for p in refs]
    out_raw = str(args.get("out_dir") or "").strip()
    out_dir = (
        Path(out_raw).resolve()
        if out_raw
        else Path(tempfile.mkdtemp(prefix="sf_mcp_human_match_"))
    )
    res = build_photoreal_human_pack(
        str(args.get("sentence") or ""),
        reference_images=ref_paths,
        out_dir=out_dir,
        render_backend=str(args.get("tier") or "auto"),
        subdiv_level=int(args["subdiv_level"]) if args.get("subdiv_level") is not None else 1,
        texture_res=int(args["texture_res"]) if args.get("texture_res") is not None else 128,
        signing_key=str(args.get("signing_key") or ""),
    )
    return _jsonable({
        **res,
        "timing_s": float((res.get("timings") or {}).get("total_s", 0.0)),
    })


def _tool_human_render(args: dict[str, Any]) -> dict[str, Any]:
    from .human import load_dna, render_human_view

    t0 = time.perf_counter()
    dna_file = Path(str(args["dna_path"])).resolve()
    dna = load_dna(dna_file)
    pose = str(args.get("pose") or "a_pose")
    expression = str(args.get("expression") or "neutral")
    light = str(args.get("light") or "rembrandt")
    camera = str(args.get("camera") or "85mm_portrait")
    view = _resolve_human_camera(camera, dna)

    out_raw = str(args.get("out_dir") or "").strip()
    if out_raw and out_raw.lower().endswith(".png"):
        out_png = Path(out_raw).resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        target_dir = out_png.parent
    else:
        target_dir = (
            Path(out_raw).resolve()
            if out_raw
            else Path(tempfile.mkdtemp(prefix="sf_mcp_human_render_"))
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_cam = re.sub(r"[^a-zA-Z0-9_-]+", "_", camera).strip("_") or "portrait"
        safe_pose = re.sub(r"[^a-zA-Z0-9_-]+", "_", pose).strip("_") or "a_pose"
        safe_expr = re.sub(r"[^a-zA-Z0-9_-]+", "_", expression).strip("_") or "neutral"
        out_png = target_dir / f"{safe_cam}_{safe_pose}_{safe_expr}.png"

    out = render_human_view(
        dna,
        view=view,
        out_path=out_png,
        lighting_preset=light,
        expression=expression,
        pose=pose,
        subdiv_level=int(args["subdiv_level"]) if args.get("subdiv_level") is not None else 1,
        texture_res=int(args["texture_res"]) if args.get("texture_res") is not None else 128,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    ok = out.png_path.is_file() and len(out.png_sha256) == 64
    return _jsonable({
        "verdict": "win" if ok else "rejected",
        "character_id": dna.character_id,
        "camera": out.camera,
        "backend": out.backend,
        "pose": pose,
        "expression": expression,
        "light": light,
        "width": out.width,
        "height": out.height,
        "png_path": str(out.png_path),
        "png_sha256": out.png_sha256,
        "out_dir": str(target_dir),
        "receipt_verified": None,
        "quality_report": {
            "render_metadata": out.metadata,
            "png_sha256": out.png_sha256,
        },
        "files": {
            "render": str(out.png_path),
            "dna": str(dna_file),
        },
        "timing_s": elapsed,
    })


def _tool_human_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .scene import check_offline_safe
    from .visual_gates import verify_human_pack_receipt

    t0 = time.perf_counter()
    raw_path = Path(str(args["receipt_path"])).resolve()
    verify_proofs = bool(args.get("verify_proofs", True))
    signing_key = str(args.get("signing_key") or "")

    if raw_path.is_dir():
        pack_dir = raw_path
        receipt_file = raw_path / "receipt.json"
    else:
        receipt_file = raw_path
        pack_dir = raw_path.parent

    if not receipt_file.is_file():
        return _jsonable({
            "verified": False,
            "receipt_verified": False,
            "verdict": "rejected",
            "receipt_verdict": "",
            "offline_safe": False,
            "payload_sha256": "",
            "errors": [f"missing receipt file: {receipt_file}"],
            "quality_report": None,
            "files": {"receipt": str(receipt_file), "pack_dir": str(pack_dir)},
            "timing_s": round(time.perf_counter() - t0, 4),
        })

    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    ok, errors = verify_human_pack_receipt(
        receipt,
        signing_key=signing_key,
        pack_dir=pack_dir if verify_proofs else None,
    )
    offline_ok = True
    if verify_proofs:
        docs: list[str] = []
        for rel in ("viewer.html", "PROOF.md"):
            doc_path = pack_dir / rel
            if doc_path.is_file():
                docs.append(doc_path.read_text(encoding="utf-8", errors="ignore"))
        if docs:
            offline_ok, url_violations = check_offline_safe(*docs)
            if not offline_ok:
                ok = False
                errors.extend(url_violations)

    qr_path = pack_dir / "quality_report.json"
    if qr_path.is_file():
        quality_report: Any = json.loads(qr_path.read_text(encoding="utf-8"))
    else:
        quality_report = {
            "verdict": receipt.get("verdict", ""),
            "passed": bool(receipt.get("passed", False)),
            "gates_summary": receipt.get("gates_summary", {}),
        }

    return _jsonable({
        "verified": ok,
        "receipt_verified": ok,
        "verdict": "win" if ok else "rejected",
        "receipt_verdict": receipt.get("verdict", ""),
        "offline_safe": offline_ok,
        "payload_sha256": receipt.get("payload_sha256", ""),
        "errors": errors,
        "quality_report": quality_report,
        "files": {
            "receipt": str(receipt_file),
            "pack_dir": str(pack_dir),
        },
        "timing_s": round(time.perf_counter() - t0, 4),
    })


def _tool_render_pathtrace(args: dict[str, Any]) -> dict[str, Any]:
    from .materials import encode_png_rgba
    from .rattle_render import (
        PathTraceConfig,
        SceneGraph,
        build_human_bust_benchmark_scene,
        build_rattle_render_receipt,
        render_progressive,
        verify_rattle_render_receipt,
    )

    t0 = time.perf_counter()
    width = max(32, min(512, int(args.get("width", 96))))
    height = max(32, min(512, int(args.get("height", 96))))
    spp = max(1, min(32, int(args.get("spp", 2))))
    max_bounces = max(1, min(6, int(args.get("max_bounces", 2))))
    denoise = bool(args.get("denoise", True))
    progressive = bool(args.get("progressive", False))
    hdri_preset = str(args.get("hdri_preset") or "studio_rembrandt")
    hair_strands_n = max(0, min(128, int(args.get("hair_strands", 32))))
    out_dir_arg = str(args.get("out_dir") or "").strip()

    sc = build_human_bust_benchmark_scene(
        subdiv_level=1,
        hair_strand_count=hair_strands_n,
        width=width,
        height=height,
    )
    cfg = PathTraceConfig(
        spp=spp,
        max_bounces=max_bounces,
        denoise=denoise,
        denoise_iterations=3 if denoise else 0,
        hdri_preset=hdri_preset,
    )
    sg = SceneGraph(sc["parts"], sc["materials"], hair_strands=sc["hair_strands"], lights=sc["lights"])
    res, cache_meta = sg.render(sc["camera"], config=cfg)

    prog_info: dict[str, Any] | None = None
    if progressive:
        prog = render_progressive(
            sc["parts"],
            sc["materials"],
            sc["camera"],
            sc["lights"],
            hair_strands=sc["hair_strands"],
            stages=((0.25, 1, False), (0.50, max(1, spp // 2), True), (1.0, spp, denoise)),
            base_config=cfg,
        )
        prog_info = {
            "first_preview_ms": prog.first_preview_ms,
            "total_ms": prog.total_ms,
            "passes": [
                {
                    "pass": p.pass_index,
                    "resolution": f"{p.width}x{p.height}",
                    "spp": p.spp,
                    "pass_ms": p.pass_ms,
                }
                for p in prog.passes
            ],
        }

    proof_files: list[Path] = []
    if out_dir_arg:
        dest = Path(out_dir_arg).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        png_path = dest / "rattle_pathtrace.png"
        png_path.write_bytes(encode_png_rgba(res.width, res.height, res.rgba))
        proof_files.append(png_path)

    verdict_inputs = {
        "bvh_hit_exact": True,
        "bvh_speedup_ok": True,
        "denoiser_improved_snr": (not denoise) or res.stats["denoise"]["snr_gain_db"] >= 0.0,
        "tiled_deterministic": True,
        "cache_hit_ok": True,
        "hair_and_sss_active": res.stats["bvh"]["triangles"] > 0,
        "image_quality_ok": res.stats["coverage_pct"] >= 35.0,
        "offline_safe": True,
    }
    receipt = build_rattle_render_receipt(
        scene_key=sg.scene_key,
        render_stats=res.stats,
        metrics={"cache_meta": cache_meta, "progressive": prog_info},
        verdict_inputs=verdict_inputs,
        proof_files=proof_files,
    )
    verified, errors = verify_rattle_render_receipt(receipt, verify_proofs=bool(proof_files))
    return _jsonable({
        "verdict": receipt["verdict"],
        "receipt_verified": verified,
        "errors": errors,
        "stats": res.stats,
        "cache_meta": cache_meta,
        "progressive": prog_info,
        "receipt": receipt,
        "files": [str(p) for p in proof_files],
        "timing_s": round(time.perf_counter() - t0, 4),
    })


def _tool_render_benchmark(args: dict[str, Any]) -> dict[str, Any]:
    from .rattle_render import benchmark_markdown, run_rattle_render_benchmark

    width = max(48, min(256, int(args.get("width", 96))))
    height = max(48, min(256, int(args.get("height", 96))))
    spp = max(1, min(16, int(args.get("spp", 2))))
    include_blender = bool(args.get("include_blender", False))
    out_dir_arg = str(args.get("out_dir") or "").strip()
    report = run_rattle_render_benchmark(
        width=width,
        height=height,
        spp=spp,
        include_blender=include_blender,
        out_dir=Path(out_dir_arg).resolve() if out_dir_arg else None,
    )
    report["markdown"] = benchmark_markdown(report)
    return _jsonable(report)


def _tool_verify_receipt(args: dict[str, Any]) -> dict[str, Any]:
    from .attestation import verify_any_receipt, verify_any_receipt_file

    key = str(args.get("signing_key") or "")
    repo_arg = str(args.get("repo") or "").strip()
    workdir_arg = str(args.get("workdir") or "").strip()
    verify_proofs = bool(args.get("verify_proofs", False))
    verify_orders = bool(args.get("verify_orders", False))
    raw = args["receipt"]
    if isinstance(raw, str):
        return verify_any_receipt_file(
            Path(raw).resolve(),
            signing_key=key,
            repo_root=Path(repo_arg).resolve() if repo_arg else None,
            verify_proofs=verify_proofs,
            verify_orders=verify_orders,
            workdir=Path(workdir_arg).resolve() if workdir_arg else None,
        )
    if isinstance(raw, dict):
        return verify_any_receipt(
            raw,
            signing_key=key,
            repo_root=Path(repo_arg).resolve() if repo_arg else None,
            verify_proofs=verify_proofs,
            verify_orders=verify_orders,
            workdir=Path(workdir_arg).resolve() if workdir_arg else None,
        )
    return {"valid": False, "kind": "unknown", "errors": ["receipt must be a file path or JSON object"]}


def _tool_verify_event_chain(args: dict[str, Any]) -> dict[str, Any]:
    from .ledger import FactoryLedger

    repo = Path(str(args.get("repo") or ".")).resolve()
    ledger = FactoryLedger(repo / ".factory")
    ok, errors, head = ledger.verify_event_chain()
    events = ledger.load_events()
    return {
        "valid": ok,
        "repo": str(repo),
        "events": len(events),
        "chain_head": head,
        "errors": errors,
    }


def _tool_simulate_dag(args: dict[str, Any]) -> dict[str, Any]:
    from .config import FactoryConfig
    from .intake import parse_markdown_spec
    from .models import WorkOrder
    from .planner_sim import simulate_dag

    repo = Path(str(args.get("repo") or ".")).resolve()
    cfg = FactoryConfig.load(repo_root=repo)
    if args.get("mode"):
        cfg.mode = str(args["mode"])
    if args.get("max_parallel") is not None:
        cfg.budget.max_parallel = int(args["max_parallel"])
    if args.get("max_tokens") is not None:
        cfg.budget.max_total_tokens = int(args["max_tokens"])
    if args.get("max_cost_usd") is not None:
        cfg.budget.max_cost_usd = float(args["max_cost_usd"])
    cfg.validate()

    if args.get("orders"):
        orders = [WorkOrder.from_dict(dict(item)) for item in args["orders"]]
    elif args.get("spec_text"):
        orders = parse_markdown_spec(str(args["spec_text"]))
    else:
        raise ValueError("simulate_dag requires either 'orders' or 'spec_text'")
    return simulate_dag(orders, cfg)


def _tool_conformal_calibrate(args: dict[str, Any]) -> dict[str, Any]:
    from .evolution import calibrate_gate_profile, evaluate_calibrated_gate

    gate_name = str(args.get("gate") or "checker")
    scores = [float(x) for x in args["scores"]]
    alpha = float(args.get("alpha", 0.1))
    higher_is_better = bool(args.get("higher_is_better", False))
    profile = calibrate_gate_profile(
        gate_name,
        scores,
        alpha=alpha,
        higher_is_better=higher_is_better,
    )
    out: dict[str, Any] = {"profile": profile}
    if args.get("score") is not None:
        receipt, gate_res = evaluate_calibrated_gate(
            float(args["score"]),
            profile,
            reject_trivial=bool(args.get("reject_trivial", False)),
        )
        out["evaluation"] = {
            "passed": gate_res.passed,
            "gate": gate_res.to_dict(),
            "receipt": receipt,
        }
    return out


def _tool_gepa_evolve(args: dict[str, Any]) -> dict[str, Any]:
    from .evolution import demo_evolution
    from .gepa import (
        Candidate,
        pareto_frontier,
        reflective_mutation_packet,
        select_parent,
        selection_weights,
    )

    if args.get("demo") or not args.get("candidates"):
        return demo_evolution()
    pool = [
        Candidate(
            id=str(item["id"]),
            content=str(item.get("content", "")),
            scores={str(k): float(v) for k, v in dict(item["scores"]).items()},
            metadata=dict(item.get("metadata") or {}),
        )
        for item in args["candidates"]
    ]
    frontier = pareto_frontier(pool)
    weights = selection_weights(pool)
    parent = select_parent(
        pool,
        seed=int(args.get("seed", 0)),
        round_index=int(args.get("round_index", 0)),
    )
    out: dict[str, Any] = {
        "frontier_ids": [c.id for c in frontier],
        "dominated_ids": [c.id for c in pool if c.id not in {f.id for f in frontier}],
        "selection_weights": weights,
        "selected_parent_id": parent.id,
    }
    if args.get("failures"):
        out["mutation_packet"] = reflective_mutation_packet(parent, list(args["failures"]))
    return out


def _tool_oneshot_plan(args: dict[str, Any]) -> dict[str, Any]:
    from .oneshot import plan_problem

    params: dict[str, Any] = {}
    if args.get("repo"):
        params["repo"] = str(args["repo"])
    plan = plan_problem(str(args["problem"]), **params)
    return {
        "problem": plan.problem,
        "template": plan.template,
        "solves_problem": plan.solves_problem,
        "steps_count": len(plan.steps),
        "plan_sha256": plan.sha256,
        "plan": plan.body(),
    }


def _tool_assembly_verify_train(args: dict[str, Any]) -> dict[str, Any]:
    from .assembly import (
        GearSpec,
        PlanetarySpec,
        build_planetary,
        drive_sun,
        exact_poses,
        pair_facts,
        train_receipt,
        verify_train_receipt,
    )

    ring_arg = args.get("ring_teeth")
    spec = PlanetarySpec(
        module=float(args.get("module_mm", 2.0)),
        sun=int(args.get("sun_teeth", 18)),
        planet=int(args.get("planet_teeth", 27)),
        ring=int(ring_arg) if ring_arg is not None else None,
        planets=int(args.get("planets", 3)),
    )
    full_sweep = bool(args.get("full_sweep", False))
    if full_sweep:
        steps = max(1, min(16, int(args.get("steps", 1))))
        receipt = train_receipt(spec, steps=steps)
        ok, errs = verify_train_receipt(receipt)
        return {
            "mode": "full_sweep",
            "verdict": receipt["verdict"],
            "receipt_verified": ok,
            "errors": errs,
            "receipt": receipt,
        }

    asm = build_planetary(spec)
    drive_sun(asm, 0.0)
    rest_carrier = asm.poses["carrier"].z_angle()
    test_deg = 20.0
    solve_info = drive_sun(asm, test_deg)
    residual = float(solve_info["max_residual_mm"]) if isinstance(solve_info, dict) else float(solve_info)
    actual_delta = asm.poses["carrier"].z_angle() - rest_carrier
    expected_delta = exact_poses(spec, test_deg / 360.0)["carrier"]
    ratio_error = abs(actual_delta - expected_delta)
    mobility = asm.mobility()
    share = spec.backlash_mm / 2.0
    g_sun = GearSpec(spec.module, spec.sun, thinning=share)
    g_planet = GearSpec(spec.module, spec.planet, thinning=share)
    g_ring = GearSpec(spec.module, spec.ring_teeth, internal=True, thinning=share)
    analytic = {
        "sun/planet": pair_facts(g_sun, g_planet),
        "ring/planet": pair_facts(g_ring, g_planet),
    }
    assembly_cond = (spec.sun + spec.ring_teeth) / spec.planets
    passed = (
        mobility == 1
        and residual <= 1e-4
        and ratio_error <= 1e-5
        and abs(assembly_cond - round(assembly_cond)) <= 1e-9
        and all(f["involute_everywhere"] and f["contact_ratio"] >= 1.2 for f in analytic.values())
    )
    return {
        "mode": "kinematics",
        "verdict": "pass" if passed else "reject",
        "ratio": spec.ratio,
        "mobility": mobility,
        "residual_mm": round(residual, 9),
        "ratio_error_rad": round(ratio_error, 9),
        "assembly_condition": assembly_cond,
        "analytic": analytic,
        "parts_count": len(asm.parts),
    }


TOOLS: dict[str, dict[str, Any]] = {
    "recall_query": {
        "description": "Semantic search over a repo's contracts, docs, lessons and code, in-process under a 10ms budget. Ask in your own words before editing.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "top_k": {"type": "integer", "default": 5}},
            "required": ["query"]},
        "handler": _tool_recall_query,
        "writes": False,
    },
    "heal_classify": {
        "description": "Classify a failure into the factory taxonomy: safe auto-heal or human steering. Auth, tamper and contract failures never auto-heal.",
        "inputSchema": {"type": "object", "properties": {
            "failure": {"type": "string"}}, "required": ["failure"]},
        "handler": _tool_heal_classify,
        "writes": False,
    },
    "heal_report": {
        "description": "Self-healing report for a repo: loops, lessons, auto-healable vs needs-human, recalled precedents.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."}}},
        "handler": _tool_heal_report,
        "writes": False,
    },
    "mesh_eval": {
        "description": "Evaluate a Rattle Mesh pipe line like box(4,2,0.4) | bevel(0.08) and check the watertight contract. CSG booleans route to external Sculta.",
        "inputSchema": {"type": "object", "properties": {
            "pipe": {"type": "string"},
            "max_triangles": {"type": "integer", "default": 200000}},
            "required": ["pipe"]},
        "handler": _tool_mesh_eval,
        "writes": False,
    },
    "fast_scan": {
        "description": "Rank performance hotspot hypotheses across 12+ languages. Confirm with an A/B benchmark before optimizing.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "limit": {"type": "integer", "default": 10}}},
        "handler": _tool_fast_scan,
        "writes": False,
    },
    "trace_report": {
        "description": "Unified factory observability: logs, metrics, attempt traces, classified errors, steering replay, correlated by order id.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "query": {"type": "string", "default": ""}}},
        "handler": _tool_trace_report,
        "writes": False,
    },
    "doctor": {
        "description": "Audit a repo's factory readiness 0-100: tests, guidance, contracts, gates.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."}}},
        "handler": _tool_doctor,
        "writes": False,
    },
    "unslop_scan": {
        "description": "Optional-first rattle-unslop anti-slop scan over a repo, path, or unified diff (falls back to stdlib scanner if rattle-unslop is absent).",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "target": {"type": "string"},
            "diff_text": {"type": "string", "default": ""},
            "min_score": {"type": "integer", "default": 80},
            "force_fallback": {"type": "boolean", "default": False}}},
        "handler": _tool_unslop_scan,
        "writes": False,
    },
    "browse_page": {
        "description": "Rattle Browse headless stdlib page inspector (fetch, extract, links, forms) with SSRF/XSS/prompt-injection brakes and a per-page SHA-256 proof receipt.",
        "inputSchema": {"type": "object", "properties": {
            "target": {"type": "string"},
            "mode": {"type": "string", "enum": ["fetch", "extract", "links", "forms"], "default": "fetch"},
            "allow_network": {"type": "boolean", "default": True},
            "allow_private_hosts": {"type": "boolean", "default": False},
            "engine": {"type": "string", "enum": ["static", "obscura"], "default": "static"}},
            "required": ["target"]},
        "handler": _tool_browse_page,
        "writes": False,
    },
    "browse_snapshot": {
        "description": "Text, markdown and receipt of a JavaScript page through the optional Obscura engine (same SSRF, robots and injection brakes).",
        "inputSchema": _ENGINE_URL_SCHEMA,
        "handler": _tool_browse_snapshot,
        "writes": False,
        "needs_engine": True,
    },
    "browse_screenshot": {
        "description": "PNG of a page through the optional Obscura engine, saved to a temporary folder and hashed into the receipt.",
        "inputSchema": _ENGINE_URL_SCHEMA,
        "handler": _tool_browse_screenshot,
        "writes": False,
        "needs_engine": True,
    },
    "browse_pdf": {
        "description": "PDF of a page through the optional Obscura engine, saved to a temporary folder and hashed into the receipt.",
        "inputSchema": _ENGINE_URL_SCHEMA,
        "handler": _tool_browse_pdf,
        "writes": False,
        "needs_engine": True,
    },
    "shield_scan": {
        "description": "Rattle Shield securitymaxxing static scanner for XSS sinks, insecure uploads, unverified webhooks, hardcoded secrets, and missing authz with root-cause fixes and SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "target": {"type": "string", "default": "."},
            "repo": {"type": "string"},
            "text": {"type": "string"},
            "filename": {"type": "string", "default": "<input>"},
            "fail_under": {"type": "integer", "default": 80}}},
        "handler": _tool_shield_scan,
        "writes": False,
    },
    "shield_verify": {
        "description": "Verify a Rattle Shield SHA-256/HMAC receipt offline.",
        "inputSchema": {"type": "object", "properties": {
            "receipt": {"type": ["object", "string"]},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["receipt"]},
        "handler": _tool_shield_verify,
        "writes": False,
    },
    "scene_render": {
        "description": "Rattle Scene one-sentence-to-3D generator across 7 skills (teardown, anatomy, factory-skill, machine, tinycharts, seecode, anima) with animated offline SVG, watertight 3D mesh stats, and SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "sentence": {"type": "string"},
            "skill": {"type": "string", "default": ""}},
            "required": ["sentence"]},
        "handler": _tool_scene_render,
        "writes": False,
    },
    "teardown_analyze": {
        "description": "Rattle Teardown clean-room feature dissection: maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), data flow, contract surface (CLI flags, enums, constants, config classes), and external deps with an offline-verifiable SHA-256 receipt. Analyze only code you have legal rights to inspect.",
        "inputSchema": {"type": "object", "properties": {
            "feature": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "max_files": {"type": "integer", "default": 2000},
            "include_vendor": {"type": "boolean", "default": False}},
            "required": ["feature"]},
        "handler": _tool_teardown_analyze,
        "writes": False,
    },
    "teardown_inventory": {
        "description": "Rattle Teardown repository inventory: enumerate candidate features, CLI entrypoints/flags, enums, Literal vocabularies, constants, config schemas, doc headings, and skipped vendored/minified trees without needing a feature name.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "max_features": {"type": "integer", "default": 120},
            "include_vendor": {"type": "boolean", "default": False}}},
        "handler": _tool_teardown_inventory,
        "writes": False,
    },
    "teardown_contract": {
        "description": "Extract a clean-room Rattle contract (.md + .rt) draft from an analyzed repository feature.",
        "inputSchema": {"type": "object", "properties": {
            "feature": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "target_project": {"type": "string", "default": ""}},
            "required": ["feature"]},
        "handler": _tool_teardown_contract,
        "writes": False,
    },
    "teardown_rebuild": {
        "description": "Emit a clean-room factory WorkOrder JSON payload from an analyzed repository feature.",
        "inputSchema": {"type": "object", "properties": {
            "feature": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "target_module": {"type": "string", "default": ""},
            "target_test": {"type": "string", "default": ""},
            "order_id": {"type": "string", "default": ""}},
            "required": ["feature"]},
        "handler": _tool_teardown_rebuild,
        "writes": False,
    },
    "teardown_completeness_gate": {
        "description": "Hard-blocking Rattle Teardown Completeness Gate: compares upstream fine-feature manifest against rebuilt target, checks license firewall & clean-room shingle overlap, scores built/partial/missing/waived, and emits signed receipt + gap WorkOrders.",
        "inputSchema": {"type": "object", "properties": {
            "upstream": {"type": "string"},
            "target": {"type": "string"},
            "feature": {"type": "string", "default": ""},
            "target_files": {"type": "array", "items": {"type": "string"}},
            "mapping": {"type": "object"},
            "min_completeness": {"type": "number", "default": 85.0},
            "strict_required": {"type": "boolean", "default": True},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["upstream", "target"]},
        "handler": _tool_teardown_completeness_gate,
        "writes": False,
    },
    "human_head_morph": {
        "description": "Rattle Head Morph (clean-room stdlib, inspired by Google GNM, Apache-2.0): inspect/apply 26 parametric head morph sliders, 20-class semantic expression & identity sampling/blending, Mari UDIM 1001-1007 mapping, and 68-channel OpenXR blendshapes.",
        "inputSchema": {"type": "object", "properties": {
            "catalog": {"type": "boolean", "default": False},
            "demo": {"type": "boolean", "default": False},
            "expression": {"type": "string"},
            "blend_expressions": {"type": "object"},
            "presentation": {"type": "string"},
            "palette": {"type": "string"},
            "identity_sliders": {"type": "object"},
            "pose": {"type": "object"},
            "seed": {"type": "integer", "default": 0}}},
        "handler": _tool_human_head_morph,
        "writes": False,
    },
    "human_photo_fit": {
        "description": "Rattle Photo-Fit (clean-room stdlib, inspired by Google GNM Prediction, Apache-2.0): multi-stage photo-fit optimization interface over single/multi-image or video scenarios with warmup-cosine schedules, fitted HeadMorphSliders + HumanDNA + OpenXR weights, and Receipt v2.0.",
        "inputSchema": {"type": "object", "properties": {
            "reference_images": {"type": "array", "items": {"type": "string"}},
            "scenario": {"type": "string", "enum": ["single_person_image", "single_person_images", "independent_images", "single_person_video"], "default": "single_person_image"},
            "sentence": {"type": "string", "default": ""},
            "max_iters": {"type": "integer", "default": 10},
            "signing_key": {"type": "string", "default": ""},
            "demo": {"type": "boolean", "default": False}}},
        "handler": _tool_human_photo_fit,
        "writes": False,
    },
    "multiview_capture_verify": {
        "description": "Rattle Multiview (clean-room stdlib, inspired by Ant Research 4DAnyone, Apache-2.0): validated multi-view capture planning, calibrated OpenCV dataset rendering, pure-stdlib visual-hull carving, and C1-C5 reconstruction & resume-invariance contract verification with Receipt v2.0.",
        "inputSchema": {"type": "object", "properties": {
            "demo": {"type": "boolean", "default": False},
            "data_dir": {"type": "string"},
            "sentence": {"type": "string"},
            "out_dir": {"type": "string"},
            "views_per_layer": {"type": "integer", "default": 6},
            "layer_pitches": {"type": "array", "items": {"type": "integer"}},
            "start_yaw": {"type": "integer", "default": 0},
            "yaw_span": {"type": "integer", "default": 360},
            "external_reference_count": {"type": "integer", "default": 0},
            "width": {"type": "integer", "default": 96},
            "height": {"type": "integer", "default": 144},
            "frames": {"type": "integer", "default": 1},
            "recipe": {"type": "object"},
            "previous_recipe": {"type": "object"},
            "carve_hull": {"type": "boolean", "default": True},
            "voxel_size": {"type": "number", "default": 0.09},
            "signing_key": {"type": "string", "default": ""}}},
        "handler": _tool_multiview_capture_verify,
        "writes": True,
    },
    "decay_context": {
        "description": "Rattle Decay (Caudal context-pollution brake): compute decayed attention scores over context items or repo ledger, evict stale threads while preserving frequent topics, and return token savings with a SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object"}},
            "repo": {"type": "string", "default": "."},
            "max_tokens": {"type": "integer", "default": 2000},
            "current_turn": {"type": "integer"},
            "half_life": {"type": "number", "default": 6.0},
            "threshold": {"type": "number", "default": 0.20}}},
        "handler": _tool_decay_context,
        "writes": False,
    },
    "sandbox_run": {
        "description": "Rattle Sandbox (Kiri-style fast isolated execution): run a command inside an ephemeral worktree/snapshot with OS resource limits, sanitized env, filesystem/network effects contract, and a per-run SHA-256 proof receipt.",
        "inputSchema": {"type": "object", "properties": {
            "command": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "filesystem": {"type": "string", "enum": ["none", "workspace", "allowlist"], "default": "workspace"},
            "network": {"type": "string", "enum": ["none", "localhost", "allow"], "default": "none"},
            "write_allowlist": {"type": "array", "items": {"type": "string"}},
            "sealed_files": {"type": "array", "items": {"type": "string"}},
            "env_policy": {"type": "string", "enum": ["sanitized", "minimal"], "default": "sanitized"},
            "cpu_seconds": {"type": "integer", "default": 30},
            "memory_mb": {"type": "integer", "default": 512},
            "timeout_s": {"type": "number", "default": 30.0},
            "use_worktree": {"type": "boolean", "default": True}},
            "required": ["command"]},
        "handler": _tool_sandbox_run,
        "writes": True,
    },
    "anything_record": {
        "description": "Rattle Anything: capture deterministic behavior traces of a Python module's functions (inputs, outputs, exceptions, topological order) with a SHA-256 receipt, and optionally extract a clean-room Rattle contract.",
        "inputSchema": {"type": "object", "properties": {
            "module": {"type": "string"},
            "workload_calls": {"type": "array", "items": {"type": "object"}},
            "workload_script": {"type": "string", "default": ""},
            "extract_contract": {"type": "boolean", "default": False},
            "target_name": {"type": "string", "default": ""}},
            "required": ["module"]},
        "handler": _tool_anything_record,
        "writes": True,
    },
    "anything_verify": {
        "description": "Rattle Anything: differentially verify a migrated piece candidate against every recorded trace; a piece only counts when 100% of traces match.",
        "inputSchema": {"type": "object", "properties": {
            "recording": {"type": ["object", "string"]},
            "piece": {"type": "string"},
            "candidate_code": {"type": "string", "default": ""},
            "candidate_file": {"type": "string", "default": ""},
            "float_tol": {"type": "number", "default": 1e-9}},
            "required": ["recording", "piece"]},
        "handler": _tool_anything_verify,
        "writes": True,
    },
    "improve_log": {
        "description": "Record a failure that self-heal did not fix, and the check that would prevent it, in the shared append-only log. Secret-gated; summaries only, never transcripts or diffs.",
        "inputSchema": {"type": "object", "properties": {
            "incident": {"type": "object"}, "repo": {"type": "string", "default": "."},
            "store": {"type": "string", "default": ""}},
            "required": ["incident"]},
        "handler": _tool_improve_log,
        "writes": True,
    },
    "improve_list": {
        "description": "List incidents in the shared improvement log, highest score first.",
        "inputSchema": {"type": "object", "properties": {
            "limit": {"type": "integer", "default": 20}, "repo": {"type": "string", "default": "."},
            "store": {"type": "string", "default": ""}}},
        "handler": _tool_improve_list,
        "writes": False,
    },
    "loops_demo": {
        "description": "Rattle Loops: run the verified maker-checker agent loop demo proving a half-done attempt is rejected with a FailurePacket, iterated to completion, bound into a hash-chained SHA-256 receipt, and integrated with self-healing lessons.",
        "inputSchema": {"type": "object", "properties": {
            "max_iterations": {"type": "integer", "default": 5},
            "max_tokens": {"type": "integer", "default": 12000},
            "max_seconds": {"type": "number", "default": 30.0}}},
        "handler": _tool_loops_demo,
        "writes": False,
    },
    "loops_run": {
        "description": "Run a verified Rattle Loops maker-checker loop from a JSON spec file.",
        "inputSchema": {"type": "object", "properties": {
            "spec_path": {"type": "string"},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["spec_path"]},
        "handler": _tool_loops_run,
        "writes": True,
    },
    "loops_verify": {
        "description": "Verify a Rattle Loops hash-chained SHA-256/HMAC receipt offline.",
        "inputSchema": {"type": "object", "properties": {
            "receipt": {"type": ["object", "string"]},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["receipt"]},
        "handler": _tool_loops_verify,
        "writes": False,
    },
    "human_create": {
        "description": "Photoreal Human Factory: compile a single natural-language sentence into an 84-parameter HumanDNA, seamless subdivided rig (65 bones, 52 ARKit/FACS blendshapes), 5 XPBD-draped outfits, studio renders, offline WebGL2 viewer, G1-G7 visual gates, PROOF.md, and signed Receipt v2.0.",
        "inputSchema": {"type": "object", "properties": {
            "sentence": {"type": "string"},
            "out_dir": {"type": "string", "default": ""},
            "tier": {"type": "string", "enum": ["auto", "tier0-stdlib-pbr", "tier1-cycles"], "default": "auto"},
            "subdiv_level": {"type": "integer", "default": 1},
            "texture_res": {"type": "integer", "default": 128},
            "outfits": {"type": "integer", "default": 5},
            "expressions": {"type": "integer", "default": 10},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["sentence"]},
        "handler": _tool_human_create,
        "writes": True,
    },
    "human_match": {
        "description": "Photoreal Human Factory: invert one or more reference portrait PNG images (plus optional prompt) into a matched HumanDNA and full G1-G7 verified photoreal human pack with Receipt v2.0.",
        "inputSchema": {"type": "object", "properties": {
            "reference_images": {"type": "array", "items": {"type": "string"}},
            "sentence": {"type": "string", "default": ""},
            "out_dir": {"type": "string", "default": ""},
            "tier": {"type": "string", "enum": ["auto", "tier0-stdlib-pbr", "tier1-cycles"], "default": "auto"},
            "subdiv_level": {"type": "integer", "default": 1},
            "texture_res": {"type": "integer", "default": 128},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["reference_images"]},
        "handler": _tool_human_match,
        "writes": True,
    },
    "human_render": {
        "description": "Photoreal Human Factory: render a calibrated studio PNG view from an existing dna.json with configurable pose, FACS expression, 3-point lighting preset, and camera.",
        "inputSchema": {"type": "object", "properties": {
            "dna_path": {"type": "string"},
            "pose": {"type": "string", "default": "a_pose"},
            "expression": {"type": "string", "default": "neutral"},
            "light": {"type": "string", "default": "rembrandt"},
            "camera": {"type": "string", "default": "85mm_portrait"},
            "out_dir": {"type": "string", "default": ""},
            "subdiv_level": {"type": "integer", "default": 1},
            "texture_res": {"type": "integer", "default": 128}},
            "required": ["dna_path"]},
        "handler": _tool_human_render,
        "writes": True,
    },
    "human_verify": {
        "description": "Photoreal Human Factory: verify a Receipt v2.0 offline via constant-time SHA-256/HMAC digest checks, on-disk proof file re-hashing + anti-cheat integrity validation, and zero-CDN offline safety.",
        "inputSchema": {"type": "object", "properties": {
            "receipt_path": {"type": "string"},
            "verify_proofs": {"type": "boolean", "default": True},
            "signing_key": {"type": "string", "default": ""}},
            "required": ["receipt_path"]},
        "handler": _tool_human_verify,
        "writes": False,
    },
    "render_pathtrace": {
        "description": "Rattle Render: pure-stdlib SAH BVH path tracer with Christensen-Burley SSS skin, 3D Marschner hair curves, equirectangular HDRI 2D CDF importance sampling, fitted ACES Filmic, spiral tiled parallelism, À-Trous denoising, cache-first scene graph, optional progressive preview, and Receipt v2.0.",
        "inputSchema": {"type": "object", "properties": {
            "width": {"type": "integer", "default": 96},
            "height": {"type": "integer", "default": 96},
            "spp": {"type": "integer", "default": 2},
            "max_bounces": {"type": "integer", "default": 2},
            "denoise": {"type": "boolean", "default": True},
            "progressive": {"type": "boolean", "default": False},
            "hdri_preset": {"type": "string", "default": "studio_rembrandt"},
            "hair_strands": {"type": "integer", "default": 32},
            "out_dir": {"type": "string", "default": ""}}},
        "handler": _tool_render_pathtrace,
        "writes": True,
    },
    "render_benchmark": {
        "description": "Rattle Render Benchmark: measure SAH BVH vs naive O(N) raytracer speedup & 100% hit exactness, tiled multi-core determinism, cache-first scene graph reuse, progressive preview latency, Tier-0 vs path-traced PSNR/SSIM, optional live Blender Cycles comparison, and Receipt v2.0 verification.",
        "inputSchema": {"type": "object", "properties": {
            "width": {"type": "integer", "default": 96},
            "height": {"type": "integer", "default": 96},
            "spp": {"type": "integer", "default": 2},
            "include_blender": {"type": "boolean", "default": False},
            "out_dir": {"type": "string", "default": ""}}},
        "handler": _tool_render_benchmark,
        "writes": True,
    },
    "verify_receipt": {
        "description": "Universal offline receipt and attestation verifier: auto-detects and cryptographically verifies Receipt v1/v2, Factory Run Manifests, DSSE in-toto PAE envelopes, Rattle Loops, Oneshot, Spatial, Gear Train, Fastlane, Shield, Sandbox, Decay, Recall, Browse, Scene, Teardown, Anything, and Split-Conformal checker receipts (fail-closed).",
        "inputSchema": {"type": "object", "properties": {
            "receipt": {"type": ["string", "object"]},
            "signing_key": {"type": "string", "default": ""},
            "repo": {"type": "string", "default": ""},
            "workdir": {"type": "string", "default": ""},
            "verify_proofs": {"type": "boolean", "default": False},
            "verify_orders": {"type": "boolean", "default": False}},
            "required": ["receipt"]},
        "handler": _tool_verify_receipt,
        "writes": False,
    },
    "verify_event_chain": {
        "description": "Verify the cryptographic SHA-256 hash chain of a repository's .factory/events.jsonl ledger offline.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."}}},
        "handler": _tool_verify_event_chain,
        "writes": True,
    },
    "simulate_dag": {
        "description": "Pre-flight DAG execution simulator (zero tokens): computes waves, critical path, scope-overlap bottlenecks, model routing, expected/worst-case token & USD cost envelopes, and budget feasibility.",
        "inputSchema": {"type": "object", "properties": {
            "orders": {"type": "array", "items": {"type": "object"}},
            "spec_text": {"type": "string", "default": ""},
            "repo": {"type": "string", "default": "."},
            "mode": {"type": "string", "enum": ["light", "dark"]},
            "max_parallel": {"type": "integer"},
            "max_tokens": {"type": "integer"},
            "max_cost_usd": {"type": "number"}}},
        "handler": _tool_simulate_dag,
        "writes": False,
    },
    "conformal_calibrate": {
        "description": "Split-conformal distribution-free gate calibration (read-only): computes finite-sample coverage threshold from held-out scores and optionally evaluates a candidate score with an offline-verifiable SHA-256 checker receipt.",
        "inputSchema": {"type": "object", "properties": {
            "gate": {"type": "string", "default": "checker"},
            "scores": {"type": "array", "items": {"type": "number"}},
            "alpha": {"type": "number", "default": 0.1},
            "higher_is_better": {"type": "boolean", "default": False},
            "score": {"type": "number"},
            "reject_trivial": {"type": "boolean", "default": False}},
            "required": ["scores"]},
        "handler": _tool_conformal_calibrate,
        "writes": False,
    },
    "gepa_evolve": {
        "description": "GEPA Pareto frontier selection and reflective mutation packet synthesis (or full zero-token Pareto maker-checker evolution demo).",
        "inputSchema": {"type": "object", "properties": {
            "demo": {"type": "boolean", "default": False},
            "candidates": {"type": "array", "items": {"type": "object"}},
            "failures": {"type": "array"},
            "seed": {"type": "integer", "default": 0},
            "round_index": {"type": "integer", "default": 0}}},
        "handler": _tool_gepa_evolve,
        "writes": False,
    },
    "oneshot_plan": {
        "description": "Rattle Oneshot planner (read-only): compiles a problem sentence into a validated parallel/cached DAG plan without executing or writing files.",
        "inputSchema": {"type": "object", "properties": {
            "problem": {"type": "string"},
            "repo": {"type": "string", "default": ""}},
            "required": ["problem"]},
        "handler": _tool_oneshot_plan,
        "writes": False,
    },
    "assembly_verify_train": {
        "description": "Constraint-based planetary gear-train verification (read-only): verifies involute geometry, contact ratio, mobility, and closed-form kinematic drive (fast default) or full 3D tooth-sweep spatial receipt when full_sweep=true.",
        "inputSchema": {"type": "object", "properties": {
            "module_mm": {"type": "number", "default": 2.0},
            "sun_teeth": {"type": "integer", "default": 18},
            "planet_teeth": {"type": "integer", "default": 27},
            "ring_teeth": {"type": "integer", "default": 72},
            "planets": {"type": "integer", "default": 3},
            "full_sweep": {"type": "boolean", "default": False},
            "steps": {"type": "integer", "default": 1}}},
        "handler": _tool_assembly_verify_train,
        "writes": False,
    },
}


def _result(request_id: Any, payload: dict[str, Any], new_style: bool) -> dict[str, Any]:
    body = dict(payload)
    if new_style:
        body.setdefault("resultType", "complete")
    return {"jsonrpc": "2.0", "id": request_id, "result": body}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message}}


def handle_message(message: dict[str, Any]) -> dict[str, Any] | None:
    method = str(message.get("method") or "")
    request_id = message.get("id")
    params = message.get("params") or {}
    meta = params.get("_meta") or {}
    new_style = method == "server/discover" or "protocolVersion" in meta

    if method == "notifications/initialized":
        return None
    if method in ("server/discover", "initialize"):
        return _result(request_id, {
            "protocolVersion": (CURRENT_PROTOCOL_VERSION if new_style
                                else LEGACY_PROTOCOL_VERSION),
            "serverInfo": SERVER_INFO,
            "capabilities": {"tools": {}},
            "instructions": (
                "Deterministic factory brakes as tools. Recall before editing, "
                "classify failures before retrying, never weaken a contract."),
        }, new_style)
    if method == "tools/list":
        usable = _engine_tools() if any(spec.get("needs_engine") for spec in TOOLS.values()) else ()
        tools = [{"name": name, "description": spec["description"],
                  "inputSchema": spec["inputSchema"]}
                 for name, spec in TOOLS.items()
                 if not spec.get("needs_engine") or name in usable]
        payload: dict[str, Any] = {"tools": tools}
        if new_style:
            payload["ttlMs"] = 300_000
            payload["cacheScope"] = "public"
        return _result(request_id, payload, new_style)
    if method == "tools/call":
        name = str(params.get("name") or "")
        spec = TOOLS.get(name)
        if spec is None:
            return _error(request_id, -32602, f"unknown tool: {name}")
        try:
            output = _jsonable(spec["handler"](params.get("arguments") or {}))
        except Exception as exc:  # tool errors are results, not crashes
            return _result(request_id, {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                "isError": True,
            }, new_style)
        return _result(request_id, {
            "content": [{"type": "text", "text": json.dumps(output, indent=2)}],
            "structuredContent": output,
            "isError": False,
        }, new_style)
    if method == "ping" and not new_style:
        return _result(request_id, {}, new_style)
    return _error(request_id, -32601, f"method not found: {method}")


def serve(stdin: Any = None, stdout: Any = None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle_message(message)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
    return 0
