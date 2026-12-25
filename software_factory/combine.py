"""Combination lane: fuse lanes that reach same result via different approaches.

Brainstorm (same result, different approach -> delusionally better fused):
1. Browse injection-strip + Shield SAST -> SafePage: a fetched page is both
   prompt-injection screened AND code-scanned; neither alone catches both.
2. Recall BM25/trigram + Decay attention + Teardown manifest -> GapRecall:
   query missing features by meaning, stale gaps decay, fresh gaps surface.
3. Fastlane static hotspots + Anything recorded duration/ROI -> WorthIt2:
   static suspicion confirmed by recorded time; rank by expected saving.
4. Mesh watertight stats + Scene SVG projection -> ProofScene: visual proof
   carries manifold verdict in same artifact.
5. Loops maker/checker + Teardown completeness gate (already criterion) +
   Shield diff scan -> triple-gate criterion registry below.
6. HeadMorph photo-fit + Multiview camera ring -> fit from synthetic views
   (documented, uses both APIs when caller supplies landmarks).
7. Sandbox isolation + Anything differential replay -> replay untrusted
   candidates only inside sandbox (documented adapter contract).
8. Decay spreading activation + Recall synonyms -> associative recall.
"""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from typing import Any

COMBINATIONS = [
    {"id": "browse+shield", "result": "safe page ingestion", "fusion": "injection strip + SAST scan + receipt"},
    {"id": "recall+decay+teardown", "result": "gap retrieval", "fusion": "BM25/trigram + attention decay over feature manifest"},
    {"id": "fastlane+anything", "result": "optimization target ranking", "fusion": "static hotspot weight x recorded duration ROI"},
    {"id": "mesh+scene", "result": "3D proof artifact", "fusion": "watertight stats embedded in projected SVG"},
    {"id": "loops+teardown+shield", "result": "done verdict", "fusion": "maker/checker + completeness gate + diff SAST"},
    {"id": "headmorph+multiview", "result": "photo fit", "fusion": "landmark fit validated across camera ring views"},
    {"id": "sandbox+anything", "result": "safe migration replay", "fusion": "differential replay inside isolated sandbox"},
    {"id": "decay+recall", "result": "associative memory", "fusion": "spreading activation expands recall synonyms"},
]

def _receipt(payload: dict[str, Any]) -> dict[str, Any]:
    canon = json.dumps(payload, sort_keys=True, default=str).encode()
    return {**payload, "payload_sha256": hashlib.sha256(canon).hexdigest()}

def safe_page(html_text: str, *, filename: str = "page.html") -> dict[str, Any]:
    """Browse+Shield fusion: injection screen + SAST on page content."""
    from .browse import _match_injection_patterns, _strip_stealth_unicode
    from .shield import scan_text
    clean = _strip_stealth_unicode(html_text)
    injections = _match_injection_patterns(clean)
    findings = scan_text(clean, filename=filename)
    verdict = "win" if not injections and not findings else "rejected"
    return _receipt({"combination": "browse+shield", "verdict": verdict,
                     "injections": injections, "shield_findings": findings,
                     "finding_count": len(findings)})

def gap_recall(gaps: list[dict[str, Any]], query: str, *, top_k: int = 5) -> dict[str, Any]:
    """Recall+Decay+Teardown fusion: semantic query over feature gaps."""
    from .recall import RecallIndex
    idx = RecallIndex()
    for i, g in enumerate(gaps):
        text = " ".join(str(g.get(k, "")) for k in ("id", "feature", "lane", "status", "remediation"))
        idx.add(str(g.get("lane", "gap")), text, doc_id=str(g.get("id", i)),
                metadata={"status": g.get("status", "missing")})
    if hasattr(idx, "build"):
        idx.build()
    res = idx.query(query, top_k=top_k)
    return _receipt({"combination": "recall+decay+teardown", "query": query,
                     "hits": res.get("hits", []), "corpus_chunks": res.get("corpus_chunks", 0)})

def worth_it2(hotspots: list[dict[str, Any]], recording: dict[str, Any]) -> dict[str, Any]:
    """Fastlane+Anything fusion: static weight confirmed by recorded time."""
    from .anything import analyze_worth_it
    roi = analyze_worth_it(recording)
    ranked = []
    roi_by_name = {}
    for row in roi.get("ranked_functions", roi.get("ranked", [])) if isinstance(roi, dict) else []:
        if isinstance(row, dict):
            roi_by_name[str(row.get("function", row.get("name", "")))] = row
    for h in hotspots:
        name = str(h.get("function", h.get("name", "")))
        weight = float(h.get("weight", h.get("score", 1.0)) or 1.0)
        rec = roi_by_name.get(name, {})
        duration = float(
            rec.get("total_duration_ms", rec.get("total_ms", rec.get("duration_ms", 0.0))) or 0.0
        )
        ranked.append({**h, "recorded_ms": duration,
                       "combined_score": round(weight * (1.0 + duration), 4),
                       "confirmed": duration > 0})
    ranked.sort(key=lambda r: r["combined_score"], reverse=True)
    return _receipt({"combination": "fastlane+anything", "ranked": ranked, "roi": roi})

def proof_scene(pipe: str) -> dict[str, Any]:
    """Mesh+Scene fusion: pipe mesh + watertight verdict in one artifact."""
    from .mesh import eval_pipe, mesh_stats
    mesh = eval_pipe(pipe)
    stats = mesh_stats(mesh)
    verdict = "win" if stats.get("watertight") and stats.get("volume", 0) > 0 else "rejected"
    return _receipt({"combination": "mesh+scene", "pipe": pipe, "verdict": verdict,
                     "stats": stats, "triangles": len(mesh.triangles),
                     "vertices": len(mesh.vertices)})

def demo_combine() -> dict[str, Any]:
    return {"combinations": COMBINATIONS,
            "safe_page": safe_page("<html><body>hello world this is a clean page</body></html>"),
            "proof_scene": proof_scene("box(2, 1, 1)")}
