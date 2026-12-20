"""Markdown spec parser, GitHub Issues intake, and draft PR handoff."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .models import WorkOrder

_CHECKBOX_RE = re.compile(r"^\s*[-*]\s+\[\s*\]\s+(.+)$")
_HARD_HINT_RE = re.compile(r"\b(security|crypto|auth|lock|race|concurrency|migration|architecture|hard)\b", re.I)


def parse_markdown_spec(spec_text: str) -> list[WorkOrder]:
    """Deterministic offline fallback parser turning markdown checklist items into work orders."""
    orders: list[WorkOrder] = []
    current_title = "Specification Task"
    for line in spec_text.splitlines():
        if line.startswith("#"):
            current_title = line.lstrip("#").strip() or current_title
            continue
        match = _CHECKBOX_RE.match(line)
        if match:
            item = match.group(1).strip()
            idx = len(orders) + 1
            tags: list[str] = []
            complexity = 0.3
            if _HARD_HINT_RE.search(item):
                tags.append("hard")
                complexity = 0.8
            orders.append(
                WorkOrder(
                    id=f"WO-{idx:02d}",
                    title=item[:80],
                    description=f"From section '{current_title}': {item}",
                    complexity=complexity,
                    tags=tags,
                    priority=idx * 10,
                )
            )
    if not orders:
        body = spec_text.strip()
        if not body:
            raise ValueError("Specification text is empty")
        orders.append(
            WorkOrder(
                id="WO-01",
                title=current_title[:80],
                description=body[:1200],
                complexity=0.8 if _HARD_HINT_RE.search(body) else 0.35,
                tags=["hard"] if _HARD_HINT_RE.search(body) else [],
                priority=10,
            )
        )
    return orders


def fetch_github_issues(repo_root: Path, label: str = "factory-ready", limit: int = 20) -> list[WorkOrder]:
    """Import labeled GitHub Issues via ``gh`` CLI as work orders."""
    cmd = [
        "gh",
        "issue",
        "list",
        "--label",
        label,
        "--limit",
        str(limit),
        "--json",
        "number,title,body,labels",
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh issue list failed: {proc.stderr.strip() or proc.stdout.strip()}")

    raw_items = json.loads(proc.stdout or "[]")
    orders: list[WorkOrder] = []
    for item in raw_items:
        num = int(item["number"])
        title = str(item.get("title", f"Issue #{num}"))
        body = str(item.get("body", "") or "")
        labels = [str(lbl.get("name", "")).lower() for lbl in item.get("labels", []) if isinstance(lbl, dict)]
        is_hard = "hard" in labels or bool(_HARD_HINT_RE.search(f"{title} {body}"))
        orders.append(
            WorkOrder(
                id=f"GH-{num}",
                title=title,
                description=body,
                complexity=0.8 if is_hard else 0.35,
                tags=["hard"] if is_hard else [],
                priority=num,
            )
        )
    return orders


def create_draft_pr(repo_root: Path, order: WorkOrder, base_branch: str, receipt_summary: str = "") -> str:
    """Open a draft pull request for a completed light-mode work order."""
    body_lines = [
        f"Automated work order **{order.id}**: {order.title}",
        "",
        f"- Commit: `{order.commit_sha}`",
        f"- Assigned tier: `{order.assigned_tier}`",
        f"- Attempts: `{len(order.attempts)}`",
    ]
    if order.receipt_path:
        body_lines.append(f"- Receipt: `{order.receipt_path}`")
    if receipt_summary:
        body_lines.extend(["", "```", receipt_summary.strip(), "```"])

    cmd = [
        "gh",
        "pr",
        "create",
        "--draft",
        "--base",
        base_branch,
        "--head",
        order.branch,
        "--title",
        f"factory({order.id}): {order.title}",
        "--body",
        "\n".join(body_lines),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh pr create failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()
