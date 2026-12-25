"""Persistent crash-resumable DAG ledger, event log, and failure memory."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable

from .models import FactoryState, FailureLesson, WorkOrder, utc_now_iso

EVENT_CHAIN_GENESIS = "0" * 64
_EVENT_ENVELOPE_KEYS = frozenset({"prev_hash", "payload_sha256", "entry_hash"})


def _event_canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _event_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _event_entry_hash(prev_hash: str, payload_sha256: str) -> str:
    return _event_sha256(f"{prev_hash}:{payload_sha256}".encode("utf-8"))


def validate_dag(orders: list[WorkOrder]) -> None:
    """Validate unique IDs, existing dependencies, and acyclicity.

    Raises ``ValueError`` with the exact cycle path if invalid.
    """
    by_id: dict[str, WorkOrder] = {}
    for order in orders:
        if order.id in by_id:
            raise ValueError(f"Duplicate work order ID: {order.id}")
        by_id[order.id] = order

    for order in orders:
        for dep in order.depends_on:
            if dep not in by_id:
                raise ValueError(f"Work order {order.id} depends on missing ID: {dep}")
            if dep == order.id:
                raise ValueError(f"Cycle detected: {order.id} -> {order.id}")

    # 0 = unvisited, 1 = visiting, 2 = done
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node_id: str) -> None:
        state[node_id] = 1
        stack.append(node_id)
        for dep in by_id[node_id].depends_on:
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                cycle = " -> ".join(stack[idx:] + [dep])
                raise ValueError(f"Cycle detected: {cycle}")
            if dep_state == 0:
                dfs(dep)
        stack.pop()
        state[node_id] = 2

    for order in orders:
        if state.get(order.id, 0) == 0:
            dfs(order.id)


def _normalize_scope(path_str: str) -> str:
    return path_str.replace("\\", "/").lstrip("./").rstrip("/")


def scopes_overlap(scope_a: Iterable[str], scope_b: Iterable[str]) -> bool:
    """Return True if two file scopes conflict.

    Empty scope means "unbounded/whole repo" and conflicts with everything.
    """
    a = {_normalize_scope(p) for p in scope_a if _normalize_scope(p)}
    b = {_normalize_scope(p) for p in scope_b if _normalize_scope(p)}
    if not a or not b:
        return True
    if a & b:
        return True
    for pa in a:
        for pb in b:
            if pa.startswith(pb + "/") or pb.startswith(pa + "/"):
                return True
    return False


def select_runnable(
    orders: list[WorkOrder],
    in_flight_ids: set[str],
    max_slots: int,
) -> list[WorkOrder]:
    """Select ready work orders obeying DAG dependencies and file-scope exclusivity."""
    if max_slots <= 0:
        return []
    by_id = {o.id: o for o in orders}
    in_flight_orders = [by_id[oid] for oid in in_flight_ids if oid in by_id]

    candidates: list[WorkOrder] = []
    for order in orders:
        if order.status != "pending" or order.id in in_flight_ids:
            continue
        if all(by_id[dep].status == "done" for dep in order.depends_on if dep in by_id):
            candidates.append(order)

    candidates.sort(key=lambda o: (o.priority, o.id))

    selected: list[WorkOrder] = []
    reserved_scopes: list[list[str]] = [o.scope_files for o in in_flight_orders]

    for order in candidates:
        if len(selected) >= max_slots:
            break
        if any(scopes_overlap(order.scope_files, existing) for existing in reserved_scopes):
            continue
        selected.append(order)
        reserved_scopes.append(order.scope_files)

    return selected


def mark_blocked_dependents(orders: list[WorkOrder]) -> list[str]:
    """Mark pending orders whose transitive dependencies failed or are blocked."""
    by_id = {o.id: o for o in orders}
    blocked_now: list[str] = []
    changed = True
    while changed:
        changed = False
        for order in orders:
            if order.status != "pending":
                continue
            bad_deps = [d for d in order.depends_on if d in by_id and by_id[d].status in {"failed", "blocked"}]
            if bad_deps:
                order.status = "blocked"
                order.error = f"blocked by failed dependency: {', '.join(bad_deps)}"
                blocked_now.append(order.id)
                changed = True
    return blocked_now


class FactoryLedger:
    """Thread-safe atomic persistence for state, event stream, and failure memory."""

    def __init__(self, factory_dir: Path) -> None:
        self.factory_dir = Path(factory_dir)
        self.state_path = self.factory_dir / "state.json"
        self.events_path = self.factory_dir / "events.jsonl"
        self.memory_path = self.factory_dir / "memory.jsonl"
        self.receipts_dir = self.factory_dir / "receipts"
        self._lock = threading.Lock()
        self.factory_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)

    def save_state(self, state: FactoryState) -> None:
        state.updated_at = utc_now_iso()
        state.recompute_usage()
        payload = json.dumps(state.to_dict(), indent=2, sort_keys=False) + "\n"
        with self._lock:
            tmp_path = self.state_path.with_suffix(".json.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self.state_path)

    def load_state(self) -> FactoryState | None:
        if not self.state_path.is_file():
            return None
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return FactoryState.from_dict(raw)

    def _load_chain_tip_unlocked(self) -> tuple[int, str]:
        if not self.events_path.is_file():
            return 0, EVENT_CHAIN_GENESIS
        lines = [ln.strip() for ln in self.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0, EVENT_CHAIN_GENESIS
        try:
            last = json.loads(lines[-1])
        except json.JSONDecodeError:
            return len(lines), EVENT_CHAIN_GENESIS
        if isinstance(last, dict) and isinstance(last.get("entry_hash"), str) and len(last["entry_hash"]) == 64:
            seq = int(last.get("seq", len(lines)))
            return seq, last["entry_hash"]
        return len(lines), EVENT_CHAIN_GENESIS

    def append_event(self, event_type: str, **fields: Any) -> None:
        with self._lock:
            last_seq, prev_hash = self._load_chain_tip_unlocked()
            payload = {"seq": last_seq + 1, "ts": utc_now_iso(), "event": event_type, **fields}
            payload_sha = _event_sha256(_event_canonical_bytes(payload))
            entry_hash = _event_entry_hash(prev_hash, payload_sha)
            record = {
                **payload,
                "prev_hash": prev_hash,
                "payload_sha256": payload_sha,
                "entry_hash": entry_hash,
            }
            line = json.dumps(record, sort_keys=True) + "\n"
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def verify_event_chain(self) -> tuple[bool, list[str], str]:
        """Verify cryptographic hash-chain continuity across ``events.jsonl``."""
        errors: list[str] = []
        if not self.events_path.is_file():
            return True, [], EVENT_CHAIN_GENESIS
        lines = [ln.strip() for ln in self.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return True, [], EVENT_CHAIN_GENESIS

        prev = EVENT_CHAIN_GENESIS
        for idx, raw_line in enumerate(lines, start=1):
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"event[{idx}]: invalid JSON ({exc})")
                continue
            if not isinstance(record, dict):
                errors.append(f"event[{idx}]: entry is not a JSON object")
                continue
            if record.get("seq") != idx:
                errors.append(f"event[{idx}]: expected seq={idx}, got {record.get('seq')!r}")
            link_prev = str(record.get("prev_hash") or "")
            if not hmac.compare_digest(link_prev, prev):
                errors.append(f"event[{idx}]: prev_hash mismatch (broken event chain)")
            payload = {k: v for k, v in record.items() if k not in _EVENT_ENVELOPE_KEYS}
            expected_payload_sha = _event_sha256(_event_canonical_bytes(payload))
            recorded_payload_sha = str(record.get("payload_sha256") or "")
            if not hmac.compare_digest(recorded_payload_sha, expected_payload_sha):
                errors.append(f"event[{idx}]: payload_sha256 mismatch (event tampered)")
            expected_entry_hash = _event_entry_hash(link_prev, expected_payload_sha)
            recorded_entry_hash = str(record.get("entry_hash") or "")
            if not hmac.compare_digest(recorded_entry_hash, expected_entry_hash):
                errors.append(f"event[{idx}]: entry_hash mismatch")
            prev = recorded_entry_hash if len(recorded_entry_hash) == 64 else expected_entry_hash

        return len(errors) == 0, errors, prev

    def load_events(self) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        events: list[dict[str, Any]] = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        return events

    def load_lessons(self) -> list[FailureLesson]:
        if not self.memory_path.is_file():
            return []
        lessons: list[FailureLesson] = []
        for line in self.memory_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                lessons.append(FailureLesson.from_dict(json.loads(line)))
        return lessons

    def record_lesson(
        self,
        signature: str,
        file_globs: list[str],
        lesson_text: str,
        *,
        category: str = "",
        sample_bad_snippet: str = "",
        banned_pattern: str = "",
        fix_guidance: str = "",
    ) -> FailureLesson:
        """Deduplicate by normalized signature and persist to ``memory.jsonl``."""
        from .learning import normalize_signature
        norm_sig = normalize_signature(signature)
        digest = hashlib.sha256(norm_sig.encode("utf-8")).hexdigest()[:10]
        clean_lesson = " ".join(lesson_text.strip().split())[:300]
        clean_globs = [_normalize_scope(g) for g in file_globs if _normalize_scope(g)] or ["*"]

        with self._lock:
            existing = self.load_lessons()
            for item in existing:
                if item.id == f"L-{digest}" or item.signature == norm_sig:
                    item.hit_count += 1
                    item.lesson = clean_lesson
                    if category:
                        item.category = category
                    if sample_bad_snippet:
                        item.sample_bad_snippet = sample_bad_snippet[:400]
                    if banned_pattern:
                        item.banned_pattern = banned_pattern[:300]
                    if fix_guidance:
                        item.fix_guidance = fix_guidance[:400]
                    for g in clean_globs:
                        if g not in item.file_globs:
                            item.file_globs.append(g)
                    self._rewrite_lessons(existing)
                    return item

            new_item = FailureLesson(
                id=f"L-{digest}",
                signature=norm_sig,
                file_globs=clean_globs,
                lesson=clean_lesson,
                category=category,
                sample_bad_snippet=sample_bad_snippet[:400],
                banned_pattern=banned_pattern[:300],
                fix_guidance=fix_guidance[:400],
            )
            existing.append(new_item)
            self._rewrite_lessons(existing)
            return new_item

    def update_lesson_status(
        self,
        lesson_id: str,
        status: str,
        check_id: str = "",
    ) -> FailureLesson | None:
        """Update lifecycle status and linked check ID for a stored lesson."""
        with self._lock:
            existing = self.load_lessons()
            for item in existing:
                if item.id == lesson_id:
                    item.status = status
                    if check_id:
                        item.check_id = check_id
                    self._rewrite_lessons(existing)
                    return item
        return None

    def increment_blocks_prevented(self, lesson_id: str, count: int = 1) -> FailureLesson | None:
        """Record that an enforced check graduated from a lesson blocked a violation."""
        with self._lock:
            existing = self.load_lessons()
            for item in existing:
                if item.id == lesson_id:
                    item.blocks_prevented += max(1, count)
                    self._rewrite_lessons(existing)
                    return item
        return None

    def _rewrite_lessons(self, lessons: list[FailureLesson]) -> None:
        tmp_path = self.memory_path.with_suffix(".jsonl.tmp")
        body = "".join(json.dumps(item.to_dict(), sort_keys=True) + "\n" for item in lessons)
        tmp_path.write_text(body, encoding="utf-8")
        os.replace(tmp_path, self.memory_path)

    def write_receipt(self, work_order_id: str, receipt_data: dict[str, Any]) -> Path:
        path = self.receipts_dir / f"{work_order_id}.json"
        payload = json.dumps(receipt_data, indent=2, sort_keys=True) + "\n"
        with self._lock:
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        return path
