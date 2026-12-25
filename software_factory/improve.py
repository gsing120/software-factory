"""One append-only log of what failed, why self-heal did not fix it, and what
check would prevent it. Repeats become executable checks.

The log is a hash chain of JSON lines, shared by every agent and project. It is
never rewritten: a repeat, a status change and a link are new events. Every text
field passes a secret gate before anything reaches disk.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias

from .bans import rules_from_text, scan_repo_baseline, self_test_rules
from .check import RULES_FILE, verify_check_receipt
from .findings import Verdict
from .ids import GitSha, HmacKey, LessonId, RuleId
from .learning import (
    add_steering_item, choose_rung, graduate_lesson, may_auto_promote_check, normalize_signature,
    propose_check_for_lesson,
)
from .ledger import FactoryLedger
from .lifecycle import FailureCategory, IllegalTransition, ImproveStatus, advance, parse_state
from .models import FailureLesson
from .policy import snapshot_from_base, snapshot_from_worktree

try:
    import fcntl
    HAS_LOCK = True
except ImportError:  # pragma: no cover - not POSIX; the store then refuses to write
    HAS_LOCK = False

IMPROVE_SCHEMA = "sf-improve/1"
GENESIS = "genesis"
STORE_NAME = "factory-improvements.jsonl"
FALLBACK_NAME = "improvements.jsonl"
SEVERITY_WEIGHT: Mapping[str, int] = {"low": 1, "medium": 2, "high": 4, "critical": 8}
MIN_HITS_TO_GRADUATE = 2
MAX_DEPTH = 1
DEPTH_VAR = "SF_IMPROVE_DEPTH"
NEVER_AUTO: frozenset[FailureCategory] = frozenset(
    {FailureCategory.TAMPER, FailureCategory.CONTRACT, FailureCategory.AUTH})
AGENTS = ("claude-code", "agy", "muse", "gurvir", "factory")
MISSING = ("check", "type", "lint", "test", "gate", "routing", "none", "unknown")
KINDS = ("ban", "branded_type", "lint", "test", "gate", "routing", "doc", "none")
GRADUATING_RUNGS = frozenset({"ban", "branded_type", "enum", "test"})
MAX_EVIDENCE = 5
MAX_TOTAL = 8000

# Field -> longest text it may hold.
LIMITS: Mapping[str, int] = {
    "agent": 40, "model": 100, "route": 100, "project": 100, "repo": 200, "task": 200,
    "work_order": 100, "running": 300, "failed.signature": 160, "failed.detail": 600,
    "why.root_cause": 600, "why.evidence": 200, "unhealed.classification": 20,
    "unhealed.missing": 20, "unhealed.reason": 400, "prevention.kind": 20,
    "prevention.suggestion": 600, "prevention.pattern": 300, "prevention.sample_bad": 400,
    "prevention.sample_good": 400, "severity": 10, "tags": 40, "note": 400,
}
_REQUIRED = ("agent", "project", "task", "running", "failed.signature", "why.root_cause",
             "unhealed.classification", "unhealed.missing", "unhealed.reason",
             "prevention.kind", "prevention.suggestion", "severity")
_GROUPS: Mapping[str, tuple[str, ...]] = {
    "failed": ("signature", "detail"),
    "why": ("root_cause",),
    "unhealed": ("classification", "missing", "reason"),
    "prevention": ("kind", "suggestion", "pattern", "sample_bad", "sample_good"),
}
_TOP = ("agent", "model", "route", "project", "repo", "task", "work_order", "running", "severity")

# The six patterns of ~/workspace/shared-memory/shared_memory.py (BLOCKED),
# copied so the gate holds where that file is not installed, plus the shapes
# those six miss: PREFIXED_KEY=, "password": and the current vendor prefixes.
_BLOCKED: tuple[tuple[str, str], ...] = (
    (r"(?i)\b(api[_-]?key|secret|password|passwd|token|cookie|session|credential|private[_-]?key)\b\s*[:=]",
     "credential assignment"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key block"),
    (r"(?i)(api[_-]?key|secret|password|passwd|credential|private[_-]?key)\w*[\"']?\s*[:=]",
     "credential assignment"),
    (r"(?i)(token|cookie|session)\w*[\"']?\s*[:=]\s*(?!\d{1,9}\b)[^\s\d]", "credential assignment"),
    (r"(?i)\bbearer\s+[-._~+/=A-Za-z0-9]{16,}", "bearer token"),
    (r"\b(sk|ghp|gho|xox[baprs]|AKIA)[-_A-Za-z0-9]{12,}\b", "key-shaped string"),
    (r"\b(gh[pousr]_|github_pat_|glpat-|hf_|npm_|pypi-|AIza|ASIA|[rs]k_live_)[-_A-Za-z0-9]{12,}", "key-shaped string"),
    (r"\beyJ[-_A-Za-z0-9]{8,}\.[-_A-Za-z0-9]{8,}\.", "signed web token"),
    (r"\b\d{3}[- ]\d{3}[- ]\d{4}\b", "phone-number-shaped string"),
    (r"(?i)\b(patient|diagnosis|chart|mrn|health card|sin|social insurance)\b",
     "health/identity record language"),
    (r"(?i)\b(client list|lead list|email list|bought list)\b", "third-party personal data list"),
)
_DIFF = re.compile(r"diff --git|^@@ -", re.M)
_DIFF_LINE = re.compile(r"^[+-](?=[^\s])", re.M)
_SPEAKER = re.compile(r"^\s*(user|assistant|human|system)\s*:", re.M | re.I)
_HOME = re.compile(r"(?:/home|/Users)/[^/\s:'\"]+(?=/|\b)")
_ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")


# What a cleaned incident holds: text, flags, and groups of them.
_Clean: TypeAlias = "str | bool | list[str] | Mapping[str, _Clean]"


class ImproveError(Exception):
    """Refused: the gate, a broken chain or an illegal move."""


class NotEligible(ImproveError):
    """The incident may not be turned into a check by this tool."""


class SelfLogError(Exception):
    """A failure of this module could not be recorded either."""


@dataclass(frozen=True, slots=True)
class IncidentView:
    id: str
    event: Mapping[str, object]
    status: ImproveStatus
    hit_count: int
    first_ts: str
    last_ts: str
    projects: tuple[str, ...]
    score: int
    receipt_sha256: str
    seq: int = 0
    rule_id: str = ""

    def to_dict(self) -> dict[str, object]:
        event = self.event
        return {
            "id": self.id, "status": self.status.value, "hit_count": self.hit_count, "score": self.score,
            "severity": event.get("severity"), "projects": list(self.projects), "first_ts": self.first_ts,
            "last_ts": self.last_ts, "signature": _group(event, "failed").get("signature"),
            "prevention": _group(event, "prevention").get("kind"),
            "missing": _group(event, "unhealed").get("missing"), "rule_id": self.rule_id,
            "receipt_sha256": self.receipt_sha256,
        }


def _group(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data.get(name)
    return value if isinstance(value, Mapping) else {}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(data: Mapping[str, object]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def event_hash(event: Mapping[str, object]) -> str:
    body = {k: v for k, v in event.items() if k not in ("hash", "sig")}
    return hashlib.sha256(_canonical(body)).hexdigest()


def scrub(text: str) -> str:
    """Home folders become ``~`` so no user name reaches the shared log."""
    home = str(Path.home())
    if len(home) > 1:
        text = text.replace(home, "~")
    return _HOME.sub("~", text)


def signature_of(raw: str) -> str:
    return normalize_signature(_ISO.sub("<ts>", scrub(raw)))


def gate(text: str) -> list[str]:
    """Why this text may not be stored. Never includes the matched text."""
    reasons = [f"blocked pattern: {label}" for pattern, label in _BLOCKED if re.search(pattern, text)]
    if _DIFF.search(text) or len(_DIFF_LINE.findall(text)) >= 3:
        reasons.append("blocked pattern: diff")
    if len(_SPEAKER.findall(text)) >= 2:
        reasons.append("blocked pattern: transcript")
    if len(text) > MAX_TOTAL:
        reasons.append(f"over {MAX_TOTAL} characters")
    return reasons


def dedupe_key(signature: str, missing: str, kind: str) -> str:
    return hashlib.sha256(f"{signature}\n{missing}\n{kind}".encode("utf-8")).hexdigest()[:16]


def _external_gate(folder: Path, text: str) -> list[str]:
    """The shared memory store's own gate, when it sits beside this store."""
    source = folder / "shared_memory.py"
    if not source.is_file():
        return []
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec = importlib.util.spec_from_file_location("_sf_shared_memory_gate", source)
        if spec is None or spec.loader is None:
            return ["shared gate could not be loaded"]
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        found = module.gate(text, "lesson")
        return [f"shared gate: {reason}" for reason in found]
    except Exception as exc:  # fail closed: an unreadable gate refuses the entry
        return [f"shared gate failed: {type(exc).__name__}"]
    finally:
        sys.dont_write_bytecode = previous


def _fields(incident: Mapping[str, object]) -> tuple[dict[str, object], list[str]]:
    """The incident reduced to known fields, scrubbed, with every reason to refuse it."""
    reasons: list[str] = []

    def text(name: str, source: Mapping[str, object], slot: str) -> str:
        value = source.get(slot, "")
        if not isinstance(value, str):
            reasons.append(f"{name}: expected text")
            return ""
        clean = scrub(value.strip())
        if len(clean) > LIMITS[name]:
            reasons.append(f"{name}: over {LIMITS[name]} characters")
        return clean

    clean: dict[str, object] = {name: text(name, incident, name) for name in _TOP}
    for group, names in _GROUPS.items():
        source = _group(incident, group)
        clean[group] = {name: text(f"{group}.{name}", source, name) for name in names}
    failed, why, unhealed = (dict(_group(clean, name)) for name in ("failed", "why", "unhealed"))
    evidence = _group(incident, "why").get("evidence", [])
    if not isinstance(evidence, list) or len(evidence) > MAX_EVIDENCE:
        reasons.append(f"why.evidence: at most {MAX_EVIDENCE} pointers")
        evidence = []
    why["evidence"] = [text("why.evidence", {"item": item}, "item") for item in evidence]
    unhealed["heal_attempted"] = bool(_group(incident, "unhealed").get("heal_attempted", False))
    tags = incident.get("tags", [])
    if not isinstance(tags, list) or len(tags) > 8:
        reasons.append("tags: at most 8 words")
        tags = []
    clean.update(failed=failed, why=why, unhealed=unhealed,
                 tags=[text("tags", {"item": t}, "item") for t in tags])

    for name in _REQUIRED:
        outer, _, inner = name.partition(".")
        value = _group(clean, outer).get(inner) if inner else clean.get(outer)
        if not value:
            reasons.append(f"{name}: required")
    closed: Sequence[tuple[str, object, Sequence[str]]] = (
        ("agent", clean.get("agent"), AGENTS),
        ("severity", clean.get("severity"), tuple(SEVERITY_WEIGHT)),
        ("unhealed.classification", unhealed.get("classification"), tuple(c.value for c in FailureCategory)),
        ("unhealed.missing", unhealed.get("missing"), MISSING),
        ("prevention.kind", _group(clean, "prevention").get("kind"), KINDS),
    )
    reasons.extend(f"{name}: must be one of {', '.join(allowed)}"
                   for name, value, allowed in closed if value and value not in allowed)

    for part in _texts(clean):
        reasons.extend(gate(part))
    if sum(len(part) for part in _texts(clean)) > MAX_TOTAL:
        reasons.append(f"over {MAX_TOTAL} characters in total")
    if not reasons:
        failed["signature"] = signature_of(str(failed["signature"]))
    return clean, list(dict.fromkeys(reasons))


def _texts(value: _Clean) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)


def _env_depth() -> int:
    raw = os.environ.get(DEPTH_VAR, "")
    return int(raw) if raw.isdigit() else 0


_MIRROR_TITLE = "# Factory improvement log"


class ImproveStore:
    def __init__(self, path: Path, *, local_fallback: bool = False, shared_folder: Path | None = None) -> None:
        self.path = Path(path)
        self.local_fallback = local_fallback
        self._shared_folder = shared_folder

    @classmethod
    def resolve(cls, repo: Path | None = None, env: Mapping[str, str] | None = None,
                explicit: str = "") -> ImproveStore:
        values = os.environ if env is None else env
        home = Path(values["HOME"]) if values.get("HOME") else Path.home()
        named = values.get("SF_SHARED_MEMORY_DIR")
        shared = Path(named).expanduser() if named else home / "workspace" / "shared-memory"
        chosen = explicit or values.get("SF_IMPROVE_STORE")
        if chosen:
            return cls(Path(chosen).expanduser(), shared_folder=shared)
        if named or shared.is_dir():
            return cls(shared / STORE_NAME, shared_folder=shared)
        return cls(Path(repo or ".") / ".factory" / FALLBACK_NAME, local_fallback=True)

    def _runs_shared_gate(self) -> bool:
        """Only the shared-memory folder may supply Python to run, never a folder a caller or a clone chose."""
        folder = self._shared_folder
        return folder is not None and not self.local_fallback and self.path.parent.resolve() == folder.resolve()

    def _refuse_foreign_mirror(self) -> None:
        """The mirror is rewritten on every append, so it may only replace a file this log wrote."""
        target = self.path.with_suffix(".md")
        if target == self.path:
            raise ImproveError(f"{self.path.name}: the store must not be a .md file")
        if target.is_file():
            with target.open(encoding="utf-8", errors="replace") as handle:
                if handle.readline().strip() != _MIRROR_TITLE:
                    raise ImproveError(f"{target.name} exists and is not this log's mirror; choose another store name")

    def _read(self) -> list[dict[str, object]]:
        if not self.path.is_file():
            return []
        events: list[dict[str, object]] = []
        # Only "\n" ends a record: str.splitlines also breaks on U+2028 and friends, which text may hold.
        lines = self.path.read_bytes().decode("utf-8").split("\n")
        for number, line in enumerate(lines[:-1] if not lines[-1] else lines, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                raise ImproveError(f"seq {number}: the line is not JSON; run `sf improve doctor`") from None
            if not isinstance(event, dict):
                raise ImproveError(f"seq {number}: the line is not an event; run `sf improve doctor`")
            events.append(event)
        return events

    def verify_chain(self) -> tuple[bool, list[str]]:
        try:
            events = self._read()
        except (ImproveError, OSError, UnicodeDecodeError) as exc:
            return False, [str(exc)]
        errors: list[str] = []
        prev = GENESIS
        for number, event in enumerate(events, 1):
            if event.get("seq") != number:
                errors.append(f"seq {number}: recorded seq is {event.get('seq')!r}")
            if event.get("prev") != prev:
                errors.append(f"seq {number}: does not link to the line before it")
            if event.get("hash") != event_hash(event):
                errors.append(f"seq {number}: hash does not match the line")
            prev = str(event.get("hash"))
        return not errors, errors

    def doctor(self) -> dict[str, object]:
        ok, errors = self.verify_chain()
        key = HmacKey.from_env()
        events = self._read() if ok else []
        unsigned = 0
        if key is not None:
            for event in events:
                sig = str(event.get("sig", ""))
                if not sig:
                    unsigned += 1
                elif not hmac.compare_digest(sig, key.sign(str(event.get("hash")).encode("ascii"))):
                    errors.append(f"seq {event.get('seq')}: signature does not match this key")
        return {
            "ok": not errors, "errors": errors, "events": len(events), "unsigned": unsigned,
            "anchored": key is not None and bool(events) and not unsigned and not errors,
            "store": scrub(str(self.path)), "local_fallback": self.local_fallback,
        }

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if not HAS_LOCK:  # pragma: no cover - not POSIX
            raise ImproveError("this platform has no fcntl file lock, so the store is read-only")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{self.path}.lock", "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _append(self, events: list[dict[str, object]], body: Mapping[str, object]) -> dict[str, object]:
        """Chain one event onto ``events``. The caller holds the lock."""
        event: dict[str, object] = {
            "schema": IMPROVE_SCHEMA, "seq": len(events) + 1, **body,
            "prev": str(events[-1]["hash"]) if events else GENESIS,
        }
        event["hash"] = event_hash(event)
        key = HmacKey.from_env()
        if key is not None:
            event["sig"] = key.sign(str(event["hash"]).encode("ascii"))
        line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.path, "ab") as handle:
            size = handle.seek(0, os.SEEK_END)
            try:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            except OSError:  # a full disk must not leave half a record behind
                os.ftruncate(handle.fileno(), size)
                raise
        events.append(event)
        return event

    def _checked(self) -> list[dict[str, object]]:
        self._refuse_foreign_mirror()
        ok, errors = self.verify_chain()
        if not ok:
            raise ImproveError(f"the chain is broken ({errors[0]}); run `sf improve doctor`")
        return self._read()

    def log(self, incident: Mapping[str, object]) -> dict[str, object]:
        clean, reasons = _fields(incident)
        declared = incident.get("depth", 0)
        depth = max(declared if isinstance(declared, int) else 0, _env_depth())
        if depth > MAX_DEPTH:
            reasons.append(f"depth {depth} is over {MAX_DEPTH}: a failure about failures about failures")
        if not reasons and self._runs_shared_gate():
            reasons = _external_gate(self.path.parent, "\n".join(t for t in _texts(clean) if t))
        if reasons:
            return {"ok": False, "reasons": reasons}
        missing = str(_group(clean, "unhealed")["missing"])
        kind = str(_group(clean, "prevention")["kind"])
        key = dedupe_key(str(_group(clean, "failed")["signature"]), missing, kind)
        with self._locked():
            events = self._checked()
            known = next((e for e in events
                          if e.get("event") == "incident" and e.get("dedupe_key") == key), None)
            if known is None:
                ref = hashlib.sha256(f"{key}\n{len(events) + 1}".encode("utf-8")).hexdigest()[:12]
                self._append(events, {"event": "incident", "id": ref, "ts": _now(), **clean,
                                      "dedupe_key": key, "depth": depth})
            else:
                ref = str(known["id"])
                self._append(events, {"event": "hit", "ref": ref, "ts": _now(), "agent": clean["agent"],
                                      "project": clean["project"], "task": clean["task"]})
            views = _fold(events)
            self._mirror(views)
        hits = next(v.hit_count for v in views if v.id == ref)
        return {"ok": True, "id": ref, "dedupe_key": key, "hit_count": hits, "deduped": known is not None}

    def transition(self, ref: str, to: ImproveStatus, *, by: str, note: str = "",
                   receipt: Path | None = None, rule_id: RuleId | None = None) -> dict[str, object]:
        clean_note = scrub(note.strip())[:LIMITS["note"]]
        reasons = gate(clean_note)
        if by not in AGENTS:
            reasons.append(f"by: must be one of {', '.join(AGENTS)}")
        if reasons:
            raise ImproveError("; ".join(reasons))
        record: dict[str, object] = {"path": "", "sha256": "", "signed": False}
        if receipt is not None:
            raw = receipt.read_bytes()
            record = {"path": scrub(str(receipt)), "sha256": hashlib.sha256(raw).hexdigest(),
                      "signed": bool(json.loads(raw).get("signed"))}
        with self._locked():
            events = self._checked()
            view = next((v for v in _fold(events) if v.id == ref), None)
            if view is None:
                raise ImproveError(f"no incident {ref!r}")
            try:
                advance(view.status, to)
            except IllegalTransition as exc:
                raise ImproveError(str(exc)) from None
            event = self._append(events, {
                "event": "status", "ref": ref, "from": view.status.value, "to": to.value, "by": by,
                "note": clean_note, "rule_id": str(rule_id or ""), "receipt": record, "ts": _now()})
            self._mirror(_fold(events))
        return event

    def fold(self) -> list[IncidentView]:
        return _fold(self._read())

    def _mirror(self, views: Sequence[IncidentView]) -> Path:
        target = self.path.with_suffix(".md")
        lines = [_MIRROR_TITLE, "",
                 "Derived from the .jsonl file beside this one. Do not edit; it is rewritten on every append.", ""]
        for view in rank(views):
            data = view.to_dict()
            lines += [
                f"## {view.id} [{view.status.value}] score {view.score}, hits {view.hit_count}",
                f"- what: {data['signature']}",
                f"- why: {_group(view.event, 'why').get('root_cause')}",
                f"- not healed: {_group(view.event, 'unhealed').get('reason')}",
                f"- prevent ({data['prevention']}): {_group(view.event, 'prevention').get('suggestion')}",
                f"- projects: {', '.join(view.projects)}; severity {data['severity']}", "",
            ]
        handle, temp = tempfile.mkstemp(dir=target.parent, prefix=".improve-", suffix=".md")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write("\n".join(lines))
        os.replace(temp, target)
        return target

    def write_mirror(self) -> Path:
        with self._locked():
            self._refuse_foreign_mirror()
            return self._mirror(self.fold())


def _fold(events: Sequence[Mapping[str, object]]) -> list[IncidentView]:
    first: dict[str, Mapping[str, object]] = {}
    seen: dict[str, set[tuple[str, str, str]]] = {}
    projects: dict[str, list[str]] = {}
    last: dict[str, str] = {}
    status: dict[str, ImproveStatus] = {}
    receipts: dict[str, str] = {}
    rules: dict[str, str] = {}
    for event in events:
        kind = event.get("event")
        ref = str(event.get("id") if kind == "incident" else event.get("ref"))
        if kind == "incident":
            first[ref] = event
            status[ref] = ImproveStatus.OPEN
        if ref not in first:
            continue
        last[ref] = str(event.get("ts"))
        if kind == "status":
            status[ref] = parse_state(ImproveStatus, str(event.get("to")))
            receipts[ref] = str(_group(event, "receipt").get("sha256", "")) or receipts.get(ref, "")
            rules[ref] = str(event.get("rule_id", "")) or rules.get(ref, "")
            continue
        triple = (str(event.get("agent")), str(event.get("project")), str(event.get("task")))
        seen.setdefault(ref, set()).add(triple)
        if triple[1] not in projects.setdefault(ref, []):
            projects[ref].append(triple[1])
    return [
        IncidentView(
            ref, event, status[ref], len(seen[ref]), str(event.get("ts")), last[ref], tuple(projects[ref]),
            len(seen[ref]) * SEVERITY_WEIGHT.get(str(event.get("severity")), 1), receipts.get(ref, ""),
            int(str(event.get("seq", 0))), rules.get(ref, ""))
        for ref, event in first.items()
    ]


def rank(views: Sequence[IncidentView]) -> list[IncidentView]:
    """Highest score first; a tie goes to the older incident, then by id."""
    return sorted(views, key=lambda v: (-v.score, v.seq, v.id))


def cluster(views: Sequence[IncidentView]) -> dict[tuple[str, str], list[IncidentView]]:
    groups: dict[tuple[str, str], list[IncidentView]] = {}
    for view in views:
        key = (str(_group(view.event, "prevention").get("kind")), str(_group(view.event, "unhealed").get("missing")))
        groups.setdefault(key, []).append(view)
    return groups


def _lesson(view: IncidentView) -> FailureLesson:
    prevention = _group(view.event, "prevention")
    return FailureLesson(
        id=LessonId(f"improve-{view.id}"), signature=str(_group(view.event, "failed").get("signature")),
        file_globs=["**/*.py"], lesson=str(prevention.get("suggestion")),
        banned_pattern=str(prevention.get("pattern", "")))


def _rung(view: IncidentView) -> str:
    kind = str(_group(view.event, "prevention").get("kind"))
    if kind in ("branded_type", "test"):
        return kind
    return choose_rung(_lesson(view))


def _eligibility(view: IncidentView, rung: str) -> tuple[str, str]:
    """``eligible``, ``needs_human`` or ``not_yet``, and why."""
    kind = parse_state(FailureCategory, str(_group(view.event, "unhealed").get("classification")))
    if kind in NEVER_AUTO:
        return "needs_human", f"{kind.value} failures are never turned into a check automatically"
    if int(str(view.event.get("depth", 0))) > 0:
        return "needs_human", "this incident is about the improvement log itself"
    if rung not in GRADUATING_RUNGS:
        return "needs_human", f"the {rung} rung is a person's decision"
    if view.hit_count < MIN_HITS_TO_GRADUATE:
        return "not_yet", f"{view.hit_count} hit; {MIN_HITS_TO_GRADUATE} are needed"
    return "eligible", f"{view.hit_count} hits"


def _log_self_failure(store: ImproveStore, where: str, exc: BaseException) -> None:
    """Record this module's own failure once, one level deep."""
    if _env_depth() > 0:
        return
    summary = f"{type(exc).__name__}: {exc}"
    try:
        result = store.log({
            "agent": "factory", "model": "", "route": "sf improve", "project": "software-factory",
            "repo": "software-factory", "task": where, "work_order": "", "running": f"sf improve {where}",
            "failed": {"signature": f"sf improve {where} failed: {summary}"[:160], "detail": summary[:600]},
            "why": {"root_cause": "an unexpected exception inside the improvement log", "evidence": []},
            "unhealed": {"heal_attempted": False, "classification": "unknown", "missing": "test",
                         "reason": "the log cannot heal itself"},
            "prevention": {"kind": "test", "suggestion": "reproduce it in tests/test_improve.py"},
            "severity": "high", "depth": 1, "tags": ["self", where],
        })
    except Exception as failure:
        raise SelfLogError(f"{summary}; and recording it failed: {failure}") from exc
    if not result["ok"]:
        raise SelfLogError(f"{summary}; and recording it was refused: {result['reasons']}") from exc


def triage(store: ImproveStore, *, limit: int = 20, by: str = "factory") -> dict[str, object]:
    """Move the top open incidents to triaged, naming the rung each could climb."""
    try:
        open_views = [v for v in rank(store.fold()) if v.status is ImproveStatus.OPEN][:max(0, limit)]
        done: list[dict[str, object]] = []
        for view in open_views:
            rung = _rung(view)
            verdict, why = _eligibility(view, rung)
            store.transition(view.id, ImproveStatus.TRIAGED, by=by, note=f"rung: {rung}; {verdict}: {why}")
            done.append({"id": view.id, "rung": rung, "verdict": verdict, "reason": why, "score": view.score})
        groups = {f"{kind}/{missing}": [v.id for v in members]
                  for (kind, missing), members in cluster(store.fold()).items()}
        return {"ok": True, "triaged": done, "clusters": groups}
    except ImproveError:
        raise
    except Exception as exc:
        _log_self_failure(store, "triage", exc)
        raise


def apply(store: ImproveStore, ref: str, repo: Path, *, by: str) -> dict[str, object]:
    """Turn an eligible incident into a ban rule, or into a proposal for a person."""
    try:
        return _apply(store, ref, Path(repo).resolve(), by)
    except ImproveError:
        raise
    except Exception as exc:
        _log_self_failure(store, "apply", exc)
        raise


def _apply(store: ImproveStore, ref: str, repo: Path, by: str) -> dict[str, object]:
    view = next((v for v in store.fold() if v.id == ref), None)
    if view is None:
        raise ImproveError(f"no incident {ref!r}")
    rung = _rung(view)
    verdict, why = _eligibility(view, rung)
    if verdict != "eligible":
        raise NotEligible(f"{ref} is not eligible: {why}")
    if view.status is not ImproveStatus.TRIAGED:
        raise ImproveError(f"{ref} is {view.status.value}; only a triaged incident can be applied")
    prevention = _group(view.event, "prevention")
    pattern, bad, good = (str(prevention.get(k, "")) for k in ("pattern", "sample_bad", "sample_good"))
    if rung != "ban" or not (pattern and bad and good):
        return _propose(view, repo, rung, "no ban pattern with both samples: a person writes this check")

    ledger = FactoryLedger(repo / ".factory")
    lesson = ledger.record_lesson(
        str(_group(view.event, "failed").get("signature")), ["**/*.py"], str(prevention.get("suggestion")),
        sample_bad_snippet=bad, banned_pattern=pattern, fix_guidance=str(prevention.get("suggestion")))
    proposal = propose_check_for_lesson(repo, lesson)
    rule = proposal["rule"]
    if rule is None:
        return _propose(view, repo, rung, "the pattern does not compile into a rule")
    rule.test_negative = good
    errors = self_test_rules([rule])
    if errors:
        return _propose(view, repo, rung, f"the rule fails its own samples: {errors[0]}")
    existing = scan_repo_baseline(repo, rule)
    if existing:
        return _propose(view, repo, rung, f"{len(existing)} existing match(es) in the repo; fix those first")
    if not may_auto_promote_check(True, rule.scope == "diff_added", False, False):
        return _propose(view, repo, rung, "the promotion guard refused it")
    result = graduate_lesson(repo, lesson.id, mode="rule", pattern=pattern, sample_bad=bad, sample_good=good)
    store.transition(ref, ImproveStatus.APPLIED, by=by, note=f"ban rule {result['check_id']}",
                     rule_id=RuleId(str(result["check_id"])))
    return {"ok": True, "applied": True, "id": ref, "rule_id": result["check_id"],
            "rules_file": result["rules_file"]}


def _propose(view: IncidentView, repo: Path, rung: str, reason: str) -> dict[str, object]:
    folder = repo / ".factory" / "proposed-checks"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"improve_{view.id}.json"
    target.write_text(json.dumps({"incident": view.id, "rung": rung, "reason": reason,
                                  "event": dict(view.event)}, indent=2) + "\n", encoding="utf-8")
    add_steering_item(repo, {
        "order_id": f"improve-{view.id}", "category": str(_group(view.event, "unhealed").get("classification")),
        "lesson": str(_group(view.event, "prevention").get("suggestion")), "hit_count": view.hit_count,
        "decision_needed": f"write a {rung} check: {reason}"})
    return {"ok": True, "applied": False, "id": view.id, "rung": rung, "reason": reason, "proposal": str(target)}


def verify(store: ImproveStore, ref: str, receipt: Path, *, by: str,
           repo: Path | None = None) -> dict[str, object]:
    """``applied -> verified``, only on a winning check receipt that had the rule."""
    view = next((v for v in store.fold() if v.id == ref), None)
    if view is None:
        raise ImproveError(f"no incident {ref!r}")
    if view.status is not ImproveStatus.APPLIED:
        raise ImproveError(f"{ref} is {view.status.value}; only an applied incident can be verified")
    try:
        data = json.loads(Path(receipt).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImproveError(f"receipt cannot be read: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise ImproveError("receipt is not a JSON object")
    ok, errors = verify_check_receipt(data, HmacKey.from_env() or "")
    if not ok:
        raise ImproveError(f"receipt refused: {'; '.join(errors)}")
    if data.get("verdict") != Verdict.WIN.value or data.get("scope") not in ("fast", "full"):
        raise ImproveError(f"receipt must be a fast or full `win`, not {data.get('scope')} {data.get('verdict')}")
    if not view.rule_id:
        raise ImproveError(f"{ref} records no applied rule")
    _require_rule(Path(repo or ".").resolve(), data, RuleId(view.rule_id))
    return store.transition(ref, ImproveStatus.VERIFIED, by=by, note=f"rule {view.rule_id} in a winning check",
                            receipt=Path(receipt))


def _require_rule(repo: Path, data: Mapping[str, object], rule_id: RuleId) -> None:
    """The policy the receipt was judged under, matched by digest, must hold the rule."""
    wanted = str(_group(data, "policy").get("sha256", ""))
    base = str(_group(data, "repo").get("base", ""))
    snapshots = [snapshot_from_worktree(repo)]
    if re.fullmatch(r"[0-9a-f]{40}", base):
        snapshots.append(snapshot_from_base(repo, GitSha(base)))
    for snapshot in snapshots:
        if snapshot.sha256 == wanted:
            if any(rule.id == rule_id for rule in rules_from_text(snapshot.text(RULES_FILE) or "")):
                return
            raise ImproveError(f"the receipt's policy does not hold rule {rule_id}")
    raise ImproveError("the receipt's policy does not match this repository; pass the right --repo")
