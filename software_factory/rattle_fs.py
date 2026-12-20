"""Rattle-FS: one shared workspace for every agent, mounted everywhere.

Clean-room, independent implementation inspired by the *idea* of a cloud
filesystem for agents (one ``workspace/`` mounted on every machine, large
files streamed on demand, sub-second change propagation, a metadata store
tracking every version separate from the byte store, ephemeral workers
against persistent state). No public Compound repository or licence was
found during research (only explainer videos; adjacent prior art such as
Cloudflare ``artifact-fs`` Apache-2.0 and Turso ``agentfs`` MIT was noted
and not copied). This module is original, MIT, Python 3.11+ stdlib only,
zero network calls: the "Durable Object" role is played by the in-process
metadata ledger (optionally persisted as JSON) and the "R2" role by the
content-addressed chunk store (in memory or on disk).

Design split, mirroring the inspiration without its infrastructure:

- **Metadata ledger** (``RattleFS``): paths -> version chains, change-feed
  sequence, leases, snapshots. Small, authoritative, single-writer lock.
- **Byte store** (``ChunkStore``): SHA-256 content-addressed fixed-size
  chunks, deduplicated across files and versions. A version is just an
  ordered list of chunk hashes, so rollback, snapshots and delta sync
  move metadata, not bytes, whenever chunks already exist at the target.
- **Mounts** (``Mount``): a local directory kept in sync with the shared
  workspace. Sync transfers only chunks the mount has never seen.
- **Ephemeral workers**: checkout a subtree under leases into a scratch
  directory, work, commit back (with 3-way merge on divergence), discard.

Every report can carry a canonical offline-verifiable SHA-256 receipt
(optional HMAC-SHA256 via ``SF_RECEIPT_KEY``), matching the other lanes.
"""

from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator

FS_RECEIPT_SCHEMA = "rattle-fs-receipt/1.0"
DEFAULT_CHUNK_SIZE = 64 * 1024
PROPAGATION_BUDGET_MS = 500.0


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class RattleFSError(Exception):
    """Base error for the lane."""


class ConflictError(RattleFSError):
    """A write was based on a stale version (optimistic concurrency)."""

    def __init__(self, path: str, base_version: int | None, current_version: int) -> None:
        super().__init__(
            f"conflict on {path!r}: write based on version {base_version}, "
            f"current version is {current_version}"
        )
        self.path = path
        self.base_version = base_version
        self.current_version = current_version


class LeaseError(RattleFSError):
    """A lease blocks the requested operation."""


class MergeConflictError(RattleFSError):
    """3-way merge produced overlapping edits."""

    def __init__(self, path: str, merged: str, conflicts: int) -> None:
        super().__init__(f"merge conflict on {path!r}: {conflicts} overlapping region(s)")
        self.path = path
        self.merged = merged
        self.conflicts = conflicts


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def normalize_path(path: str) -> str:
    """Validate and normalize a workspace path under default deny."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    if "\\" in path or "\x00" in path:
        raise ValueError(f"illegal character in path {path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute():
        raise ValueError(f"path must be relative to the workspace: {path!r}")
    parts = [p for p in pure.parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"path escapes the workspace: {path!r}")
    return "/".join(parts)


def tree_hash(entries: dict[str, str]) -> str:
    """Hash a {path: content_sha256} map into one tree digest."""
    lines = "".join(f"{path}\x00{entries[path]}\n" for path in sorted(entries))
    return _sha256_hex(lines.encode("utf-8"))


# --------------------------------------------------------------------------
# Chunk store (the byte-store role)
# --------------------------------------------------------------------------


class ChunkStore:
    """SHA-256 content-addressed chunk store with dedupe accounting.

    Optionally disk-backed: each chunk is one file named by its hash under
    ``root`` (the object-storage role), so a workspace survives restarts
    and chunks can be shared/inspected independently of metadata.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else None
        self._mem: dict[str, bytes] = {}
        self._lock = threading.RLock()
        self.put_calls = 0
        self.bytes_offered = 0
        self.bytes_stored_new = 0
        self.dedupe_hits = 0
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            for entry in self.root.iterdir():
                if entry.is_file() and len(entry.name) == 64:
                    self._mem.setdefault(entry.name, b"")  # index only; lazy load

    def _chunk_path(self, digest: str) -> Path:
        assert self.root is not None
        return self.root / digest

    def has(self, digest: str) -> bool:
        with self._lock:
            if digest in self._mem:
                return True
            return self.root is not None and self._chunk_path(digest).is_file()

    def put(self, data: bytes) -> tuple[str, bool]:
        """Store ``data``; return (digest, is_new). Dedupe is the point."""
        digest = _sha256_hex(data)
        with self._lock:
            self.put_calls += 1
            self.bytes_offered += len(data)
            if self.has(digest):
                self.dedupe_hits += 1
                if digest not in self._mem or not self._mem[digest]:
                    self._mem[digest] = data
                return digest, False
            self._mem[digest] = data
            self.bytes_stored_new += len(data)
            if self.root is not None:
                tmp = self._chunk_path(digest).with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(self._chunk_path(digest))
            return digest, True

    def get(self, digest: str) -> bytes:
        with self._lock:
            data = self._mem.get(digest)
            if data:
                return data
            if self.root is not None and self._chunk_path(digest).is_file():
                data = self._chunk_path(digest).read_bytes()
                if _sha256_hex(data) != digest:
                    raise RattleFSError(f"chunk {digest} failed integrity check")
                self._mem[digest] = data
                return data
            if digest in self._mem:  # legitimately stored empty chunk
                return b""
            raise KeyError(f"unknown chunk {digest}")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            stored = sum(len(v) for v in self._mem.values())
            return {
                "chunks": len(self._mem),
                "bytes_stored": stored,
                "bytes_offered": self.bytes_offered,
                "bytes_stored_new": self.bytes_stored_new,
                "put_calls": self.put_calls,
                "dedupe_hits": self.dedupe_hits,
                "dedupe_ratio": (
                    round(1.0 - self.bytes_stored_new / self.bytes_offered, 4)
                    if self.bytes_offered
                    else 0.0
                ),
            }

    def gc(self, live: set[str]) -> dict[str, int]:
        """Drop chunks not referenced by any live version/snapshot."""
        removed = 0
        freed = 0
        with self._lock:
            for digest in list(self._mem):
                if digest not in live:
                    freed += len(self._mem.pop(digest))
                    removed += 1
                    if self.root is not None:
                        self._chunk_path(digest).unlink(missing_ok=True)
        return {"chunks_removed": removed, "bytes_freed": freed}


# --------------------------------------------------------------------------
# Versions, events, leases
# --------------------------------------------------------------------------


@dataclass
class FileVersion:
    path: str
    version: int
    chunks: list[str]
    chunk_sizes: list[int]
    size: int
    content_sha256: str
    author: str
    message: str
    created_at: float
    parent_version: int | None = None
    deleted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version": self.version,
            "chunks": list(self.chunks),
            "chunk_sizes": list(self.chunk_sizes),
            "size": self.size,
            "content_sha256": self.content_sha256,
            "author": self.author,
            "message": self.message,
            "created_at": self.created_at,
            "parent_version": self.parent_version,
            "deleted": self.deleted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FileVersion":
        return cls(**data)


@dataclass
class ChangeEvent:
    seq: int
    kind: str  # write | delete | rollback | restore | merge
    path: str
    version: int
    author: str
    content_sha256: str
    size: int
    at: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Lease:
    lease_id: str
    path: str
    agent: str
    mode: str  # exclusive | shared
    acquired_at: float
    expires_at: float

    def is_live(self, now: float) -> bool:
        return now < self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------
# 3-way text merge
# --------------------------------------------------------------------------


def merge_text(base: str, ours: str, theirs: str) -> tuple[str, int]:
    """Line-based 3-way merge. Returns (merged_text, conflict_regions).

    Non-overlapping edits from both sides are combined; overlapping edits
    to the same base region produce conflict markers and count once per
    region. Identical edits on both sides merge cleanly.
    """
    if ours == theirs:
        return ours, 0
    if ours == base:
        return theirs, 0
    if theirs == base:
        return ours, 0
    base_lines = base.splitlines(keepends=True)
    ours_lines = ours.splitlines(keepends=True)
    theirs_lines = theirs.splitlines(keepends=True)

    def edits(other: list[str]) -> list[tuple[int, int, list[str]]]:
        matcher = difflib.SequenceMatcher(a=base_lines, b=other, autojunk=False)
        return [
            (i1, i2, other[j1:j2])
            for tag, i1, i2, j1, j2 in matcher.get_opcodes()
            if tag != "equal"
        ]

    ours_edits = edits(ours_lines)
    theirs_edits = edits(theirs_lines)
    out: list[str] = []
    conflicts = 0
    pos = 0
    oi = ti = 0
    while oi < len(ours_edits) or ti < len(theirs_edits):
        next_ours = ours_edits[oi] if oi < len(ours_edits) else None
        next_theirs = theirs_edits[ti] if ti < len(theirs_edits) else None
        start = min(
            e[0] for e in (next_ours, next_theirs) if e is not None
        )
        out.extend(base_lines[pos:start])
        # Gather the overlapping cluster starting at `start`.
        cluster_end = start
        ours_cluster: list[tuple[int, int, list[str]]] = []
        theirs_cluster: list[tuple[int, int, list[str]]] = []
        grew = True
        while grew:
            grew = False
            while oi < len(ours_edits) and (
                ours_edits[oi][0] < cluster_end
                or (ours_edits[oi][0] == start and not ours_cluster and not theirs_cluster)
                or (ours_edits[oi][0] == cluster_end == start)
            ):
                cluster_end = max(cluster_end, ours_edits[oi][1])
                ours_cluster.append(ours_edits[oi])
                oi += 1
                grew = True
            while ti < len(theirs_edits) and (
                theirs_edits[ti][0] < cluster_end
                or (theirs_edits[ti][0] == start and not theirs_cluster and not ours_cluster)
                or (theirs_edits[ti][0] == cluster_end == start)
            ):
                cluster_end = max(cluster_end, theirs_edits[ti][1])
                theirs_cluster.append(theirs_edits[ti])
                ti += 1
                grew = True
            # Insertions (zero-width) exactly at cluster end from the other
            # side belong to the same region only if both insert there.
            if (
                ours_cluster
                and not theirs_cluster
                and ti < len(theirs_edits)
                and theirs_edits[ti][0] == start
            ):
                theirs_cluster.append(theirs_edits[ti])
                cluster_end = max(cluster_end, theirs_edits[ti][1])
                ti += 1
                grew = True
            if (
                theirs_cluster
                and not ours_cluster
                and oi < len(ours_edits)
                and ours_edits[oi][0] == start
            ):
                ours_cluster.append(ours_edits[oi])
                cluster_end = max(cluster_end, ours_edits[oi][1])
                oi += 1
                grew = True

        def render(cluster: list[tuple[int, int, list[str]]]) -> list[str]:
            rendered: list[str] = []
            cursor = start
            for e_start, e_end, replacement in cluster:
                rendered.extend(base_lines[cursor:e_start])
                rendered.extend(replacement)
                cursor = e_end
            rendered.extend(base_lines[cursor:cluster_end])
            return rendered

        if ours_cluster and theirs_cluster:
            ours_render = render(ours_cluster)
            theirs_render = render(theirs_cluster)
            if ours_render == theirs_render:
                out.extend(ours_render)
            else:
                conflicts += 1
                out.append("<<<<<<< ours\n")
                out.extend(ours_render)
                out.append("=======\n")
                out.extend(theirs_render)
                out.append(">>>>>>> theirs\n")
        elif ours_cluster:
            out.extend(render(ours_cluster))
        else:
            out.extend(render(theirs_cluster))
        pos = cluster_end
    out.extend(base_lines[pos:])
    return "".join(out), conflicts


# --------------------------------------------------------------------------
# The shared workspace (metadata ledger role)
# --------------------------------------------------------------------------


class RattleFS:
    """One cloud workspace, in-process: metadata ledger + chunk store.

    ``clock`` is injectable so lease expiry and propagation are testable
    deterministically. All public methods are thread-safe; subscribers
    are notified synchronously inside the write, which is what makes
    propagation effectively instant for in-process agents (measured, and
    reported honestly, in :func:`bench_sync`).
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_store: ChunkStore | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        self.chunk_size = chunk_size
        self.chunks = chunk_store or ChunkStore()
        self._clock = clock
        self._lock = threading.RLock()
        self._files: dict[str, list[FileVersion]] = {}
        self._events: list[ChangeEvent] = []
        self._seq = 0
        self._subscribers: dict[int, tuple[str, Callable[[ChangeEvent], None]]] = {}
        self._next_sub = 1
        self._leases: dict[str, Lease] = {}
        self._next_lease = 1
        self._snapshots: dict[str, dict[str, Any]] = {}
        self.bytes_read = 0
        self.chunks_read = 0

    # -- internal ---------------------------------------------------------

    def _now(self) -> float:
        return self._clock()

    def _head(self, path: str) -> FileVersion | None:
        versions = self._files.get(path)
        return versions[-1] if versions else None

    def _emit(self, kind: str, version: FileVersion) -> ChangeEvent:
        self._seq += 1
        event = ChangeEvent(
            seq=self._seq,
            kind=kind,
            path=version.path,
            version=version.version,
            author=version.author,
            content_sha256=version.content_sha256,
            size=version.size,
            at=self._now(),
        )
        self._events.append(event)
        for prefix, callback in list(self._subscribers.values()):
            if not prefix or version.path.startswith(prefix):
                callback(event)
        return event

    def _check_lease(self, path: str, author: str) -> None:
        now = self._now()
        for lease in list(self._leases.values()):
            if not lease.is_live(now):
                continue
            if lease.agent == author:
                continue
            if lease.mode == "exclusive" and (
                path == lease.path or path.startswith(lease.path.rstrip("/") + "/")
            ):
                raise LeaseError(
                    f"{path!r} is under exclusive lease {lease.lease_id} "
                    f"held by {lease.agent!r} until {lease.expires_at}"
                )

    def _append_version(
        self,
        path: str,
        data: bytes,
        author: str,
        message: str,
        kind: str,
        deleted: bool = False,
    ) -> FileVersion:
        head = self._head(path)
        chunk_hashes: list[str] = []
        chunk_sizes: list[int] = []
        if not deleted:
            for offset in range(0, len(data), self.chunk_size):
                piece = data[offset : offset + self.chunk_size]
                digest, _ = self.chunks.put(piece)
                chunk_hashes.append(digest)
                chunk_sizes.append(len(piece))
            if not data:
                digest, _ = self.chunks.put(b"")
                chunk_hashes.append(digest)
                chunk_sizes.append(0)
        version = FileVersion(
            path=path,
            version=(head.version + 1) if head else 1,
            chunks=chunk_hashes,
            chunk_sizes=chunk_sizes,
            size=0 if deleted else len(data),
            content_sha256=_sha256_hex(b"" if deleted else data),
            author=author,
            message=message,
            created_at=self._now(),
            parent_version=head.version if head else None,
            deleted=deleted,
        )
        self._files.setdefault(path, []).append(version)
        self._emit(kind, version)
        return version

    # -- writes -----------------------------------------------------------

    def write(
        self,
        path: str,
        data: bytes | str,
        author: str = "agent",
        message: str = "",
        base_version: int | None = None,
        force: bool = False,
    ) -> FileVersion:
        """Write a new version. ``base_version`` gives optimistic
        concurrency: a stale base raises :class:`ConflictError` instead of
        silently clobbering another agent's work."""
        path = normalize_path(path)
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not author:
            raise ValueError("author must be non-empty")
        with self._lock:
            self._check_lease(path, author)
            head = self._head(path)
            current = head.version if head else 0
            if base_version is not None and base_version != current and not force:
                raise ConflictError(path, base_version, current)
            if head and not head.deleted and head.content_sha256 == _sha256_hex(data):
                return head  # no-op write: no version churn, no event
            return self._append_version(path, data, author, message, "write")

    def delete(self, path: str, author: str = "agent", message: str = "") -> FileVersion:
        path = normalize_path(path)
        with self._lock:
            self._check_lease(path, author)
            head = self._head(path)
            if head is None or head.deleted:
                raise FileNotFoundError(path)
            return self._append_version(path, b"", author, message, "delete", deleted=True)

    def merge_write(
        self,
        path: str,
        base_version: int,
        data: bytes | str,
        author: str = "agent",
        message: str = "",
    ) -> FileVersion:
        """Write based on ``base_version``; if the head moved meanwhile,
        3-way merge text (base / ours / theirs). Overlapping edits raise
        :class:`MergeConflictError` with the marked-up text attached."""
        path = normalize_path(path)
        if isinstance(data, str):
            data = data.encode("utf-8")
        with self._lock:
            head = self._head(path)
            current = head.version if head else 0
            if current == base_version:
                return self.write(path, data, author=author, message=message)
            base_text = self.read(path, version=base_version).decode("utf-8")
            theirs_text = self.read(path).decode("utf-8")
            merged, conflicts = merge_text(base_text, data.decode("utf-8"), theirs_text)
            if conflicts:
                raise MergeConflictError(path, merged, conflicts)
            self._check_lease(path, author)
            return self._append_version(
                path, merged.encode("utf-8"), author, message or "3-way merge", "merge"
            )

    def rollback(
        self, path: str, version: int, author: str = "agent", message: str = ""
    ) -> FileVersion:
        """Roll back by appending a new version with the old content.
        History is never rewritten; the rollback itself is a version."""
        path = normalize_path(path)
        with self._lock:
            self._check_lease(path, author)
            data = self.read(path, version=version)
            return self._append_version(
                path, data, author, message or f"rollback to v{version}", "rollback"
            )

    # -- reads ------------------------------------------------------------

    def _resolve(self, path: str, version: int | None) -> FileVersion:
        path = normalize_path(path)
        versions = self._files.get(path)
        if not versions:
            raise FileNotFoundError(path)
        if version is None:
            head = versions[-1]
            if head.deleted:
                raise FileNotFoundError(path)
            return head
        for candidate in versions:
            if candidate.version == version:
                if candidate.deleted:
                    raise FileNotFoundError(f"{path}@v{version} is a tombstone")
                return candidate
        raise FileNotFoundError(f"{path}@v{version}")

    def exists(self, path: str) -> bool:
        with self._lock:
            head = self._head(normalize_path(path))
            return bool(head and not head.deleted)

    def read(self, path: str, version: int | None = None) -> bytes:
        with self._lock:
            resolved = self._resolve(path, version)
            parts = []
            for digest in resolved.chunks:
                piece = self.chunks.get(digest)
                self.chunks_read += 1
                self.bytes_read += len(piece)
                parts.append(piece)
            return b"".join(parts)

    def read_text(self, path: str, version: int | None = None, encoding: str = "utf-8") -> str:
        return self.read(path, version=version).decode(encoding)

    def stream(
        self, path: str, version: int | None = None
    ) -> Iterator[bytes]:
        """Yield chunk by chunk; a 120 GB file never lands in memory."""
        with self._lock:
            resolved = self._resolve(path, version)
            digests = list(resolved.chunks)
        for digest in digests:
            piece = self.chunks.get(digest)
            with self._lock:
                self.chunks_read += 1
                self.bytes_read += len(piece)
            yield piece

    def read_range(
        self, path: str, offset: int, length: int, version: int | None = None
    ) -> dict[str, Any]:
        """Range read touching only the chunks that overlap the range —
        the 'watch part of a huge video' primitive. Returns the bytes
        plus honest accounting of chunks/bytes actually fetched."""
        if offset < 0 or length < 0:
            raise ValueError("offset and length must be >= 0")
        with self._lock:
            resolved = self._resolve(path, version)
            if offset > resolved.size:
                raise ValueError(f"offset {offset} beyond size {resolved.size}")
            end = min(resolved.size, offset + length)
            parts: list[bytes] = []
            touched = 0
            fetched = 0
            cursor = 0
            for digest, size in zip(resolved.chunks, resolved.chunk_sizes):
                chunk_start, chunk_end = cursor, cursor + size
                cursor = chunk_end
                if chunk_end <= offset or chunk_start >= end or size == 0:
                    continue
                piece = self.chunks.get(digest)
                touched += 1
                fetched += len(piece)
                self.chunks_read += 1
                self.bytes_read += len(piece)
                lo = max(0, offset - chunk_start)
                hi = min(size, end - chunk_start)
                parts.append(piece[lo:hi])
            return {
                "data": b"".join(parts),
                "offset": offset,
                "length": end - offset,
                "file_size": resolved.size,
                "chunks_touched": touched,
                "chunks_total": len(resolved.chunks),
                "bytes_fetched": fetched,
            }

    def stat(self, path: str) -> dict[str, Any]:
        with self._lock:
            head = self._resolve(path, None)
            return {**head.to_dict(), "versions": len(self._files[head.path])}

    def list_files(self, prefix: str = "") -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for path in sorted(self._files):
                head = self._files[path][-1]
                if head.deleted or (prefix and not path.startswith(prefix)):
                    continue
                out.append(
                    {
                        "path": path,
                        "version": head.version,
                        "size": head.size,
                        "content_sha256": head.content_sha256,
                        "author": head.author,
                    }
                )
            return out

    def history(self, path: str) -> list[dict[str, Any]]:
        path = normalize_path(path)
        with self._lock:
            if path not in self._files:
                raise FileNotFoundError(path)
            return [v.to_dict() for v in self._files[path]]

    def tree_entries(self) -> dict[str, str]:
        return {f["path"]: f["content_sha256"] for f in self.list_files()}

    def tree_digest(self) -> str:
        return tree_hash(self.tree_entries())

    # -- change feed ------------------------------------------------------

    def subscribe(
        self, callback: Callable[[ChangeEvent], None], prefix: str = ""
    ) -> int:
        """Live change feed. Callbacks fire synchronously inside the
        writer's call, so propagation latency is the callback's own cost."""
        with self._lock:
            sub_id = self._next_sub
            self._next_sub += 1
            self._subscribers[sub_id] = (prefix, callback)
            return sub_id

    def unsubscribe(self, sub_id: int) -> bool:
        with self._lock:
            return self._subscribers.pop(sub_id, None) is not None

    def poll(self, since_seq: int = 0, prefix: str = "") -> list[dict[str, Any]]:
        """Catch-up feed for agents that were offline/ephemeral."""
        with self._lock:
            return [
                e.to_dict()
                for e in self._events
                if e.seq > since_seq and (not prefix or e.path.startswith(prefix))
            ]

    @property
    def current_seq(self) -> int:
        return self._seq

    # -- leases -----------------------------------------------------------

    def acquire_lease(
        self, path: str, agent: str, ttl_seconds: float = 60.0, mode: str = "exclusive"
    ) -> Lease:
        path = normalize_path(path)
        if mode not in ("exclusive", "shared"):
            raise ValueError("mode must be 'exclusive' or 'shared'")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if not agent:
            raise ValueError("agent must be non-empty")
        with self._lock:
            now = self._now()
            for lease in self._leases.values():
                if not lease.is_live(now) or lease.agent == agent:
                    continue
                overlap = (
                    path == lease.path
                    or path.startswith(lease.path.rstrip("/") + "/")
                    or lease.path.startswith(path.rstrip("/") + "/")
                )
                if overlap and (mode == "exclusive" or lease.mode == "exclusive"):
                    raise LeaseError(
                        f"{path!r} conflicts with lease {lease.lease_id} "
                        f"({lease.mode}) held by {lease.agent!r}"
                    )
            lease = Lease(
                lease_id=f"lease-{self._next_lease}",
                path=path,
                agent=agent,
                mode=mode,
                acquired_at=now,
                expires_at=now + ttl_seconds,
            )
            self._next_lease += 1
            self._leases[lease.lease_id] = lease
            return lease

    def renew_lease(self, lease_id: str, ttl_seconds: float = 60.0) -> Lease:
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                raise LeaseError(f"unknown lease {lease_id}")
            if not lease.is_live(self._now()):
                raise LeaseError(f"lease {lease_id} already expired; re-acquire")
            lease.expires_at = self._now() + ttl_seconds
            return lease

    def release_lease(self, lease_id: str) -> bool:
        with self._lock:
            return self._leases.pop(lease_id, None) is not None

    def active_leases(self) -> list[dict[str, Any]]:
        now = self._now()
        with self._lock:
            return [l.to_dict() for l in self._leases.values() if l.is_live(now)]

    def reap_expired_leases(self) -> int:
        now = self._now()
        with self._lock:
            expired = [k for k, l in self._leases.items() if not l.is_live(now)]
            for key in expired:
                del self._leases[key]
            return len(expired)

    # -- snapshots --------------------------------------------------------

    def snapshot(self, name: str) -> dict[str, Any]:
        if not name:
            raise ValueError("snapshot name must be non-empty")
        with self._lock:
            entries = {
                path: versions[-1].version
                for path, versions in self._files.items()
                if not versions[-1].deleted
            }
            manifest = {
                "name": name,
                "at_seq": self._seq,
                "created_at": self._now(),
                "entries": entries,
                "tree_sha256": self.tree_digest(),
            }
            self._snapshots[name] = manifest
            return json.loads(json.dumps(manifest))

    def restore(self, name: str, author: str = "agent") -> dict[str, Any]:
        """Restore a snapshot by appending versions (history preserved);
        files absent from the snapshot are tombstoned."""
        with self._lock:
            manifest = self._snapshots.get(name)
            if manifest is None:
                raise KeyError(f"unknown snapshot {name!r}")
            restored = 0
            for path, version in sorted(manifest["entries"].items()):
                data = self.read(path, version=version)
                head = self._head(path)
                if head and not head.deleted and head.content_sha256 == _sha256_hex(data):
                    continue
                self._check_lease(path, author)
                self._append_version(path, data, author, f"restore {name}", "restore")
                restored += 1
            tombstoned = 0
            for path in sorted(self._files):
                head = self._files[path][-1]
                if not head.deleted and path not in manifest["entries"]:
                    self._check_lease(path, author)
                    self._append_version(path, b"", author, f"restore {name}", "restore", deleted=True)
                    tombstoned += 1
            return {
                "snapshot": name,
                "files_restored": restored,
                "files_tombstoned": tombstoned,
                "tree_sha256": self.tree_digest(),
                "matches_snapshot": self.tree_digest() == manifest["tree_sha256"],
            }

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(m)) for m in self._snapshots.values()]

    # -- persistence (metadata JSON + chunk dir) ---------------------------

    def save(self, root: str | Path) -> dict[str, Any]:
        root = Path(root)
        (root / "chunks").mkdir(parents=True, exist_ok=True)
        with self._lock:
            for digest in list(self.chunks._mem):
                target = root / "chunks" / digest
                if not target.exists():
                    target.write_bytes(self.chunks.get(digest))
            manifest = {
                "schema": "rattle-fs/1.0",
                "chunk_size": self.chunk_size,
                "seq": self._seq,
                "files": {
                    path: [v.to_dict() for v in versions]
                    for path, versions in self._files.items()
                },
                "events": [e.to_dict() for e in self._events],
                "snapshots": self._snapshots,
                "tree_sha256": self.tree_digest(),
            }
            (root / "metadata.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            return {"root": str(root), "tree_sha256": manifest["tree_sha256"],
                    "files": len(self.list_files()), "seq": self._seq}

    @classmethod
    def load(cls, root: str | Path, clock: Callable[[], float] = time.time) -> "RattleFS":
        root = Path(root)
        manifest = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != "rattle-fs/1.0":
            raise ValueError("unsupported rattle-fs metadata schema")
        fs = cls(
            chunk_size=manifest["chunk_size"],
            chunk_store=ChunkStore(root / "chunks"),
            clock=clock,
        )
        fs._files = {
            path: [FileVersion.from_dict(v) for v in versions]
            for path, versions in manifest["files"].items()
        }
        fs._events = [ChangeEvent(**e) for e in manifest["events"]]
        fs._seq = manifest["seq"]
        fs._snapshots = manifest["snapshots"]
        if fs.tree_digest() != manifest["tree_sha256"]:
            raise RattleFSError("loaded workspace tree digest mismatch")
        return fs

    # -- stats / inventory / receipt ---------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            files = self.list_files()
            return {
                "files": len(files),
                "logical_bytes": sum(f["size"] for f in files),
                "total_versions": sum(len(v) for v in self._files.values()),
                "events": self._seq,
                "subscribers": len(self._subscribers),
                "active_leases": len(self.active_leases()),
                "snapshots": len(self._snapshots),
                "chunk_size": self.chunk_size,
                "bytes_read": self.bytes_read,
                "chunks_read": self.chunks_read,
                "chunk_store": self.chunks.stats(),
                "tree_sha256": self.tree_digest(),
            }

    def gc(self) -> dict[str, int]:
        with self._lock:
            live: set[str] = set()
            for versions in self._files.values():
                for version in versions:
                    live.update(version.chunks)
            return self.chunks.gc(live)

    def completeness_inventory(self) -> dict[str, Any]:
        return {
            "content_addressed_chunk_store_sha256_dedupe": True,
            "versioned_files_history_rollback": True,
            "live_change_feed_subscriptions_poll": True,
            "range_streaming_reads_needed_chunks_only": True,
            "agent_leases_locks_with_expiry": True,
            "conflict_detection_optimistic_concurrency": True,
            "three_way_merge_text": True,
            "snapshot_restore": True,
            "mount_like_local_sync_dir_delta_chunks": True,
            "ephemeral_worker_checkout_commit": True,
            "receipts_sha256_optional_hmac": True,
            "persistence_metadata_json_plus_chunk_dir": True,
            "garbage_collection_unreferenced_chunks": True,
            "not_claimed": [
                "no FUSE/POSIX mount (mount-like sync dir only)",
                "no network transport (in-process ledger; save/load is the wire seam)",
                "fixed-size chunking (insertions shift later chunks; no CDC yet)",
                "no authN/authZ beyond author labels and leases",
            ],
        }

    def receipt(self, payload: dict[str, Any] | None = None, key: str | None = None) -> dict[str, Any]:
        body_payload = payload if payload is not None else {"stats": self.stats(),
                                                              "inventory": self.completeness_inventory()}
        return build_fs_receipt(body_payload, key=key)


# --------------------------------------------------------------------------
# Receipts
# --------------------------------------------------------------------------


def build_fs_receipt(payload: dict[str, Any], key: str | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Receipt payload must be a dict")
    signing_key = os.environ.get("SF_RECEIPT_KEY", "") if key is None else key
    body = {"schema_version": FS_RECEIPT_SCHEMA, "lane": "rattle-fs",
            "payload": json.loads(json.dumps(payload, default=str))}
    canonical = _canonical_json_bytes(body)
    signature = ""
    if signing_key:
        signature = hmac.new(signing_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return {**body, "payload_sha256": _sha256_hex(canonical),
            "signature_hmac_sha256": signature}


def verify_fs_receipt(receipt: Any, key: str | None = None) -> tuple[bool, list[str]]:
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]
    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        return False, ["missing payload_sha256 field"]
    errors: list[str] = []
    body = {k: v for k, v in receipt.items()
            if k not in {"payload_sha256", "signature_hmac_sha256"}}
    canonical = _canonical_json_bytes(body)
    if not hmac.compare_digest(_sha256_hex(canonical), expected_sha):
        errors.append("payload_sha256 mismatch")
    signing_key = os.environ.get("SF_RECEIPT_KEY", "") if key is None else key
    if signing_key:
        present = receipt.get("signature_hmac_sha256", "")
        expected_sig = hmac.new(
            signing_key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
        if not isinstance(present, str) or not hmac.compare_digest(present, expected_sig):
            errors.append("signature_hmac_sha256 mismatch")
    return not errors, errors


def fs_is_win(
    naive_bytes: int,
    delta_bytes: int,
    hashes_equal: bool,
    propagation_ms: float,
    receipt_verified: bool,
    tamper_detected: bool,
) -> bool:
    """Verdict core, mirrored in ``rattle-fs/src/lib.rt``."""
    return bool(
        delta_bytes < naive_bytes
        and hashes_equal
        and propagation_ms < PROPAGATION_BUDGET_MS
        and receipt_verified
        and tamper_detected
    )


# --------------------------------------------------------------------------
# Mount: local directory kept in sync, delta chunks only
# --------------------------------------------------------------------------


class Mount:
    """Mount-like local sync directory.

    The mount remembers every chunk hash it has ever materialized (its
    local cache). ``pull`` therefore transfers only unseen chunks — the
    bytes-on-the-wire number the bench compares against naive full copy.
    ``push`` ingests local edits as new versions with optimistic
    concurrency against the version last synced.
    """

    STATE_NAME = ".rattle-fs-state.json"

    def __init__(self, fs: RattleFS, directory: str | Path, agent: str = "mount") -> None:
        self.fs = fs
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.agent = agent
        self._known_chunks: set[str] = set()
        self._synced: dict[str, dict[str, Any]] = {}
        state_path = self.dir / self.STATE_NAME
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self._known_chunks = set(state.get("known_chunks", []))
            self._synced = state.get("synced", {})

    def _save_state(self) -> None:
        (self.dir / self.STATE_NAME).write_text(
            json.dumps({"known_chunks": sorted(self._known_chunks),
                        "synced": self._synced}, sort_keys=True),
            encoding="utf-8",
        )

    def _local_path(self, path: str) -> Path:
        return self.dir.joinpath(*PurePosixPath(path).parts)

    def pull(self, prefix: str = "") -> dict[str, Any]:
        """Materialize the shared workspace locally, delta chunks only."""
        started = time.perf_counter()
        bytes_transferred = 0
        chunks_transferred = 0
        files_written = 0
        remote = {f["path"]: f for f in self.fs.list_files(prefix)}
        for path, info in sorted(remote.items()):
            synced = self._synced.get(path)
            local = self._local_path(path)
            if (
                synced
                and synced["version"] == info["version"]
                and local.is_file()
                and _sha256_hex(local.read_bytes()) == info["content_sha256"]
            ):
                continue
            head = self.fs._resolve(path, None)
            parts: list[bytes] = []
            for digest in head.chunks:
                piece = self.fs.chunks.get(digest)
                if digest not in self._known_chunks:
                    bytes_transferred += len(piece)
                    chunks_transferred += 1
                    self._known_chunks.add(digest)
                parts.append(piece)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(b"".join(parts))
            self._synced[path] = {"version": info["version"],
                                  "content_sha256": info["content_sha256"]}
            files_written += 1
        removed = 0
        for path in list(self._synced):
            if prefix and not path.startswith(prefix):
                continue
            if path not in remote:
                self._local_path(path).unlink(missing_ok=True)
                del self._synced[path]
                removed += 1
        self._save_state()
        return {
            "files_written": files_written,
            "files_removed": removed,
            "chunks_transferred": chunks_transferred,
            "bytes_transferred": bytes_transferred,
            "seconds": round(time.perf_counter() - started, 6),
            "tree_sha256": self.local_tree_digest(prefix),
        }

    def local_entries(self, prefix: str = "") -> dict[str, str]:
        entries: dict[str, str] = {}
        for local in sorted(self.dir.rglob("*")):
            if not local.is_file() or local.name == self.STATE_NAME:
                continue
            rel = local.relative_to(self.dir).as_posix()
            if prefix and not rel.startswith(prefix):
                continue
            entries[rel] = _sha256_hex(local.read_bytes())
        return entries

    def local_tree_digest(self, prefix: str = "") -> str:
        return tree_hash(self.local_entries(prefix))

    def push(self, prefix: str = "") -> dict[str, Any]:
        """Ingest local edits. A file edited locally while the shared
        head also moved raises ConflictError (use merge_write to heal)."""
        started = time.perf_counter()
        pushed: list[str] = []
        bytes_transferred = 0
        for path, digest in sorted(self.local_entries(prefix).items()):
            synced = self._synced.get(path)
            if synced and synced["content_sha256"] == digest:
                continue
            data = self._local_path(path).read_bytes()
            base_version = synced["version"] if synced else None
            if base_version is not None and self.fs.exists(path):
                head = self.fs.stat(path)
                if head["version"] != base_version and head["content_sha256"] != digest:
                    # Try a clean text merge before declaring conflict.
                    try:
                        version = self.fs.merge_write(
                            path, base_version, data, author=self.agent,
                            message="mount push (merged)",
                        )
                    except (MergeConflictError, UnicodeDecodeError) as exc:
                        raise ConflictError(path, base_version, head["version"]) from exc
                else:
                    version = self.fs.write(path, data, author=self.agent,
                                            message="mount push")
            else:
                version = self.fs.write(path, data, author=self.agent,
                                        message="mount push")
            for offset in range(0, len(data), self.fs.chunk_size):
                piece = data[offset : offset + self.fs.chunk_size]
                chunk_digest = _sha256_hex(piece)
                if chunk_digest not in self._known_chunks:
                    bytes_transferred += len(piece)
                    self._known_chunks.add(chunk_digest)
            self._synced[path] = {"version": version.version,
                                  "content_sha256": version.content_sha256}
            pushed.append(path)
        self._save_state()
        return {
            "files_pushed": pushed,
            "bytes_transferred": bytes_transferred,
            "seconds": round(time.perf_counter() - started, 6),
            "tree_sha256": self.fs.tree_digest(),
        }

    def sync(self, prefix: str = "") -> dict[str, Any]:
        pulled = self.pull(prefix)
        pushed = self.push(prefix)
        return {"pull": pulled, "push": pushed,
                "converged": self.local_tree_digest(prefix) == tree_hash(
                    {p: h for p, h in self.fs.tree_entries().items()
                     if not prefix or p.startswith(prefix)})}


# --------------------------------------------------------------------------
# Ephemeral worker checkout
# --------------------------------------------------------------------------


@dataclass
class WorkerCheckout:
    fs: RattleFS
    agent: str
    directory: Path
    mount: Mount
    leases: list[Lease] = field(default_factory=list)
    base_seq: int = 0
    _closed: bool = False

    def commit(self, message: str = "ephemeral worker commit") -> dict[str, Any]:
        if self._closed:
            raise RattleFSError("checkout already closed")
        result = self.mount.push()
        result["message"] = message
        result["changes_since_checkout"] = self.fs.poll(self.base_seq)
        return result

    def close(self, discard: bool = True) -> None:
        for lease in self.leases:
            self.fs.release_lease(lease.lease_id)
        self.leases.clear()
        self._closed = True
        if discard and self.directory.exists():
            shutil.rmtree(self.directory)

    def __enter__(self) -> "WorkerCheckout":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close(discard=True)


def checkout_worker(
    fs: RattleFS,
    agent: str,
    directory: str | Path | None = None,
    prefix: str = "",
    lease_ttl: float = 300.0,
    lease_paths: Iterable[str] = (),
) -> WorkerCheckout:
    """Give an ephemeral worker a materialized subtree + leases. The
    workspace outlives the worker; the checkout directory does not."""
    target = Path(directory) if directory else Path(
        tempfile.mkdtemp(prefix=f"rattle-fs-{agent}-")
    )
    mount = Mount(fs, target, agent=agent)
    mount.pull(prefix)
    leases = [fs.acquire_lease(p, agent, ttl_seconds=lease_ttl) for p in lease_paths]
    return WorkerCheckout(fs=fs, agent=agent, directory=target, mount=mount,
                          leases=leases, base_seq=fs.current_seq)


# --------------------------------------------------------------------------
# Bench: delta sync vs naive full-copy sync
# --------------------------------------------------------------------------


def _deterministic_bytes(seed: str, size: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < size:
        out.extend(hashlib.sha256(f"{seed}:{counter}".encode()).digest())
        counter += 1
    return bytes(out[:size])


def bench_sync(
    files: int = 16,
    file_bytes: int = 256 * 1024,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    edited_files: int = 4,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Identical-final-hash proof: after a small edit round, delta sync
    (only unseen chunks) vs naive full-copy sync (every byte, every time).

    Also measures live-feed propagation latency (write -> subscriber
    callback) against the <0.5 s inspiration budget.
    """
    if files <= 0 or file_bytes <= 0 or edited_files <= 0 or edited_files > files:
        raise ValueError("invalid bench parameters")
    fs = RattleFS(chunk_size=chunk_size)
    for i in range(files):
        # Half the files share a common prefix block: dedupe is exercised.
        shared = _deterministic_bytes("shared-prefix", file_bytes // 2)
        unique = _deterministic_bytes(f"file-{i}", file_bytes - file_bytes // 2)
        fs.write(f"workspace/file-{i:02d}.bin", shared + unique, author="bench")

    with tempfile.TemporaryDirectory(prefix="rattle-fs-bench-") as tmp:
        mount = Mount(fs, Path(tmp) / "mount", agent="bench-mount")
        initial = mount.pull()

        propagation: list[float] = []
        seen_at: list[float] = []
        sub = fs.subscribe(lambda event: seen_at.append(time.perf_counter()))
        for i in range(edited_files):
            data = bytearray(fs.read(f"workspace/file-{i:02d}.bin"))
            data[1000:1100] = _deterministic_bytes(f"edit-{i}", 100)
            started = time.perf_counter()
            fs.write(f"workspace/file-{i:02d}.bin", bytes(data), author="bench-editor")
            propagation.append((seen_at[-1] - started) * 1000.0)
        fs.unsubscribe(sub)

        delta = mount.pull()

        naive_dir = Path(tmp) / "naive"
        naive_started = time.perf_counter()
        naive_bytes = 0
        for info in fs.list_files():
            data = fs.read(info["path"])
            naive_bytes += len(data)
            target = naive_dir.joinpath(*PurePosixPath(info["path"]).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        naive_seconds = time.perf_counter() - naive_started
        naive_entries = {
            p.relative_to(naive_dir).as_posix(): _sha256_hex(p.read_bytes())
            for p in sorted(naive_dir.rglob("*")) if p.is_file()
        }
        naive_hash = tree_hash(naive_entries)
        delta_hash = mount.local_tree_digest()
        workspace_hash = fs.tree_digest()

        # Range-read proof on the largest file: fetch 4 KiB mid-file.
        range_probe = fs.read_range("workspace/file-00.bin", file_bytes // 2, 4096)

    propagation_ms = max(propagation) if propagation else 0.0
    payload = {
        "files": files,
        "file_bytes": file_bytes,
        "chunk_size": chunk_size,
        "edited_files": edited_files,
        "logical_bytes": files * file_bytes,
        "initial_pull_bytes": initial["bytes_transferred"],
        "delta_bytes_transferred": delta["bytes_transferred"],
        "delta_chunks_transferred": delta["chunks_transferred"],
        "delta_seconds": delta["seconds"],
        "naive_bytes_transferred": naive_bytes,
        "naive_seconds": round(naive_seconds, 6),
        "bytes_saved_ratio": round(1.0 - delta["bytes_transferred"] / naive_bytes, 4)
        if naive_bytes else 0.0,
        "propagation_ms_max": round(propagation_ms, 4),
        "propagation_budget_ms": PROPAGATION_BUDGET_MS,
        "range_read": {k: v for k, v in range_probe.items() if k != "data"},
        "tree_sha256_workspace": workspace_hash,
        "tree_sha256_delta_mount": delta_hash,
        "tree_sha256_naive_copy": naive_hash,
        "hashes_identical": workspace_hash == delta_hash == naive_hash,
        "chunk_store": fs.chunks.stats(),
    }
    receipt = build_fs_receipt(payload, key=signing_key)
    verified, _ = verify_fs_receipt(receipt, key=signing_key)
    tampered = json.loads(json.dumps(receipt))
    tampered["payload"]["delta_bytes_transferred"] = 0
    tamper_ok, _ = verify_fs_receipt(tampered, key=signing_key)
    payload["receipt_verified"] = verified
    payload["tamper_detected"] = not tamper_ok
    payload["verdict"] = (
        "win"
        if fs_is_win(naive_bytes, delta["bytes_transferred"], payload["hashes_identical"],
                     propagation_ms, verified, not tamper_ok)
        else "rejected"
    )
    payload["receipt"] = receipt
    return payload


def demo_fs() -> dict[str, Any]:
    """Small end-to-end story: two agents, one workspace, live feed,
    merge, snapshot, ephemeral worker, bench verdict."""
    fs = RattleFS(chunk_size=1024)
    feed: list[dict[str, Any]] = []
    fs.subscribe(lambda e: feed.append(e.to_dict()))
    fs.write("workspace/plan.md", "# Plan\nstep one\nstep two\n", author="neon")
    fs.write("workspace/data.bin", _deterministic_bytes("demo", 8192), author="helium")
    # Concurrent non-overlapping edits merge cleanly.
    base = fs.stat("workspace/plan.md")["version"]
    fs.write("workspace/plan.md", "# Plan\nstep one (done)\nstep two\n", author="neon")
    fs.merge_write("workspace/plan.md", base, "# Plan\nstep one\nstep two\nstep three\n",
                   author="helium")
    snap = fs.snapshot("before-worker")
    with checkout_worker(fs, "ephemeral-1", lease_paths=["workspace/data.bin"]) as worker:
        target = worker.directory / "workspace" / "plan.md"
        target.write_text(target.read_text(encoding="utf-8") + "step four\n",
                          encoding="utf-8")
        commit = worker.commit()
    bench = bench_sync(files=8, file_bytes=128 * 1024, edited_files=2)
    return {
        "plan_final": fs.read_text("workspace/plan.md"),
        "feed_events": len(feed),
        "snapshot": snap["name"],
        "worker_pushed": commit["files_pushed"],
        "stats": fs.stats(),
        "inventory": fs.completeness_inventory(),
        "bench_verdict": bench["verdict"],
        "bench_delta_bytes": bench["delta_bytes_transferred"],
        "bench_naive_bytes": bench["naive_bytes_transferred"],
        "bench_propagation_ms_max": bench["propagation_ms_max"],
        "receipt": fs.receipt(),
    }
