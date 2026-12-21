"""Content-addressed action cache (clean-room, stdlib only).

Concept adapted from sccache (Apache-2.0 project): a build/action result is
stored under a hash of everything that could change it, so an identical
action is served from disk instead of being recomputed.  No sccache code is
used or copied.  This generalises the factory's one-off atlas disk cache
(keyed by source SHA) to any action: the key hashes the command, the named
input contents, selected environment values, and an optional tool version,
using length-prefixed fields so field boundaries can never be ambiguous.

Layout under the cache directory::

    <dir>/<key[:2]>/<key>.bin    raw result bytes
    <dir>/<key[:2]>/<key>.json   metadata sidecar incl. SHA-256 of the bytes

Every ``get`` re-verifies the SHA-256 before returning bytes; a corrupt or
tampered entry is evicted and reported as a miss (counted in the stats),
never served.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = ["ActionCache", "CacheEntry", "action_key"]

_FORMAT_VERSION = 1
_HEX = set("0123456789abcdef")


def _field(hasher: "hashlib._Hash", label: bytes, data: bytes) -> None:
    """Feed one length-prefixed field; boundaries are unambiguous."""
    hasher.update(label)
    hasher.update(b"\x00")
    hasher.update(str(len(data)).encode("ascii"))
    hasher.update(b"\x00")
    hasher.update(data)
    hasher.update(b"\x00")


def _input_bytes(value: bytes | bytearray | memoryview | str | Path) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, Path):
        return value.read_bytes()
    if isinstance(value, str):
        return value.encode("utf-8")
    raise TypeError(f"cache input must be bytes, str, or Path, got {type(value).__name__}")


def action_key(
    inputs: Mapping[str, bytes | str | Path]
    | Iterable[tuple[str, bytes | str | Path]]
    | None = None,
    command: str | Sequence[str] = "",
    *,
    env: Mapping[str, str] | None = None,
    tool_version: str = "",
) -> str:
    """Deterministic SHA-256 key for one action.

    Input names matter (renaming an input changes the key) but input order
    does not.  ``Path`` inputs are hashed by file content, not by path, so
    the same bytes in a different worktree still hit.  ``env`` should carry
    only the environment values the action actually depends on.
    """
    hasher = hashlib.sha256()
    _field(hasher, b"format", str(_FORMAT_VERSION).encode("ascii"))
    if isinstance(command, str):
        argv = [command] if command else []
    else:
        argv = [str(part) for part in command]
    for index, part in enumerate(argv):
        _field(hasher, f"argv[{index}]".encode("ascii"), part.encode("utf-8"))
    _field(hasher, b"tool_version", str(tool_version).encode("utf-8"))

    pairs: list[tuple[str, bytes | str | Path]] = []
    if inputs is not None:
        items = inputs.items() if isinstance(inputs, Mapping) else inputs
        pairs = [(str(name), value) for name, value in items]
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError("cache input names must be unique")
    for name, value in sorted(pairs, key=lambda pair: pair[0]):
        _field(hasher, b"input-name", name.encode("utf-8"))
        _field(hasher, b"input-sha256", hashlib.sha256(_input_bytes(value)).digest())

    for name in sorted(env or {}):
        _field(hasher, b"env-name", str(name).encode("utf-8"))
        _field(hasher, b"env-value", str((env or {})[name]).encode("utf-8"))
    return hasher.hexdigest()


@dataclass(frozen=True)
class CacheEntry:
    """One verified cache hit (or the entry just stored by ``put``)."""

    key: str
    data: bytes
    metadata: dict[str, Any] = field(default_factory=dict)
    sha256: str = ""
    size_bytes: int = 0


class ActionCache:
    """Disk-backed content-addressed cache rooted at ``directory``."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._corruptions = 0
        self._bytes_read = 0
        self._bytes_written = 0

    # -- key helpers -----------------------------------------------------
    @staticmethod
    def key_for(
        inputs: Mapping[str, bytes | str | Path]
        | Iterable[tuple[str, bytes | str | Path]]
        | None = None,
        command: str | Sequence[str] = "",
        *,
        env: Mapping[str, str] | None = None,
        tool_version: str = "",
    ) -> str:
        return action_key(inputs, command, env=env, tool_version=tool_version)

    def _paths(self, key: str) -> tuple[Path, Path]:
        if len(key) != 64 or any(char not in _HEX for char in key):
            raise ValueError("cache key must be a 64-character lowercase hex SHA-256")
        shard = self.directory / key[:2]
        return shard / f"{key}.bin", shard / f"{key}.json"

    # -- core operations -------------------------------------------------
    def get(self, key: str) -> CacheEntry | None:
        """Return the verified entry for ``key``, or ``None`` on a miss."""
        data_path, meta_path = self._paths(key)
        if not data_path.is_file() or not meta_path.is_file():
            self._misses += 1
            return None
        try:
            sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
            data = data_path.read_bytes()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return self._evict_corrupt(key, data_path, meta_path)
        digest = hashlib.sha256(data).hexdigest()
        if (
            not isinstance(sidecar, dict)
            or sidecar.get("format") != _FORMAT_VERSION
            or sidecar.get("key") != key
            or sidecar.get("sha256") != digest
            or sidecar.get("size_bytes") != len(data)
            or not isinstance(sidecar.get("metadata", {}), dict)
        ):
            return self._evict_corrupt(key, data_path, meta_path)
        self._hits += 1
        self._bytes_read += len(data)
        return CacheEntry(
            key=key,
            data=data,
            metadata=dict(sidecar.get("metadata", {})),
            sha256=digest,
            size_bytes=len(data),
        )

    def _evict_corrupt(self, key: str, data_path: Path, meta_path: Path) -> None:
        self._corruptions += 1
        self._misses += 1
        for path in (data_path, meta_path):
            try:
                path.unlink()
            except OSError:
                pass
        return None

    def put(
        self,
        key: str,
        data: bytes | bytearray | memoryview | str,
        metadata: Mapping[str, Any] | None = None,
    ) -> CacheEntry:
        """Store ``data`` under ``key`` atomically, with JSON metadata."""
        data_path, meta_path = self._paths(key)
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        meta = dict(metadata or {})
        # Fail before touching disk if metadata is not JSON-serialisable.
        sidecar = {
            "format": _FORMAT_VERSION,
            "key": key,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "metadata": meta,
        }
        sidecar_bytes = (json.dumps(sidecar, sort_keys=True) + "\n").encode("utf-8")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_atomic(data_path, payload)
        self._write_atomic(meta_path, sidecar_bytes)
        self._puts += 1
        self._bytes_written += len(payload)
        return CacheEntry(
            key=key,
            data=payload,
            metadata=meta,
            sha256=sidecar["sha256"],
            size_bytes=len(payload),
        )

    @staticmethod
    def _write_atomic(path: Path, payload: bytes) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def get_or_compute(
        self,
        key: str,
        producer: Callable[[], bytes | str],
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[CacheEntry, bool]:
        """Return ``(entry, was_hit)``, computing and storing on a miss."""
        hit = self.get(key)
        if hit is not None:
            return hit, True
        return self.put(key, producer(), metadata), False

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            data_path, meta_path = self._paths(key)
        except ValueError:
            return False
        return data_path.is_file() and meta_path.is_file()

    def stats(self) -> dict[str, Any]:
        """Hit/miss accounting for this cache instance (process-local)."""
        lookups = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "puts": self._puts,
            "corruptions": self._corruptions,
            "bytes_read": self._bytes_read,
            "bytes_written": self._bytes_written,
            "hit_rate": (self._hits / lookups) if lookups else 0.0,
        }
