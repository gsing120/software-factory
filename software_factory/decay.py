"""Rattle Decay: Caudal attention-decay context-pollution prevention.

Multi-turn coding sessions accumulate tangential threads, abandoned spikes, and
obsolete notes that inflate prompt tokens and dilute semantic retrieval. Rattle
Decay models per-topic attention with exponential half-life decay and
logarithmic frequency reinforcement:

    age = max(0, current_turn - last_turn)
    decay_factor = 0.5 ** (age / half_life)
    frequency_reinforcement = 1.0 + frequency_boost * math.log1p(access_count)
    decayed_score = base_weight * decay_factor * frequency_reinforcement

Pinned or protected entries retain a non-evictable floor. Active frequent
topics stay sharp and rank first in Recall and the context budgeter while
stale context-pollution threads decay out before active topics are truncated.
Every report emits a canonical offline-verifiable SHA-256 (and optional
HMAC-SHA256) receipt verified via constant-time ``hmac.compare_digest``.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import hmac
import json
import math
import os
import re
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .context import estimate_tokens, pack_decayed_context
from .gates import check_rattle_contracts
from .recall import RecallIndex

DECAY_SCHEMA_VERSION = "1.0"
DECAY_RECEIPT_SCHEMA = "rattle-decay-1.0"
DEFAULT_HALF_LIFE = 6.0
DEFAULT_HALF_LIFE_SECONDS = 3600.0
DEFAULT_FREQUENCY_BOOST = 0.65
DEFAULT_EVICTION_THRESHOLD = 0.20
DEFAULT_PINNED_FLOOR = 1.0
MAX_SPREADING_BOOST = 1.0
VALID_DECAY_MODES = ("turns", "wall_clock")
ATTENTION_LEDGER_RELPATH = Path(".factory") / "attention.json"


def _validate_positive_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0 (got {value!r})")
    return val


def _validate_non_negative_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0 (got {value!r})")
    return val


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0 (got {value!r})")
    return value


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_is_stale(score_milli: int, threshold_milli: int, pinned: bool) -> bool:
    """Mirror of ``rattle-decay/src/lib.rt::entry_is_stale``."""
    return (not pinned) and (score_milli < threshold_milli)


def decay_is_win(
    *,
    naive_tokens: int,
    decay_tokens: int,
    naive_accuracy_bps: int,
    decay_accuracy_bps: int,
    frequent_retained: int,
    frequent_total: int,
    stale_evicted: int,
    receipt_verified: bool,
    tamper_detected: bool,
) -> bool:
    """Mirror of ``rattle-decay/src/lib.rt::decay_is_win``."""
    return (
        decay_tokens < naive_tokens
        and decay_accuracy_bps >= naive_accuracy_bps
        and frequent_total > 0
        and frequent_retained == frequent_total
        and stale_evicted > 0
        and receipt_verified
        and tamper_detected
    )


@dataclass
class AttentionEntry:
    """Attention tracking record for one source, topic, or chunk key."""

    key: str
    access_count: int = 1
    last_turn: int = 0
    created_turn: int = 0
    base_weight: float = 1.0
    pinned: bool = False
    half_life: float | None = None
    activation_boost: float = 0.0
    last_ts: float | None = None
    created_ts: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("AttentionEntry.key must be a non-empty string")
        self.key = self.key.strip()
        self.access_count = _validate_non_negative_int("access_count", self.access_count)
        self.last_turn = _validate_non_negative_int("last_turn", self.last_turn)
        self.created_turn = _validate_non_negative_int("created_turn", self.created_turn)
        self.base_weight = _validate_positive_finite("base_weight", self.base_weight)
        self.pinned = bool(self.pinned)
        if self.half_life is not None:
            self.half_life = _validate_positive_finite("half_life", self.half_life)
        self.activation_boost = min(
            MAX_SPREADING_BOOST,
            _validate_non_negative_finite("activation_boost", self.activation_boost),
        )
        if self.last_ts is not None:
            self.last_ts = _validate_non_negative_finite("last_ts", self.last_ts)
        if self.created_ts is not None:
            self.created_ts = _validate_non_negative_finite("created_ts", self.created_ts)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "key": self.key,
            "access_count": self.access_count,
            "last_turn": self.last_turn,
            "created_turn": self.created_turn,
            "base_weight": self.base_weight,
            "pinned": self.pinned,
        }
        if self.half_life is not None:
            data["half_life"] = self.half_life
        if self.activation_boost > 0.0:
            data["activation_boost"] = round(self.activation_boost, 6)
        if self.last_ts is not None:
            data["last_ts"] = self.last_ts
        if self.created_ts is not None:
            data["created_ts"] = self.created_ts
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttentionEntry":
        if not isinstance(data, dict):
            raise ValueError("AttentionEntry payload must be a mapping")
        raw_hl = data.get("half_life")
        raw_last_ts = data.get("last_ts")
        raw_created_ts = data.get("created_ts")
        return cls(
            key=str(data.get("key", "")),
            access_count=int(data.get("access_count", 1)),
            last_turn=int(data.get("last_turn", 0)),
            created_turn=int(data.get("created_turn", 0)),
            base_weight=float(data.get("base_weight", 1.0)),
            pinned=bool(data.get("pinned", False)),
            half_life=None if raw_hl is None else float(raw_hl),
            activation_boost=float(data.get("activation_boost", 0.0)),
            last_ts=None if raw_last_ts is None else float(raw_last_ts),
            created_ts=None if raw_created_ts is None else float(raw_created_ts),
        )


class AttentionLedger:
    """In-memory and JSON-backed attention decay ledger."""

    def __init__(
        self,
        *,
        half_life: float = DEFAULT_HALF_LIFE,
        frequency_boost: float = DEFAULT_FREQUENCY_BOOST,
        current_turn: int = 0,
        pinned_floor: float = DEFAULT_PINNED_FLOOR,
        decay_mode: str = "turns",
        half_life_seconds: float = DEFAULT_HALF_LIFE_SECONDS,
        entries: dict[str, AttentionEntry] | None = None,
        namespace_half_lives: dict[str, float] | None = None,
        links: dict[str, dict[str, float]] | None = None,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        if decay_mode not in VALID_DECAY_MODES:
            raise ValueError(
                f"decay_mode must be one of {VALID_DECAY_MODES} (got {decay_mode!r})"
            )
        self.half_life = _validate_positive_finite("half_life", half_life)
        self.frequency_boost = _validate_non_negative_finite("frequency_boost", frequency_boost)
        self.current_turn = _validate_non_negative_int("current_turn", current_turn)
        self.pinned_floor = _validate_non_negative_finite("pinned_floor", pinned_floor)
        self.decay_mode = decay_mode
        self.half_life_seconds = _validate_positive_finite("half_life_seconds", half_life_seconds)
        self.entries: dict[str, AttentionEntry] = {}
        self.namespace_half_lives: dict[str, float] = {}
        self.links: dict[str, dict[str, float]] = {}
        self.events: list[dict[str, Any]] = []
        if entries:
            for key, entry in entries.items():
                if not isinstance(entry, AttentionEntry):
                    raise TypeError(f"Expected AttentionEntry for {key!r}")
                self.entries[entry.key] = entry
        if namespace_half_lives:
            for prefix, hl in namespace_half_lives.items():
                self.set_namespace_half_life(prefix, hl)
        if links:
            for src, targets in links.items():
                if not isinstance(targets, dict):
                    raise ValueError(f"Links for {src!r} must be a mapping")
                for dst, w in targets.items():
                    src_norm = str(src).strip()
                    dst_norm = str(dst).strip()
                    if not src_norm or not dst_norm or src_norm == dst_norm:
                        continue
                    validated_w = _validate_positive_finite("link weight", w)
                    if validated_w > 1.0:
                        raise ValueError(f"link weight must be <= 1.0 (got {w!r})")
                    self.links.setdefault(src_norm, {})[dst_norm] = validated_w
                    self.links.setdefault(dst_norm, {})[src_norm] = validated_w
        if events:
            self.events = [dict(ev) for ev in events if isinstance(ev, dict)]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def _record_event(
        self,
        op: str,
        *,
        turn: int | None = None,
        now_ts: float | None = None,
        **details: Any,
    ) -> dict[str, Any]:
        ts = time.time() if now_ts is None else _validate_non_negative_finite("now_ts", now_ts)
        ev_turn = self.current_turn if turn is None else _validate_non_negative_int("turn", turn)
        event: dict[str, Any] = {
            "op": op,
            "turn": ev_turn,
            "ts": round(ts, 6),
            **details,
        }
        self.events.append(event)
        return event

    def set_namespace_half_life(self, prefix: str, half_life: float) -> None:
        """Configure a custom half-life override for keys starting with ``prefix``."""
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("namespace prefix must be a non-empty string")
        self.namespace_half_lives[prefix.strip()] = _validate_positive_finite("half_life", half_life)

    def effective_half_life(self, key: str) -> float:
        """Resolve per-key -> longest-namespace -> ledger default half-life."""
        entry = self.entries.get(key)
        if entry is not None and entry.half_life is not None:
            return entry.half_life
        best_prefix = ""
        best_hl: float | None = None
        for prefix, hl in self.namespace_half_lives.items():
            if key.startswith(prefix) and len(prefix) > len(best_prefix):
                best_prefix = prefix
                best_hl = hl
        if best_hl is not None:
            return best_hl
        return self.half_life_seconds if self.decay_mode == "wall_clock" else self.half_life

    def link(
        self,
        key_a: str,
        key_b: str,
        weight: float = 0.4,
        *,
        now_ts: float | None = None,
    ) -> float:
        """Create/update an undirected entity co-occurrence link for 1-hop spreading activation."""
        if not isinstance(key_a, str) or not key_a.strip():
            raise ValueError("key_a must be a non-empty string")
        if not isinstance(key_b, str) or not key_b.strip():
            raise ValueError("key_b must be a non-empty string")
        a = key_a.strip()
        b = key_b.strip()
        if a == b:
            raise ValueError("Cannot link a key to itself")
        validated_weight = _validate_positive_finite("weight", weight)
        if validated_weight > 1.0:
            raise ValueError(f"link weight must be <= 1.0 (got {weight!r})")
        self.links.setdefault(a, {})[b] = validated_weight
        self.links.setdefault(b, {})[a] = validated_weight
        self._record_event("link", now_ts=now_ts, key_a=a, key_b=b, weight=validated_weight)
        return validated_weight

    def _propagate_activation(
        self,
        source_key: str,
        effective_turn: int,
        ts: float,
    ) -> list[str]:
        """Bounded 1-hop spreading activation to direct co-occurring neighbors (never mutates pinned)."""
        neighbors = self.links.get(source_key)
        if not neighbors:
            return []
        boosted: list[str] = []
        for neighbor_key in sorted(neighbors):
            neighbor = self.entries.get(neighbor_key)
            if neighbor is None:
                continue
            edge_weight = neighbors[neighbor_key]
            # Pull recency partially toward the active turn/timestamp
            if effective_turn > neighbor.last_turn:
                turn_step = int(round((effective_turn - neighbor.last_turn) * edge_weight))
                if turn_step > 0:
                    neighbor.last_turn = min(effective_turn, neighbor.last_turn + turn_step)
            if neighbor.last_ts is not None and ts > neighbor.last_ts:
                neighbor.last_ts = min(ts, neighbor.last_ts + (ts - neighbor.last_ts) * edge_weight)
            # Bounded additive activation boost (capped at MAX_SPREADING_BOOST)
            neighbor.activation_boost = round(
                min(MAX_SPREADING_BOOST, neighbor.activation_boost + edge_weight * 0.5),
                6,
            )
            boosted.append(neighbor_key)
        return boosted

    def touch(
        self,
        key: str,
        turn: int | None = None,
        weight: float | None = None,
        pinned: bool = False,
        *,
        base_weight: float | None = None,
        half_life: float | None = None,
        now_ts: float | None = None,
        propagate: bool = True,
    ) -> AttentionEntry:
        """Record an access to ``key`` at ``turn`` (defaulting to ``current_turn``)."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        norm_key = key.strip()
        if weight is not None and base_weight is not None:
            w1 = _validate_positive_finite("weight", weight)
            w2 = _validate_positive_finite("base_weight", base_weight)
            if not math.isclose(w1, w2):
                raise ValueError("Conflicting weight and base_weight arguments passed to touch()")
            explicit_weight: float | None = w2
        elif base_weight is not None:
            explicit_weight = _validate_positive_finite("base_weight", base_weight)
        elif weight is not None:
            explicit_weight = _validate_positive_finite("weight", weight)
        else:
            explicit_weight = None

        validated_hl = None if half_life is None else _validate_positive_finite("half_life", half_life)
        effective_turn = self.current_turn if turn is None else _validate_non_negative_int("turn", turn)
        if effective_turn > self.current_turn:
            self.current_turn = effective_turn
        ts = time.time() if now_ts is None else _validate_non_negative_finite("now_ts", now_ts)

        existing = self.entries.get(norm_key)
        if existing is None:
            entry = AttentionEntry(
                key=norm_key,
                access_count=1,
                last_turn=effective_turn,
                created_turn=effective_turn,
                base_weight=1.0 if explicit_weight is None else explicit_weight,
                pinned=bool(pinned),
                half_life=validated_hl,
                last_ts=ts,
                created_ts=ts,
            )
            self.entries[norm_key] = entry
        else:
            existing.access_count += 1
            if effective_turn > existing.last_turn:
                existing.last_turn = effective_turn
            if existing.last_ts is None or ts > existing.last_ts:
                existing.last_ts = ts
            if existing.created_ts is None:
                existing.created_ts = ts
            if explicit_weight is not None:
                existing.base_weight = explicit_weight
            if validated_hl is not None:
                existing.half_life = validated_hl
            if pinned:
                existing.pinned = True
            entry = existing

        self._record_event(
            "touch",
            turn=effective_turn,
            now_ts=ts,
            key=norm_key,
            base_weight=entry.base_weight,
            pinned=entry.pinned,
        )
        if propagate:
            self._propagate_activation(norm_key, effective_turn, ts)
        return entry

    def amplify(
        self,
        key: str,
        factor: float = 1.5,
        *,
        now_ts: float | None = None,
    ) -> AttentionEntry:
        """Amplify an existing key's ``base_weight`` by ``factor`` (> 0)."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        norm_key = key.strip()
        validated_factor = _validate_positive_finite("factor", factor)
        entry = self.entries.get(norm_key)
        if entry is None:
            raise KeyError(f"Attention key not found: {norm_key!r}")
        entry.base_weight = round(entry.base_weight * validated_factor, 6)
        self._record_event(
            "amplify",
            now_ts=now_ts,
            key=norm_key,
            factor=validated_factor,
            base_weight=entry.base_weight,
        )
        return entry

    def suppress(
        self,
        key: str,
        factor: float = 0.25,
        *,
        now_ts: float | None = None,
    ) -> AttentionEntry:
        """Suppress an existing key's ``base_weight`` by ``factor`` (> 0)."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        norm_key = key.strip()
        validated_factor = _validate_positive_finite("factor", factor)
        entry = self.entries.get(norm_key)
        if entry is None:
            raise KeyError(f"Attention key not found: {norm_key!r}")
        entry.base_weight = max(1e-6, round(entry.base_weight * validated_factor, 6))
        entry.activation_boost = round(entry.activation_boost * min(validated_factor, 1.0), 6)
        self._record_event(
            "suppress",
            now_ts=now_ts,
            key=norm_key,
            factor=validated_factor,
            base_weight=entry.base_weight,
        )
        return entry

    def pin(self, key: str, *, now_ts: float | None = None) -> AttentionEntry:
        """Pin an existing key so it retains a non-evictable score floor."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        norm_key = key.strip()
        entry = self.entries.get(norm_key)
        if entry is None:
            raise KeyError(f"Attention key not found: {norm_key!r}")
        entry.pinned = True
        self._record_event("pin", now_ts=now_ts, key=norm_key)
        return entry

    def unpin(self, key: str, *, now_ts: float | None = None) -> AttentionEntry:
        """Unpin an existing key so it can decay and be evicted normally."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        norm_key = key.strip()
        entry = self.entries.get(norm_key)
        if entry is None:
            raise KeyError(f"Attention key not found: {norm_key!r}")
        entry.pinned = False
        self._record_event("unpin", now_ts=now_ts, key=norm_key)
        return entry

    def advance_turn(self, steps: int = 1) -> int:
        """Advance the ledger turn clock by ``steps`` (>= 0)."""
        validated_steps = _validate_non_negative_int("steps", steps)
        self.current_turn += validated_steps
        return self.current_turn

    def score(
        self,
        key: str,
        current_turn: int | None = None,
        *,
        now_ts: float | None = None,
    ) -> float:
        """Compute the decayed attention score for ``key`` at ``current_turn`` or ``now_ts``."""
        entry = self.entries.get(key)
        if entry is None:
            return 0.0
        eff_hl = self.effective_half_life(key)
        if self.decay_mode == "wall_clock":
            ts = time.time() if now_ts is None else _validate_non_negative_finite("now_ts", now_ts)
            age_units = 0.0 if entry.last_ts is None else max(0.0, ts - entry.last_ts)
        else:
            turn = (
                self.current_turn
                if current_turn is None
                else _validate_non_negative_int("current_turn", current_turn)
            )
            age_units = float(max(0, turn - entry.last_turn))
        decay_factor = 0.5 ** (age_units / eff_hl)
        frequency_reinforcement = 1.0 + self.frequency_boost * math.log1p(entry.access_count)
        effective_weight = entry.base_weight + entry.activation_boost
        decayed = effective_weight * decay_factor * frequency_reinforcement
        if entry.pinned:
            floor = max(self.pinned_floor, entry.base_weight)
            decayed = max(decayed, floor)
        return round(decayed, 6)

    def is_stale(
        self,
        key: str,
        current_turn: int | None = None,
        threshold: float = DEFAULT_EVICTION_THRESHOLD,
        *,
        now_ts: float | None = None,
    ) -> bool:
        """Return True iff ``key`` is not pinned and its decayed score < ``threshold``."""
        validated_threshold = _validate_non_negative_finite("threshold", threshold)
        entry = self.entries.get(key)
        if entry is None:
            return validated_threshold > 0.0
        if entry.pinned:
            return False
        current_score = self.score(key, current_turn=current_turn, now_ts=now_ts)
        score_milli = int(round(current_score * 1000))
        threshold_milli = int(round(validated_threshold * 1000))
        if current_score < validated_threshold:
            return True
        return entry_is_stale(score_milli, threshold_milli, entry.pinned)

    def evict_stale(
        self,
        current_turn: int | None = None,
        threshold: float = DEFAULT_EVICTION_THRESHOLD,
        *,
        now_ts: float | None = None,
    ) -> list[str]:
        """Remove and return all non-pinned entries whose decayed score < ``threshold``."""
        validated_threshold = _validate_non_negative_finite("threshold", threshold)
        evicted = [
            key
            for key in sorted(self.entries)
            if self.is_stale(key, current_turn=current_turn, threshold=validated_threshold, now_ts=now_ts)
        ]
        ev_turn = self.current_turn if current_turn is None else _validate_non_negative_int("current_turn", current_turn)
        for key in evicted:
            del self.entries[key]
            self._record_event("evict", turn=ev_turn, now_ts=now_ts, key=key, threshold=validated_threshold)
        return evicted

    def rank_keys(
        self,
        keys: Iterable[str] | None = None,
        *,
        current_turn: int | None = None,
        include_stale: bool = True,
        threshold: float = DEFAULT_EVICTION_THRESHOLD,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return deterministic attention rankings for ``keys`` (or all ledger entries)."""
        validated_threshold = _validate_non_negative_finite("threshold", threshold)
        turn = self.current_turn if current_turn is None else _validate_non_negative_int("current_turn", current_turn)
        target_keys = sorted(self.entries) if keys is None else list(keys)
        ranked: list[dict[str, Any]] = []
        for key in target_keys:
            entry = self.entries.get(key)
            tracked = entry is not None
            val = self.score(key, current_turn=turn, now_ts=now_ts)
            stale = (
                self.is_stale(key, current_turn=turn, threshold=validated_threshold, now_ts=now_ts)
                if tracked
                else False
            )
            if not include_stale and stale:
                continue
            ranked.append(
                {
                    "key": key,
                    "score": round(val, 4),
                    "stale": stale,
                    "tracked": tracked,
                    "pinned": entry.pinned if entry is not None else False,
                    "access_count": entry.access_count if entry is not None else 0,
                    "last_turn": entry.last_turn if entry is not None else 0,
                    "created_turn": entry.created_turn if entry is not None else 0,
                    "age": max(0, turn - entry.last_turn) if entry is not None else 0,
                    "base_weight": entry.base_weight if entry is not None else 1.0,
                    "half_life": self.effective_half_life(key) if tracked else self.half_life,
                }
            )
        ranked.sort(key=lambda item: (-item["score"], item["key"]))
        return ranked

    def snapshot(
        self,
        current_turn: int | None = None,
        *,
        threshold: float = DEFAULT_EVICTION_THRESHOLD,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Return a complete deterministic status snapshot at ``current_turn``."""
        validated_threshold = _validate_non_negative_finite("threshold", threshold)
        turn = self.current_turn if current_turn is None else _validate_non_negative_int("current_turn", current_turn)
        ranked = self.rank_keys(
            current_turn=turn,
            include_stale=True,
            threshold=validated_threshold,
            now_ts=now_ts,
        )
        stale_keys = [item["key"] for item in ranked if item["stale"]]
        active_keys = [item["key"] for item in ranked if not item["stale"]]
        pinned_keys = [item["key"] for item in ranked if item["pinned"]]
        return {
            "schema_version": DECAY_SCHEMA_VERSION,
            "current_turn": turn,
            "decay_mode": self.decay_mode,
            "half_life": self.half_life,
            "half_life_seconds": self.half_life_seconds,
            "frequency_boost": self.frequency_boost,
            "pinned_floor": self.pinned_floor,
            "threshold": validated_threshold,
            "total_entries": len(ranked),
            "active_count": len(active_keys),
            "stale_count": len(stale_keys),
            "pinned_count": len(pinned_keys),
            "active_keys": active_keys,
            "stale_keys": stale_keys,
            "pinned_keys": pinned_keys,
            "entries": ranked,
            "events_count": len(self.events),
        }

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": DECAY_SCHEMA_VERSION,
            "half_life": self.half_life,
            "frequency_boost": self.frequency_boost,
            "current_turn": self.current_turn,
            "pinned_floor": self.pinned_floor,
            "decay_mode": self.decay_mode,
            "half_life_seconds": self.half_life_seconds,
            "namespace_half_lives": {
                prefix: self.namespace_half_lives[prefix]
                for prefix in sorted(self.namespace_half_lives)
            },
            "links": {
                src: {dst: self.links[src][dst] for dst in sorted(self.links[src])}
                for src in sorted(self.links)
            },
            "events": list(self.events),
            "entries": {key: self.entries[key].to_dict() for key in sorted(self.entries)},
        }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttentionLedger":
        if not isinstance(data, dict):
            raise ValueError("AttentionLedger payload must be a JSON object")
        raw_entries = data.get("entries", {})
        if not isinstance(raw_entries, dict):
            raise ValueError("AttentionLedger.entries must be a mapping")
        parsed_entries: dict[str, AttentionEntry] = {}
        for key, raw in raw_entries.items():
            if not isinstance(raw, dict):
                raise ValueError(f"Entry for {key!r} must be an object")
            item = dict(raw)
            item.setdefault("key", key)
            entry = AttentionEntry.from_dict(item)
            parsed_entries[entry.key] = entry
        raw_ns_hl = data.get("namespace_half_lives") or {}
        if not isinstance(raw_ns_hl, dict):
            raise ValueError("AttentionLedger.namespace_half_lives must be a mapping")
        raw_links = data.get("links") or {}
        if not isinstance(raw_links, dict):
            raise ValueError("AttentionLedger.links must be a mapping")
        raw_events = data.get("events") or []
        if not isinstance(raw_events, list):
            raise ValueError("AttentionLedger.events must be a list")
        return cls(
            half_life=float(data.get("half_life", DEFAULT_HALF_LIFE)),
            frequency_boost=float(data.get("frequency_boost", DEFAULT_FREQUENCY_BOOST)),
            current_turn=int(data.get("current_turn", 0)),
            pinned_floor=float(data.get("pinned_floor", DEFAULT_PINNED_FLOOR)),
            decay_mode=str(data.get("decay_mode", "turns")),
            half_life_seconds=float(data.get("half_life_seconds", DEFAULT_HALF_LIFE_SECONDS)),
            entries=parsed_entries,
            namespace_half_lives={str(k): float(v) for k, v in raw_ns_hl.items()},
            links=raw_links,
            events=raw_events,
        )

    def save(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, path: Path, *, create_if_missing: bool = False) -> "AttentionLedger":
        target = Path(path)
        if not target.is_file():
            if create_if_missing:
                return cls()
            raise FileNotFoundError(f"Attention ledger not found: {target}")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid attention ledger JSON in {target}: {exc}") from exc
        return cls.from_dict(data)


def build_decay_receipt(payload: dict[str, Any], key: str | None = None) -> dict[str, Any]:
    """Build a canonical offline-verifiable SHA-256 (+ optional HMAC-SHA256) receipt."""
    if not isinstance(payload, dict):
        raise ValueError("Receipt payload must be a dict")
    signing_key = os.environ.get("SF_RECEIPT_KEY", "") if key is None else key
    body = {
        "schema_version": DECAY_RECEIPT_SCHEMA,
        "lane": "rattle-decay",
        "payload": payload,
    }
    canonical = _canonical_json_bytes(body)
    digest = _sha256_hex(canonical)
    signature = ""
    if signing_key:
        signature = hmac.new(signing_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return {
        **body,
        "payload_sha256": digest,
        "signature_hmac_sha256": signature,
    }


def verify_decay_receipt(receipt: Any, key: str | None = None) -> tuple[bool, list[str]]:
    """Verify a Rattle Decay receipt offline using constant-time digest comparison."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]
    errors: list[str] = []
    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        return False, ["missing payload_sha256 field"]

    body = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(body)
    actual_sha = _sha256_hex(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(
            f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}"
        )

    signing_key = os.environ.get("SF_RECEIPT_KEY", "") if key is None else key
    present_sig = receipt.get("signature_hmac_sha256", "")
    if signing_key:
        if not isinstance(present_sig, str) or not present_sig:
            errors.append("missing signature_hmac_sha256 for provided key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


def evaluate_decay_budget(
    items: list[dict[str, Any]],
    *,
    max_tokens: int = 2000,
    current_turn: int = 20,
    half_life: float = DEFAULT_HALF_LIFE,
    threshold: float = DEFAULT_EVICTION_THRESHOLD,
    frequency_boost: float = DEFAULT_FREQUENCY_BOOST,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Read-only entrypoint: apply attention decay and token budgeting to context items.

    Each item accepts ``{key, text, last_turn, access_count, pinned?, priority?, weight?}``.
    Returns pruned context, token savings, evicted/kept keys, and a signed receipt.
    """
    _validate_positive_finite("half_life", half_life)
    _validate_non_negative_finite("threshold", threshold)
    _validate_non_negative_finite("frequency_boost", frequency_boost)
    _validate_non_negative_int("current_turn", current_turn)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be an integer > 0")

    if not items:
        empty_payload = {
            "verdict": "rejected",
            "reason": "empty items corpus",
            "current_turn": current_turn,
            "half_life": half_life,
            "threshold": threshold,
            "max_tokens": max_tokens,
            "tokens_before": 0,
            "tokens_after": 0,
            "tokens_saved": 0,
            "token_savings_pct": 0.0,
            "kept_keys": [],
            "evicted_keys": [],
        }
        receipt = build_decay_receipt(empty_payload, key=signing_key)
        ok, _ = verify_decay_receipt(receipt, key=signing_key)
        return {
            "lane": "rattle-decay",
            **empty_payload,
            "pruned_context": "",
            "dropped_for_budget": [],
            "protected_keys": [],
            "scores": {},
            "receipt": receipt,
            "receipt_verified": ok,
        }

    ledger = AttentionLedger(
        half_life=half_life,
        frequency_boost=frequency_boost,
        current_turn=current_turn,
    )
    sections: list[dict[str, Any]] = []
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise ValueError(f"Item at index {idx} must be a dict")
        key = str(raw.get("key", "")).strip()
        if not key:
            raise ValueError(f"Item at index {idx} is missing a non-empty 'key'")
        text = str(raw.get("text", ""))
        last_turn = _validate_non_negative_int("last_turn", int(raw.get("last_turn", 0)))
        access_count = _validate_non_negative_int("access_count", int(raw.get("access_count", 1)))
        created_turn = _validate_non_negative_int(
            "created_turn", int(raw.get("created_turn", min(last_turn, current_turn)))
        )
        weight = _validate_positive_finite("weight", float(raw.get("weight", 1.0)))
        pinned = bool(raw.get("pinned", False))
        priority = int(raw.get("priority", 100 if pinned else 50))
        ledger.entries[key] = AttentionEntry(
            key=key,
            access_count=access_count,
            last_turn=last_turn,
            created_turn=created_turn,
            base_weight=weight,
            pinned=pinned,
        )
        sections.append(
            {
                "key": key,
                "text": text,
                "priority": priority,
                "pinned": pinned,
            }
        )

    packed = pack_decayed_context(
        sections,
        attention_ledger=ledger,
        max_tokens=max_tokens,
        current_turn=current_turn,
        eviction_threshold=threshold,
    )
    summary_payload = {
        "current_turn": current_turn,
        "half_life": half_life,
        "threshold": threshold,
        "max_tokens": max_tokens,
        "tokens_before": packed["tokens_before"],
        "tokens_after": packed["tokens_after"],
        "tokens_saved": packed["tokens_saved"],
        "token_savings_pct": packed["savings_pct"],
        "kept_keys": packed["kept_topics"],
        "evicted_keys": packed["evicted_topics"],
        "dropped_for_budget": packed["dropped_for_budget"],
        "protected_keys": packed["protected_topics"],
        "scores": packed["section_scores"],
    }
    receipt = build_decay_receipt(summary_payload, key=signing_key)
    receipt_ok, _ = verify_decay_receipt(receipt, key=signing_key)
    verdict = "win" if (packed["tokens_after"] <= max_tokens and receipt_ok) else "rejected"
    return {
        "lane": "rattle-decay",
        "verdict": verdict,
        **summary_payload,
        "pruned_context": packed["text"],
        "receipt": receipt,
        "receipt_verified": receipt_ok,
    }


def inspect_decay(
    repo: Path,
    *,
    half_life: float = DEFAULT_HALF_LIFE,
    threshold: float = DEFAULT_EVICTION_THRESHOLD,
    current_turn: int | None = None,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Inspect a repository's ``.factory/attention.json`` ledger without mutating it."""
    validated_hl = _validate_positive_finite("half_life", half_life)
    validated_thr = _validate_non_negative_finite("threshold", threshold)
    root = Path(repo).resolve()
    ledger_path = root / ATTENTION_LEDGER_RELPATH
    exists = ledger_path.is_file()
    if exists:
        ledger = AttentionLedger.load(ledger_path)
        if validated_hl != ledger.half_life:
            ledger = AttentionLedger(
                half_life=validated_hl,
                frequency_boost=ledger.frequency_boost,
                current_turn=ledger.current_turn,
                pinned_floor=ledger.pinned_floor,
                decay_mode=ledger.decay_mode,
                half_life_seconds=ledger.half_life_seconds,
                entries=dict(ledger.entries),
                namespace_half_lives=dict(ledger.namespace_half_lives),
                links=copy.deepcopy(ledger.links),
                events=list(ledger.events),
            )
    else:
        ledger = AttentionLedger(half_life=validated_hl)

    snap = ledger.snapshot(current_turn=current_turn, threshold=validated_thr)
    payload = {
        "repo": root.name,
        "ledger_relpath": ATTENTION_LEDGER_RELPATH.as_posix(),
        "exists": exists,
        "current_turn": snap["current_turn"],
        "half_life": snap["half_life"],
        "threshold": snap["threshold"],
        "total_entries": snap["total_entries"],
        "active_count": snap["active_count"],
        "stale_count": snap["stale_count"],
        "pinned_count": snap["pinned_count"],
        "active_keys": snap["active_keys"],
        "stale_keys": snap["stale_keys"],
    }
    receipt = build_decay_receipt(payload, key=signing_key)
    receipt_ok, _ = verify_decay_receipt(receipt, key=signing_key)
    return {
        "lane": "rattle-decay",
        "ledger_path": str(ledger_path),
        **payload,
        "entries": snap["entries"],
        "receipt": receipt,
        "receipt_verified": receipt_ok,
    }


def prune_decay(
    repo: Path,
    *,
    threshold: float = DEFAULT_EVICTION_THRESHOLD,
    current_turn: int | None = None,
    dry_run: bool = False,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Evict stale entries from ``<repo>/.factory/attention.json`` (or preview with ``dry_run``)."""
    validated_thr = _validate_non_negative_finite("threshold", threshold)
    root = Path(repo).resolve()
    ledger_path = root / ATTENTION_LEDGER_RELPATH
    exists = ledger_path.is_file()
    if not exists:
        payload = {
            "repo": root.name,
            "ledger_relpath": ATTENTION_LEDGER_RELPATH.as_posix(),
            "exists": False,
            "dry_run": bool(dry_run),
            "current_turn": 0 if current_turn is None else _validate_non_negative_int("current_turn", current_turn),
            "threshold": validated_thr,
            "evicted_keys": [],
            "evicted_count": 0,
            "remaining_count": 0,
        }
        receipt = build_decay_receipt(payload, key=signing_key)
        receipt_ok, _ = verify_decay_receipt(receipt, key=signing_key)
        return {
            "lane": "rattle-decay",
            "ledger_path": str(ledger_path),
            **payload,
            "receipt": receipt,
            "receipt_verified": receipt_ok,
        }

    ledger = AttentionLedger.load(ledger_path)
    turn = ledger.current_turn if current_turn is None else _validate_non_negative_int("current_turn", current_turn)
    before_count = len(ledger)
    if dry_run:
        evicted = [
            key
            for key in sorted(ledger.entries)
            if ledger.is_stale(key, current_turn=turn, threshold=validated_thr)
        ]
        remaining_count = before_count - len(evicted)
    else:
        evicted = ledger.evict_stale(current_turn=turn, threshold=validated_thr)
        if evicted:
            ledger.save(ledger_path)
        remaining_count = len(ledger)

    payload = {
        "repo": root.name,
        "ledger_relpath": ATTENTION_LEDGER_RELPATH.as_posix(),
        "exists": True,
        "dry_run": bool(dry_run),
        "current_turn": turn,
        "threshold": validated_thr,
        "evicted_keys": evicted,
        "evicted_count": len(evicted),
        "remaining_count": remaining_count,
    }
    receipt = build_decay_receipt(payload, key=signing_key)
    receipt_ok, _ = verify_decay_receipt(receipt, key=signing_key)
    return {
        "lane": "rattle-decay",
        "ledger_path": str(ledger_path),
        **payload,
        "receipt": receipt,
        "receipt_verified": receipt_ok,
    }


def _demo_session_fixture() -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Deterministic 24-turn session corpus: 1 pinned, 4 active frequent, 12 stale distractors."""
    topics: list[dict[str, Any]] = [
        {
            "key": "system/contract-invariants",
            "kind": "pinned",
            "priority": 100,
            "pinned": True,
            "turns": [1],
            "text": (
                "## System Contract Invariants (Pinned)\n"
                "Never weaken contracts, remove assertions, skip failing tests, or modify sealed holdout files. "
                "Every factory verdict must be backed by deterministic gates and offline-verifiable receipts."
            ),
        },
        {
            "key": "topic/auth-token-rotation",
            "kind": "frequent",
            "priority": 60,
            "pinned": False,
            "turns": [1, 4, 8, 12, 16, 20, 23],
            "text": (
                "## Active Thread: Auth Token Rotation\n"
                "OAuth JWT refresh token rotation requires dual-key rollover with bounded clock skew tolerance, "
                "atomic revocation list updates, and strict replay protection. When rotating signing credentials, "
                "validate kid headers against the active key ring before expiring the prior signing certificate "
                "and emit an audit event on reused refresh credentials."
            ),
        },
        {
            "key": "topic/ledger-atomic-transfer",
            "kind": "frequent",
            "priority": 60,
            "pinned": False,
            "turns": [1, 5, 9, 13, 17, 21, 24],
            "text": (
                "## Active Thread: Ledger Atomic Transfer\n"
                "Double-entry ledger transfers must conserve total balance across debit and credit accounts. "
                "Enforce idempotency keys on retry, reject negative or zero transfer amounts cleanly, and roll back "
                "both ledger rows atomically whenever balance invariants fail under concurrent settlement."
            ),
        },
        {
            "key": "topic/gate-sealed-holdout",
            "kind": "frequent",
            "priority": 60,
            "pinned": False,
            "turns": [2, 6, 10, 14, 18, 22, 24],
            "text": (
                "## Active Thread: Sealed Holdout Gate Integrity\n"
                "Before merging any work order, snapshot SHA-256 digests of sealed holdout test suites and verify "
                "integrity after coder execution. Any tamper or unauthorized modification to sealed holdout files "
                "must terminate the gate immediately with exit code 99 and reject the merge candidate."
            ),
        },
        {
            "key": "topic/cache-prefix-budget",
            "kind": "frequent",
            "priority": 60,
            "pinned": False,
            "turns": [2, 7, 11, 15, 19, 22, 23],
            "text": (
                "## Active Thread: Cache Prefix & Priority Token Budget\n"
                "Keep the L0 prompt prefix byte-identical across work orders for provider prompt cache hits. "
                "Apply diff-only compression on retries and use the priority token budgeter so protected review "
                "feedback and failing gate output survive overflow ahead of volatile context."
            ),
        },
    ]

    stale_specs = [
        (
            "stale/legacy-xml-soap-migration",
            1,
            "## Stale Tangent: Legacy XML SOAP Migration Notes\n"
            "Turn 1 exploratory brainstorm about parsing legacy SOAP XML envelopes from an archived vendor API. "
            "We discussed XSD namespace prefixes, manual tag buffers, retry token headers, and whether to map "
            "deprecated balance fields into temporary scratch tables. The vendor endpoint was retired before "
            "sprint kickoff and none of these XML schemas, envelope parsers, or staging fixture samples apply "
            "to the current architecture. Retaining full XML transcripts in prompt context wastes hundreds of "
            "tokens on dead integration details and noisy overlap words.",
        ),
        (
            "stale/obsolete-css-grid-spacing",
            1,
            "## Stale Tangent: Obsolete CSS Grid Spacing Debate\n"
            "Early layout scratchpad comparing 12-column flexbox gutters against CSS subgrid breakpoints for "
            "an internal marketing banner prototype. Includes lengthy notes on mobile drawer padding, button "
            "hover transitions, sidebar width tokens, and dark-mode border contrast ratios that were replaced "
            "by the design system two milestones ago. Keeping these old styling notes in every agent prompt "
            "pollutes context windows without contributing to backend reliability or verification gates.",
        ),
        (
            "stale/old-docker-base-image",
            1,
            "## Stale Tangent: Old Docker Base Image Comparison\n"
            "Abandoned container experiment benchmarking Alpine musl wheel compilation times versus Debian "
            "slim layers during an old CI runner spike. Lists manual apt cache cleanup flags, layer prefix "
            "ordering, proxy env vars, and temporary registry mirror endpoints from a retired build cluster. "
            "The runtime now uses standard Python 3.11 with zero third-party packages, making this entire "
            "container build matrix obsolete context pollution.",
        ),
        (
            "stale/superseded-yaml-config-draft",
            2,
            "## Stale Tangent: Superseded YAML Config Prototype\n"
            "Draft configuration proposal written in YAML before the repository standardized on TOML rules "
            "and stdlib tomllib. Contains nested anchor syntax, custom merge keys, deprecated rotation flags, "
            "and speculative plugin hooks that were never implemented. Carrying this superseded schema sketch "
            "across twenty turns bloats prompt budgets and creates false lexical overlap with real config keys.",
        ),
        (
            "stale/deprecated-v1-pagination",
            2,
            "## Stale Tangent: Deprecated v1 Offset Pagination Notes\n"
            "Old API troubleshooting notes for offset-based page numbers on a v1 reporting endpoint that was "
            "replaced by keyset cursors. Details off-by-one row skips during concurrent inserts, stale cache "
            "invalidation headers, and SQL LIMIT/OFFSET query plans from an archived analytics database. "
            "No active work order touches v1 pagination or offset cursor decoding.",
        ),
        (
            "stale/old-staging-dns-ticket",
            2,
            "## Stale Tangent: Resolved Staging DNS Ticket\n"
            "Incident log from an expired TLS wildcard record on a temporary staging subdomain last quarter. "
            "Captures dig outputs, TTL countdown observations, CNAME propagation waits, and load balancer "
            "healthcheck retries before ops refreshed the DNS zone. The ticket is closed and completely "
            "unrelated to current coding, testing, or contract verification tasks.",
        ),
        (
            "stale/archived-slack-alert-thread",
            3,
            "## Stale Tangent: Archived Alert Noise Thread\n"
            "Copy-pasted chat transcript debating pager alert thresholds for a noisy sandbox CPU spike "
            "caused by a one-off load generator script. Includes casual follow-ups, timezone scheduling "
            "comments, and provisional mute windows that have long expired. Unfiltered chat transcripts "
            "are classic context pollution that crowd out active engineering specifications.",
        ),
        (
            "stale/legacy-csv-parser-spike",
            3,
            "## Stale Tangent: Legacy CSV Delimiter Spike\n"
            "Quick spike investigating semicolon-delimited CSV exports with Windows-1252 encoding and "
            "embedded quotes from an old spreadsheet import tool. Lists heuristic dialect sniffing ideas, "
            "BOM stripping edge cases, and manual transfer column remapping that were discarded once the "
            "upstream pipeline switched to canonical JSON receipts.",
        ),
        (
            "stale/archived-onboarding-checklist",
            3,
            "## Stale Tangent: Archived Onboarding Checklist\n"
            "General workspace setup reminders from turn 3 covering editor font ligatures, shell prompt "
            "themes, keyboard shortcuts, and optional local tmux pane layouts. Helpful once at setup time "
            "but pure prompt bloat during deep debugging and verification turns twenty steps later.",
        ),
        (
            "stale/old-benchmark-scratchpad",
            4,
            "## Stale Tangent: Old Scratchpad Timing Notes\n"
            "Unstructured timing estimates jotted down before deterministic benchmarks existed. Contains "
            "rough stopwatch readings, unverified speedup guesses, and provisional memory numbers from a "
            "noisy laptop run. Replaced entirely by deterministic contract-checked benchmark harnesses.",
        ),
        (
            "stale/superseded-webhook-retry-draft",
            4,
            "## Stale Tangent: Superseded Webhook Retry Draft\n"
            "Early sketch proposing exponential backoff queues, dead-letter polling intervals, and custom "
            "signature headers for an outbound webhook sender that was descoped from the milestone. Keeps "
            "mentioning signing tokens, retry diffs, and gate timeouts while offering zero current value.",
        ),
        (
            "stale/abandoned-graphql-schema-idea",
            4,
            "## Stale Tangent: Abandoned GraphQL Schema Idea\n"
            "Speculative GraphQL type definitions and resolver batching notes for a browser dashboard that "
            "was never scheduled. Includes verbose SDL snippets, pagination edges, cache directive stubs, "
            "and federation gateway tradeoffs that inflate token counts on every turn unless decayed away.",
        ),
    ]

    for key, turn, text in stale_specs:
        topics.append(
            {
                "key": key,
                "kind": "stale",
                "priority": 40,
                "pinned": False,
                "turns": [turn],
                "text": text,
            }
        )

    probes: list[tuple[str, str]] = [
        ("jwt refresh key rollover and replay protection", "topic/auth-token-rotation"),
        ("how do we rotate auth signing credentials safely", "topic/auth-token-rotation"),
        ("conserve total money balance on transfer rollback", "topic/ledger-atomic-transfer"),
        ("idempotency key double entry debit invariant", "topic/ledger-atomic-transfer"),
        ("detect tampering on sealed holdout test files", "topic/gate-sealed-holdout"),
        ("sha256 integrity verification before merge gate", "topic/gate-sealed-holdout"),
        ("keep prompt prefix stable and compress retry diff", "topic/cache-prefix-budget"),
        ("priority token budgeter protects review feedback", "topic/cache-prefix-budget"),
    ]
    return topics, probes


def rattle_decay_contract_text() -> str:
    return """# Contract: rattle-decay attention decay and context pollution prevention

## Requires
- effects: fs (read/write only `.factory/attention.json` during ledger persistence; scaffold writes only `contracts/rattle-decay.md` and `rattle-decay/`)
- Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.
- Decay parameters are validated under default deny: `half_life > 0`, `frequency_boost >= 0`, `threshold >= 0`, `max_tokens > 0`, and non-empty keys.
- Pinned or protected sections (`priority >= 100` or `pinned=True`) are explicitly marked before context packing.

## Ensures
- Decayed attention score follows `base_weight * (0.5 ** (age / half_life)) * (1.0 + frequency_boost * log1p(access_count))` deterministically for every tracked key.
- Pinned entries and protected sections (`priority >= 100`) are never evicted as stale regardless of turn age.
- Stale non-protected topics below `eviction_threshold` are evicted before truncating active or frequently accessed topics.
- Recall integration preserves the zero-overhead fast path when `attention_ledger is None` and filters stale tracked sources while boosting active frequent sources when decay is enabled.
- Multi-turn benchmark proof requires `decay_tokens < naive_tokens`, `decay_recall_accuracy >= naive_recall_accuracy`, 100% retention of frequent active topics, non-zero eviction of stale topics, and median query latency under 10 ms.
- Every decay report emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified via constant-time `hmac.compare_digest`; tampered receipts are rejected under default deny.
- The verdict core is written in Rattle (`rattle-decay/src/lib.rt`) and mirrored by the Python harness.

## Failure modes
- Invalid parameters (`half_life <= 0`, negative `threshold`, `max_tokens <= 0`, or empty key): raises `ValueError` immediately under default deny.
- Empty context item corpus passed to `evaluate_decay_budget`: returns `verdict="rejected"` with diagnostic reason and a verifiable receipt.
- Receipt payload digest or HMAC signature mismatch: `verify_decay_receipt` returns `(False, errors)` and rejects the artifact.
- Accuracy regression, zero token savings, or dropped frequent active topic in benchmark proof: verdict evaluates to `"rejected"`.

## Assumptions
- Turn-based exponential half-life decay with logarithmic frequency reinforcement captures multi-turn working-memory relevance without requiring external embeddings or stateful vector services.
- Approximate token counting (`ceil(len(text) / 4)`) provides deterministic, provider-independent token budget measurement.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_decay_rt_source() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Decay verdict core, written in Rattle (.rt).
// Attention decay prevents multi-turn context pollution: stale distractors
// are evicted and tokens are saved only when recall accuracy does not
// regress, frequent active topics are retained, and receipt verification holds.

#[total]
pub fn decay_is_win(
    naive_tokens: u32,
    decay_tokens: u32,
    naive_accuracy_bps: u32,
    decay_accuracy_bps: u32,
    frequent_retained: u32,
    frequent_total: u32,
    stale_evicted: u32,
    receipt_verified: bool,
    tamper_detected: bool,
) -> bool
    ensures win {
        result ≡ true →
            decay_tokens < naive_tokens ∧
            decay_accuracy_bps >= naive_accuracy_bps ∧
            frequent_total > 0 ∧
            frequent_retained ≡ frequent_total ∧
            stale_evicted > 0 ∧
            receipt_verified ≡ true ∧
            tamper_detected ≡ true
    }
    ensures no_accuracy_regression {
        decay_accuracy_bps < naive_accuracy_bps → result ≡ false
    }
    ensures must_save_tokens {
        decay_tokens >= naive_tokens → result ≡ false
    }
    ensures preserve_frequent {
        frequent_total ≡ 0 ∨ frequent_retained < frequent_total → result ≡ false
    }
    ensures must_evict_stale {
        stale_evicted ≡ 0 → result ≡ false
    }
    ensures receipt_required {
        receipt_verified ≡ false ∨ tamper_detected ≡ false → result ≡ false
    }
{
    decay_tokens < naive_tokens
        && decay_accuracy_bps >= naive_accuracy_bps
        && frequent_total > 0
        && frequent_retained == frequent_total
        && stale_evicted > 0
        && receipt_verified
        && tamper_detected
}

#[total]
pub fn entry_is_stale(
    score_milli: u32,
    threshold_milli: u32,
    pinned: bool,
) -> bool
    ensures pinned_never_stale {
        pinned ≡ true → result ≡ false
    }
    ensures stale_below_threshold {
        result ≡ true → pinned ≡ false ∧ score_milli < threshold_milli
    }
{
    !pinned && score_milli < threshold_milli
}
'''


def rattle_decay_readme_text() -> str:
    return (
        "# rattle-decay\n\n"
        "Caudal attention-decay context-pollution prevention for the factory "
        "(`sf decay demo|status|prune|budget`), written around a Rattle contract.\n\n"
        "- Exponential half-life decay + logarithmic frequency reinforcement keeps active frequent topics sharp.\n"
        "- Stale tangential threads decay out of Recall ranking and the context budgeter before active topics are truncated.\n"
        "- Pinned and protected sections (`priority >= 100`) are never evicted.\n"
        "- Zero third-party dependencies (Python 3.11+ stdlib only) with canonical SHA-256 / HMAC-SHA256 receipts.\n"
    )


def scaffold_decay(repo: Path) -> list[Path]:
    """Write ``contracts/rattle-decay.md``, ``rattle-decay/src/lib.rt``, and ``rattle-decay/README.md``."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-decay.md": rattle_decay_contract_text(),
        root / "rattle-decay" / "src" / "lib.rt": rattle_decay_rt_source(),
        root / "rattle-decay" / "README.md": rattle_decay_readme_text(),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def _check_decay_contract_guard(repo: Path | None) -> bool:
    if repo is not None:
        candidate = Path(repo).resolve()
        if (candidate / "contracts" / "rattle-decay.md").is_file():
            return check_rattle_contracts(candidate).passed
    package_root = Path(__file__).resolve().parent.parent
    if (package_root / "contracts" / "rattle-decay.md").is_file():
        return check_rattle_contracts(package_root).passed
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scaffold_decay(tmp_path)
        return check_rattle_contracts(tmp_path).passed


def demo_decay(repo: Path | None = None, *, signing_key: str | None = None) -> dict[str, Any]:
    """Run a deterministic 24-turn session proving Rattle Decay saves tokens without recall loss."""
    total_turns = 24
    half_life = DEFAULT_HALF_LIFE
    threshold = DEFAULT_EVICTION_THRESHOLD
    topics, probes = _demo_session_fixture()

    ledger = AttentionLedger(half_life=half_life, frequency_boost=DEFAULT_FREQUENCY_BOOST)
    index = RecallIndex()
    for topic in topics:
        index.add(topic["key"], topic["text"])
        for turn in topic["turns"]:
            ledger.touch(topic["key"], turn=turn, pinned=bool(topic["pinned"]))
    ledger.current_turn = total_turns
    index.build()

    naive_text = "\n\n".join(topic["text"] for topic in topics)
    naive_tokens = estimate_tokens(naive_text)

    max_tokens = naive_tokens + 200
    decayed_pack = pack_decayed_context(
        topics,
        attention_ledger=ledger,
        max_tokens=max_tokens,
        current_turn=total_turns,
        eviction_threshold=threshold,
    )
    decay_tokens = decayed_pack["tokens_after"]
    tokens_saved = max(0, naive_tokens - decay_tokens)
    token_savings_pct = round((tokens_saved / naive_tokens) * 100.0, 2) if naive_tokens > 0 else 0.0

    frequent_keys = [t["key"] for t in topics if t["kind"] == "frequent"]
    stale_keys = [t["key"] for t in topics if t["kind"] == "stale"]
    pinned_keys = [t["key"] for t in topics if t["kind"] == "pinned"]
    kept_set = set(decayed_pack["kept_topics"])
    evicted_set = set(decayed_pack["evicted_topics"])

    frequent_retained = sum(1 for k in frequent_keys if k in kept_set)
    stale_evicted = sum(1 for k in stale_keys if k in evicted_set)
    pinned_retained = sum(1 for k in pinned_keys if k in kept_set)

    naive_correct = 0
    decay_correct = 0
    recall_dropped_stale = 0
    decay_latencies: list[float] = []
    probe_results: list[dict[str, Any]] = []

    for query, expected_source in probes:
        naive_res = index.query(query, top_k=3)
        decay_res = index.query(
            query,
            top_k=3,
            attention_ledger=ledger,
            current_turn=total_turns,
            decay_threshold=threshold,
        )
        naive_top = naive_res["hits"][0]["source"] if naive_res["hits"] else None
        decay_top = decay_res["hits"][0]["source"] if decay_res["hits"] else None
        if naive_top == expected_source:
            naive_correct += 1
        if decay_top == expected_source:
            decay_correct += 1
        recall_dropped_stale += int(decay_res.get("dropped_stale", 0))
        decay_latencies.append(float(decay_res["latency_ms"]))
        probe_results.append(
            {
                "query": query,
                "expected": expected_source,
                "naive_top": naive_top,
                "decay_top": decay_top,
                "dropped_stale": int(decay_res.get("dropped_stale", 0)),
                "decay_latency_ms": decay_res["latency_ms"],
            }
        )

    probe_count = len(probes)
    naive_recall_accuracy = round(naive_correct / probe_count, 4) if probe_count else 0.0
    decay_recall_accuracy = round(decay_correct / probe_count, 4) if probe_count else 0.0
    median_recall_latency_ms = round(statistics.median(decay_latencies), 3) if decay_latencies else 0.0

    receipt_payload = {
        "turns": total_turns,
        "half_life": half_life,
        "eviction_threshold": threshold,
        "naive_tokens": naive_tokens,
        "decay_tokens": decay_tokens,
        "tokens_saved": tokens_saved,
        "token_savings_pct": token_savings_pct,
        "naive_recall_accuracy": naive_recall_accuracy,
        "decay_recall_accuracy": decay_recall_accuracy,
        "frequent_retained": frequent_retained,
        "frequent_total": len(frequent_keys),
        "stale_evicted": stale_evicted,
        "stale_total": len(stale_keys),
        "pinned_retained": pinned_retained,
        "recall_dropped_stale": recall_dropped_stale,
        "median_recall_latency_ms": median_recall_latency_ms,
    }
    receipt = build_decay_receipt(receipt_payload, key=signing_key)
    receipt_verified, _ = verify_decay_receipt(receipt, key=signing_key)

    tampered = copy.deepcopy(receipt)
    tampered["payload"]["decay_tokens"] = 0
    tamper_ok, _ = verify_decay_receipt(tampered, key=signing_key)
    tamper_detected = not tamper_ok

    contract_guard_passed = _check_decay_contract_guard(repo)
    win = (
        decay_is_win(
            naive_tokens=naive_tokens,
            decay_tokens=decay_tokens,
            naive_accuracy_bps=int(round(naive_recall_accuracy * 10000)),
            decay_accuracy_bps=int(round(decay_recall_accuracy * 10000)),
            frequent_retained=frequent_retained,
            frequent_total=len(frequent_keys),
            stale_evicted=stale_evicted,
            receipt_verified=receipt_verified,
            tamper_detected=tamper_detected,
        )
        and contract_guard_passed
        and pinned_retained == len(pinned_keys)
    )

    return {
        "lane": "rattle-decay",
        **receipt_payload,
        "kept_topics": decayed_pack["kept_topics"],
        "evicted_topics": decayed_pack["evicted_topics"],
        "probes": probe_results,
        "receipt": receipt,
        "receipt_verified": receipt_verified,
        "tamper_detected": tamper_detected,
        "contract_guard_passed": contract_guard_passed,
        "verdict": "win" if win else "rejected",
    }


# ---------------------------------------------------------------------------
# Fine features (audit D15/D16): entity extraction + engine wiring helpers.
# Clean-room stdlib implementation; no upstream Caudal code copied.
# ---------------------------------------------------------------------------

_ENTITY_PATH_RE = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,10}|[\w.-]+\.(?:py|rs|go|js|ts|tsx|jsx|md|toml|json|ya?ml|rt|sh|html|css))(?![\w/-])"
)
_ENTITY_FLAG_RE = re.compile(r"(?<![\w-])(--[a-z][a-z0-9]*(?:-[a-z0-9]+)*)")
_ENTITY_CODE_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)+-\d+|[A-Z]{2,}-\d+)\b")
_ENTITY_BACKTICK_RE = re.compile(r"`([A-Za-z_][\w.]*(?:\(\))?)`")
_ENTITY_CAMEL_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")
_ENTITY_SNAKE_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+){1,})\b")
_ENTITY_STOPWORDS = frozenset({
    "snake_case", "camel_case", "hello_world", "foo_bar", "test_case",
})
_ENTITY_KIND_WEIGHT = {"path": 1.2, "code": 1.1, "symbol": 1.0, "flag": 0.8}


def extract_entities(
    text: str,
    *,
    max_entities: int = 32,
    include_kinds: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract deterministic attention entities from a message or diff (D15).

    Returns ``[{key, kind, name, count, weight}]`` sorted by ``(-count, key)``
    where ``key`` is namespaced (``path:...``/``symbol:...``/``flag:...``/
    ``code:...``) so it can be touched directly in an :class:`AttentionLedger`.
    Pure regex over the text; no model call, no network.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if max_entities < 1:
        raise ValueError("max_entities must be >= 1")
    allowed = None if include_kinds is None else {str(k) for k in include_kinds}
    counts: dict[tuple[str, str], int] = {}

    def _add(kind: str, name: str) -> None:
        name = name.strip().strip(".,;:()[]{}<>\"'")
        if not name or name.lower() in _ENTITY_STOPWORDS:
            return
        if allowed is not None and kind not in allowed:
            return
        counts[(kind, name)] = counts.get((kind, name), 0) + 1

    # Paths first so their segments are not double-counted as symbols.
    masked = list(text)
    for m in _ENTITY_PATH_RE.finditer(text):
        _add("path", m.group(1))
        for i in range(m.start(1), m.end(1)):
            masked[i] = " "
    rest = "".join(masked)
    for m in _ENTITY_FLAG_RE.finditer(rest):
        _add("flag", m.group(1))
    for m in _ENTITY_CODE_RE.finditer(rest):
        _add("code", m.group(1))
    for m in _ENTITY_BACKTICK_RE.finditer(rest):
        _add("symbol", m.group(1).removesuffix("()"))
    for m in _ENTITY_CAMEL_RE.finditer(rest):
        _add("symbol", m.group(1))
    for m in _ENTITY_SNAKE_RE.finditer(rest):
        _add("symbol", m.group(1))

    entities = [
        {
            "key": f"{kind}:{name}",
            "kind": kind,
            "name": name,
            "count": count,
            "weight": _ENTITY_KIND_WEIGHT.get(kind, 1.0),
        }
        for (kind, name), count in counts.items()
    ]
    entities.sort(key=lambda e: (-e["count"], e["key"]))
    return entities[:max_entities]


def ingest_text_into_ledger(
    ledger: AttentionLedger,
    text: str,
    *,
    turn: int | None = None,
    now_ts: float | None = None,
    link_cooccurring: bool = True,
    max_entities: int = 24,
    link_weight: float = 0.3,
) -> dict[str, Any]:
    """Engine wiring helper (D15/D16): touch entities found in ``text``.

    Co-occurring entities are linked (bounded pairwise, consecutive in rank
    order) so spreading activation in :meth:`AttentionLedger.touch` keeps
    related topics warm together. Returns a JSON-safe summary; the caller
    (engine/loops/trace) decides when to persist the ledger.
    """
    entities = extract_entities(text, max_entities=max_entities)
    touched: list[str] = []
    for ent in entities:
        ledger.touch(
            ent["key"], turn=turn, weight=ent["weight"], now_ts=now_ts,
            propagate=False,
        )
        touched.append(ent["key"])
    links_created = 0
    if link_cooccurring:
        for a, b in zip(touched, touched[1:]):
            if b not in ledger.links.get(a, {}):
                links_created += 1
            ledger.link(a, b, weight=link_weight, now_ts=now_ts)
    return {
        "entities": entities,
        "touched": touched,
        "links_created": links_created,
        "current_turn": ledger.current_turn,
        "ledger_size": len(ledger),
    }


def plan_context_refresh(
    ledger: AttentionLedger,
    *,
    threshold: float = DEFAULT_EVICTION_THRESHOLD,
    top_k: int = 20,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Pure (non-mutating) refresh plan for engine/context wiring (D16).

    Classifies every tracked key as keep / evict-candidate / pinned and emits
    ordered ``refresh_actions`` so an orchestrator can apply eviction or
    re-packing explicitly instead of the ledger silently mutating context.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    ranked = ledger.rank_keys(threshold=threshold, now_ts=now_ts)
    keep = [r for r in ranked if not r["stale"]][:top_k]
    overflow = [r for r in ranked if not r["stale"]][top_k:]
    evict = [r for r in ranked if r["stale"]]
    actions: list[dict[str, Any]] = []
    for r in keep:
        actions.append({"action": "keep", "key": r["key"], "score": r["score"]})
    for r in overflow:
        actions.append({"action": "demote_over_budget", "key": r["key"], "score": r["score"]})
    for r in evict:
        actions.append({"action": "evict_stale", "key": r["key"], "score": r["score"]})
    return {
        "threshold": threshold,
        "top_k": top_k,
        "keep_keys": [r["key"] for r in keep],
        "demote_keys": [r["key"] for r in overflow],
        "evict_candidate_keys": [r["key"] for r in evict],
        "pinned_keys": [r["key"] for r in ranked if r["pinned"]],
        "refresh_actions": actions,
        "total_entries": len(ranked),
    }
