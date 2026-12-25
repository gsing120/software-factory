"""Ids and secrets that are checked when they are built, not when they are misused."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import hmac
import os
import re
import types
import typing
from collections.abc import Mapping
from typing import ClassVar, Self, TypeAlias, TypeVar

from .findings import Finding


class Brand(str):
    """A ``str`` that proves it matched its pattern. JSON and comparisons are unchanged."""

    __slots__ = ()
    _pattern: ClassVar[re.Pattern[str]]

    def __new__(cls, value: str) -> Self:
        if type(value) is cls:
            return value
        if not isinstance(value, str) or not cls._pattern.fullmatch(value):
            raise ValueError(
                f"{cls.__name__}: invalid value {value!r}; expected /{cls._pattern.pattern}/; "
                f"build ids with {cls.__name__}(...) where data enters"
            )
        return str.__new__(cls, value)


class IntBrand(int):
    """An ``int`` with a range. ``bool`` is refused."""

    __slots__ = ()
    _lo: ClassVar[int]
    _hi: ClassVar[int | None]

    def __new__(cls, value: int) -> Self:
        if type(value) is cls:
            return value
        in_range = (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= cls._lo
            and (cls._hi is None or value <= cls._hi)
        )
        if not in_range:
            top = "" if cls._hi is None else f" and <= {cls._hi}"
            raise ValueError(f"{cls.__name__}: invalid value {value!r}; expected an int >= {cls._lo}{top}")
        return int.__new__(cls, value)


class Sha256Hex(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[0-9a-f]{64}")


class GitSha(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[0-9a-f]{40}")


class RuleId(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)+")


class OrderId(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class RunId(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class LessonId(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class ModelId(Brand):
    __slots__ = ()
    _pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")


class RepoRelPath(Brand):
    """A path inside the repository: relative, forward slashes, no ``..`` segment."""

    __slots__ = ()
    _pattern = re.compile(r"(?!/)(?!(?:.*/)?\.\.(?:/|$))[^\\\x00]+")


class Bps(IntBrand):
    __slots__ = ()
    _lo = 0
    _hi = 10000


class TokenCount(IntBrand):
    __slots__ = ()
    _lo = 0
    _hi = None


class HmacKey:
    """A signing key. Printing, formatting and pickling never expose it."""

    __slots__ = ("_raw",)

    def __init__(self, raw: bytes | str) -> None:
        data = raw.encode("utf-8", "surrogateescape") if isinstance(raw, str) else raw
        if not isinstance(data, bytes) or not data:
            raise ValueError("HmacKey: expected a non-empty str or bytes")
        self._raw = data

    @classmethod
    def from_env(cls, name: str = "SF_RECEIPT_KEY") -> HmacKey | None:
        value = os.environ.get(name, "")
        return cls(value) if value else None

    def reveal(self) -> bytes:
        return self._raw

    def sign(self, data: bytes) -> str:
        """HMAC-SHA256 of ``data`` as hex, without the key leaving this object."""
        return hmac.new(self._raw, data, hashlib.sha256).hexdigest()

    def __repr__(self) -> str:
        return f"HmacKey(<redacted, {len(self._raw)} bytes>)"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HmacKey):
            return NotImplemented
        return hmac.compare_digest(self._raw, other._raw)

    def __hash__(self) -> int:
        return hash(HmacKey)

    def __reduce__(self) -> typing.NoReturn:
        raise TypeError("HmacKey cannot be pickled or copied")


def key_text(key: HmacKey | str | None) -> str:
    """The one place a wrapped key is opened, for functions that still take ``str``."""
    if isinstance(key, HmacKey):
        return key.reveal().decode("utf-8", "surrogateescape")
    return key or ""


_CHECKABLE = (Brand, IntBrand, HmacKey)
_C = TypeVar("_C", bound=type)


def _branded(hint: type | types.UnionType | None) -> tuple[type, bool] | None:
    """``(brand, optional)`` when an annotation names exactly one checkable type."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = typing.get_args(hint)
        rest = [a for a in args if a is not type(None)]
        found = _branded(rest[0]) if len(rest) == 1 else None
        return (found[0], len(rest) != len(args)) if found else None
    if isinstance(hint, type) and issubclass(hint, _CHECKABLE):
        return hint, False
    return None


def checked(cls: _C) -> _C:
    """Reject wrong id types at construction by wrapping ``__init__``."""
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)] if dataclasses.is_dataclass(cls) else list(hints)
    wanted = {name: found for name in names if (found := _branded(hints.get(name)))}
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, *args: str, **kwargs: str) -> None:
        original(self, *args, **kwargs)
        for name, (brand, optional) in wanted.items():
            value = getattr(self, name)
            if type(value) is brand or (optional and value is None):
                continue
            shown = "" if brand is HmacKey else f" {value!r}"
            raise TypeError(f"{cls.__name__}.{name}: expected {brand.__name__}, got {type(value).__name__}{shown}")

    cls.__init__ = __init__
    return cls


Sample: TypeAlias = "str | int | bytes"


@dataclasses.dataclass(frozen=True, slots=True)
class BrandSpec:
    """A type plus the samples that prove it still rejects things."""

    name: str
    cls: type
    good: tuple[Sample, ...]
    bad: tuple[Sample, ...]


def _spec(cls: type, good: tuple[Sample, ...], bad: tuple[Sample, ...]) -> BrandSpec:
    return BrandSpec(cls.__name__, cls, good, bad)


REGISTRY: Mapping[str, BrandSpec] = types.MappingProxyType({
    spec.name: spec
    for spec in (
        _spec(Sha256Hex, ("a" * 64,), ("a" * 63, "A" * 64)),
        _spec(GitSha, ("0" * 40,), ("0" * 39, "main")),
        _spec(RuleId, ("PY-SILENT-EXCEPT",), ("lower-case", "NODASH")),
        _spec(OrderId, ("wo-1",), ("", "../x")),
        _spec(RunId, ("run-20261225",), ("", "a b")),
        _spec(LessonId, ("L-001",), ("", "-lead")),
        _spec(ModelId, ("claude-opus-5-6",), ("", "a b")),
        _spec(RepoRelPath, ("src/a.py",), ("/etc/passwd", "../x")),
        _spec(Bps, (0, 10000), (-1, 10001)),
        _spec(TokenCount, (0,), (-1, True)),
        _spec(HmacKey, ("k",), ("", b"")),
    )
})


def _accepts(cls: type, value: Sample) -> bool:
    try:
        cls(value)
    except (ValueError, TypeError):
        return False
    return True


def self_probe(registry: Mapping[str, BrandSpec] | None = None) -> list[Finding]:
    """Run every type against its own samples; a type that stopped rejecting is a finding."""
    findings: list[Finding] = []

    def report(name: str, what: str) -> None:
        findings.append(Finding(
            rule_id="SF-TYPE-PROBE",
            path="software_factory/ids.py",
            line=1,
            what=what,
            why="a type that accepts bad input gives no protection",
            fix=f"restore the pattern or samples of `{name}` in `software_factory/ids.py`",
        ))

    for name, spec in (REGISTRY if registry is None else registry).items():
        if len(spec.bad) < 2 or not spec.good:
            report(name, f"{name} needs at least one good and two bad samples")
        for value in spec.good:
            if not _accepts(spec.cls, value):
                report(name, f"{name} rejected good sample {value!r}")
        for value in spec.bad:
            if _accepts(spec.cls, value):
                report(name, f"{name} accepted bad sample {value!r}")
    return findings
