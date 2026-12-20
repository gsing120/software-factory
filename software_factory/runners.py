"""Agent runner adapters: Antigravity CLI (``agy``), generic shell CLI, and MockRunner."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import ModelProfile
from .context import estimate_tokens
from .models import TokenUsage
from .router import estimate_cost_usd


@dataclass
class RunnerResult:
    ok: bool
    output_text: str
    parsed_json: dict[str, Any] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    exit_code: int = 0
    duration_s: float = 0.0
    raw_stderr: str = ""


class AgentRunner(Protocol):
    def run(
        self,
        prompt: str,
        workdir: Path,
        profile: ModelProfile,
        json_schema: dict[str, Any] | None = None,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunnerResult: ...


def resolve_agy_bin(configured: str = "") -> str | None:
    """Locate ``agy`` binary without hardcoding user-specific directories."""
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(configured)
        if found:
            return found
    found = shutil.which("agy")
    if found:
        return found
    home_local = Path.home() / ".local" / "bin" / "agy"
    if home_local.is_file() and os.access(home_local, os.X_OK):
        return str(home_local)
    return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Try fenced JSON block or first {...} span
    if "```" in stripped:
        parts = stripped.split("```")
        for chunk in parts[1::2]:
            chunk = chunk.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            try:
                obj = json.loads(chunk)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_agy_output(stdout: str, prompt: str, profile: ModelProfile) -> tuple[str, dict[str, Any] | None, TokenUsage]:
    """Parse ``agy --output-format json`` envelope with safe plain-text fallback."""
    envelope = _extract_json_object(stdout)
    output_text = stdout.strip()
    parsed_payload: dict[str, Any] | None = None

    in_tok = 0
    out_tok = 0
    cache_tok = 0

    if envelope is not None:
        # Antigravity envelopes may wrap result/response/text + usage metadata
        if any(k in envelope for k in ("result", "response", "text", "usage")):
            raw_result = envelope.get("result")
            if raw_result is None:
                raw_result = envelope.get("response", envelope.get("text", ""))
            if isinstance(raw_result, dict):
                parsed_payload = raw_result
                output_text = json.dumps(raw_result)
            elif isinstance(raw_result, str):
                output_text = raw_result
                parsed_payload = _extract_json_object(raw_result)
            usage_obj = envelope.get("usage") or {}
            if isinstance(usage_obj, dict):
                in_tok = int(usage_obj.get("input_tokens", envelope.get("input_tokens", 0)) or 0)
                out_tok = int(usage_obj.get("output_tokens", envelope.get("output_tokens", 0)) or 0)
                cache_tok = int(usage_obj.get("cache_read_tokens", envelope.get("cache_read_tokens", 0)) or 0)
        else:
            parsed_payload = envelope
            output_text = json.dumps(envelope)

    if in_tok == 0 and out_tok == 0:
        in_tok = estimate_tokens(prompt)
        out_tok = estimate_tokens(output_text)

    usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, cache_read_tokens=cache_tok)
    usage.cost_usd = estimate_cost_usd(usage, profile)
    return output_text, parsed_payload, usage


class AgyRunner:
    """Runs Antigravity CLI (``agy``) non-interactively with explicit model & effort."""

    def __init__(self, agy_bin: str = "") -> None:
        self.agy_bin = agy_bin

    def build_command(
        self,
        executable: str,
        profile: ModelProfile,
        timeout_s: int,
        schema_path: Path | None = None,
    ) -> list[str]:
        cmd = [
            executable,
            "--print",
            "--model",
            profile.model_id,
            "--effort",
            profile.effort,
            "--mode",
            "auto",
            "--output-format",
            "json",
            "--dangerously-skip-permissions",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        if schema_path is not None:
            cmd.extend(["--json-schema", str(schema_path)])
        return cmd

    def run(
        self,
        prompt: str,
        workdir: Path,
        profile: ModelProfile,
        json_schema: dict[str, Any] | None = None,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunnerResult:
        executable = resolve_agy_bin(self.agy_bin)
        if not executable:
            return RunnerResult(
                ok=False,
                output_text="",
                exit_code=127,
                raw_stderr="agy binary not found on PATH or ~/.local/bin/agy",
            )

        schema_file: Path | None = None
        start = time.monotonic()
        try:
            if json_schema is not None:
                fd, raw_path = tempfile.mkstemp(prefix="sf-schema-", suffix=".json")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(json_schema, fh)
                schema_file = Path(raw_path)

            cmd = self.build_command(executable, profile, timeout_s, schema_path=schema_file)
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s + 15,
                env=env,
            )
            duration = time.monotonic() - start
            output_text, parsed, usage = parse_agy_output(proc.stdout, prompt, profile)
            return RunnerResult(
                ok=proc.returncode == 0,
                output_text=output_text,
                parsed_json=parsed,
                usage=usage,
                exit_code=proc.returncode,
                duration_s=duration,
                raw_stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return RunnerResult(
                ok=False,
                output_text="",
                exit_code=124,
                duration_s=time.monotonic() - start,
                raw_stderr=f"agy timed out after {timeout_s}s",
            )
        finally:
            if schema_file and schema_file.exists():
                schema_file.unlink(missing_ok=True)


class CommandRunner:
    """Generic CLI adapter accepting ``{model}``, ``{effort}``, ``{workdir}`` placeholders."""

    def __init__(self, template: str) -> None:
        if not template.strip():
            raise ValueError("CommandRunner requires a non-empty command template")
        self.template = template

    def run(
        self,
        prompt: str,
        workdir: Path,
        profile: ModelProfile,
        json_schema: dict[str, Any] | None = None,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunnerResult:
        formatted = self.template.format(
            model=profile.model_id,
            effort=profile.effort,
            workdir=str(workdir),
        )
        cmd = shlex.split(formatted)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
            duration = time.monotonic() - start
            parsed = _extract_json_object(proc.stdout)
            usage = TokenUsage(
                input_tokens=estimate_tokens(prompt),
                output_tokens=estimate_tokens(proc.stdout),
            )
            usage.cost_usd = estimate_cost_usd(usage, profile)
            return RunnerResult(
                ok=proc.returncode == 0,
                output_text=proc.stdout.strip(),
                parsed_json=parsed,
                usage=usage,
                exit_code=proc.returncode,
                duration_s=duration,
                raw_stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return RunnerResult(
                ok=False,
                output_text="",
                exit_code=124,
                duration_s=time.monotonic() - start,
                raw_stderr=f"command timed out after {timeout_s}s",
            )


class MockRunner:
    """Deterministic scriptable runner for offline tests and ``sf demo``."""

    def __init__(
        self,
        plan_orders: list[dict[str, Any]] | None = None,
        coder_handler: Callable[[dict[str, Any], Path, ModelProfile, str], tuple[bool, str]] | None = None,
        review_handler: Callable[[dict[str, Any], ModelProfile, str], dict[str, Any]] | None = None,
        fixed_usage: tuple[int, int, int] | None = None,
    ) -> None:
        self.plan_orders = plan_orders or []
        self.coder_handler = coder_handler
        self.review_handler = review_handler
        self.fixed_usage = fixed_usage
        self.calls: list[dict[str, Any]] = []

    def _usage(self, prompt: str, output: str, profile: ModelProfile) -> TokenUsage:
        if self.fixed_usage is not None:
            in_t, out_t, cache_t = self.fixed_usage
        else:
            in_t = estimate_tokens(prompt)
            out_t = max(25, estimate_tokens(output))
            cache_t = 0
        usage = TokenUsage(input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cache_t)
        usage.cost_usd = estimate_cost_usd(usage, profile)
        return usage

    def run(
        self,
        prompt: str,
        workdir: Path,
        profile: ModelProfile,
        json_schema: dict[str, Any] | None = None,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunnerResult:
        meta = dict(metadata or {})
        role = meta.get("role", "coder")
        self.calls.append(
            {
                "role": role,
                "model_id": profile.model_id,
                "effort": profile.effort,
                "tier": profile.tier,
                "order_id": meta.get("order_id", ""),
                "attempt": meta.get("attempt", 0),
                "prompt": prompt,
                "env": dict(env) if env is not None else {},
            }
        )

        if role == "planner":
            payload = {"orders": list(self.plan_orders)}
            text = json.dumps(payload)
            return RunnerResult(ok=True, output_text=text, parsed_json=payload, usage=self._usage(prompt, text, profile))

        if role == "reviewer":
            if self.review_handler is not None:
                verdict = self.review_handler(meta, profile, prompt)
            else:
                verdict = {
                    "decision": "approve",
                    "summary": "Cold review passed: diff matches spec and deterministic gates.",
                    "findings": [],
                }
            text = json.dumps(verdict)
            return RunnerResult(ok=True, output_text=text, parsed_json=verdict, usage=self._usage(prompt, text, profile))

        # coder
        if self.coder_handler is not None:
            ok, text = self.coder_handler(meta, Path(workdir), profile, prompt)
        else:
            ok, text = True, "mock edit complete"
        return RunnerResult(ok=ok, output_text=text, usage=self._usage(prompt, text, profile))
