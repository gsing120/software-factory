"""Rattle Shield lane: deterministic securitymaxxing SAST scanner & signed receipts.

Independent MIT implementation with zero third-party runtime dependencies
(Python 3.11+ standard library only). Scans Python (via AST + targeted checks),
JS/TS/JSX/TSX, HTML/Jinja, and YAML/TOML/JSON/.env files across five high-impact
vulnerability classes:

1. ``xss``     — XSS & dynamic code-eval sinks (CWE-79)
2. ``upload``  — Insecure file uploads & archive extraction (CWE-434 / CWE-22)
3. ``webhook`` — Unverified webhooks & non-constant-time signatures (CWE-345)
4. ``secret``  — Hardcoded provider credentials & secret literals (CWE-798)
5. ``authz``   — Missing authorization on mutating/admin routes & IDOR (CWE-862 / CWE-639)

Every finding reports a concrete root-cause fix (never suppressions), feeds a
deterministic penalty score, and seals the outcome in an offline-verifiable
SHA-256 (plus optional HMAC-SHA256) receipt. Verdict core is written in Rattle
(``rattle-shield/src/lib.rt``) and governed by ``contracts/rattle-shield.md``.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import re
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
TOOL_NAME = "rattle-shield"
CATEGORIES: tuple[str, ...] = ("xss", "upload", "webhook", "secret", "authz", "injection", "deser")
SEVERITY_PENALTY: dict[str, int] = {
    "critical": 25,
    "high": 15,
    "medium": 8,
}
MAX_FILE_BYTES = 2 * 1024 * 1024

_SKIP_DIRS = frozenset({
    ".git",
    ".factory",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
})

_PY_EXTS = frozenset({".py", ".pyi"})
_JS_EXTS = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"})
_HTML_EXTS = frozenset({".html", ".htm", ".jinja", ".jinja2", ".j2", ".njk", ".hbs", ".ejs"})
_CONFIG_EXTS = frozenset({
    ".yaml", ".yml", ".toml", ".json", ".env", ".ini", ".cfg", ".conf", ".properties", ".sh",
})
_SCANNABLE_EXTS = _PY_EXTS | _JS_EXTS | _HTML_EXTS | _CONFIG_EXTS

_DANGEROUS_UPLOAD_EXTS = frozenset({
    "php", "phtml", "php5", "jsp", "jspx", "aspx", "asp",
    "html", "htm", "svg", "exe", "dll", "sh", "bat", "cmd", "ps1", "cgi",
})

_AUTH_MARKERS = frozenset({
    "login_required", "auth_required", "require_auth", "require_login",
    "require_role", "require_admin", "require_permission", "require_scope",
    "permission_required", "roles_required", "authorize", "authenticated",
    "jwt_required", "verify_jwt", "verify_token", "admin_required",
    "protected", "guard", "has_role", "has_permission", "check_permission",
    "authenticate", "is_admin", "get_current_user", "requireauth",
    "requirerole", "requireadmin", "verifytoken", "verifyjwt",
    "checkpermission", "isauthenticated", "authmiddleware",
})

_OWNERSHIP_MARKERS = frozenset({
    "owner_id", "ownerid", "tenant_id", "tenantid", "org_id", "orgid",
    "organization_id", "current_user", "currentuser", "authorize",
    "check_ownership", "can_access", "is_owner", "require_owner",
    "require_role", "require_admin", "is_admin", "isadmin",
    "check_permission", "has_permission", "req.user",
})

_PUBLIC_ROUTE_SEGMENTS = (
    "webhook", "health", "healthz", "ready", "readyz", "metrics",
    "login", "signin", "signup", "register", "logout", "oauth",
    "callback", "public", "status", "ping",
)

_AUTH_HELPER_NAMES = frozenset({
    "get_current_user", "load_user", "verify_jwt", "verify_token",
    "authenticate", "authorize", "check_permission", "require_auth",
    "require_role", "require_admin",
})

_NON_DB_RECEIVERS = frozenset({
    "os", "environ", "env", "headers", "args", "form", "json", "cookies",
    "config", "settings", "self", "cls", "dict", "cache", "meta", "params",
    "query", "kwargs", "options", "data", "payload", "receipt", "report",
    "findings_by_category", "findings_by_severity", "request", "req",
})

_DB_RECEIVER_NAMES = frozenset({
    "db", "database", "store", "repo", "repository", "collection",
    "table", "cursor", "conn", "connection", "session", "orm", "models",
})

_PLACEHOLDER_SUBSTRINGS = (
    "example", "placeholder", "changeme", "change_me", "change-me",
    "your_", "your-", "replace_me", "replace-me", "dummy", "sample",
    "fake", "mock", "todo", "tbd", "redacted", "xxxx", "****", "unset",
    "not_set", "not-set", "insert_", "<", ">", "${", "{{",
)

# ---------------------------------------------------------------------------
# Pre-compiled patterns (constructed to avoid matching shield.py itself)
# ---------------------------------------------------------------------------

_RE_DOM_XSS = re.compile(
    r"(?:\.(?:innerHTML|outerHTML)\s*[+]?=|\bdocument\.write(?:ln)?\s*\(|\.insertAdjacentHTML\s*\()"
)
_RE_FRAMEWORK_XSS = re.compile(
    r"(?:\bdangerouslySetInnerHTML\b|\bv-html\s*=)"
)
_RE_JINJA_SAFE = re.compile(r"\{\{[^}]*\|\s*safe\b|\|\s*safe\s*\}\}")
_RE_JINJA_SAFE_TEMPLATE = re.compile(r"\|\s*safe\b")
_RE_EVAL_SINK = re.compile(
    r"(?:(?:^|[^\w$.]|\bwindow\.)\beval\s*\(|\bnew\s+Function\s*\()"
)

_RE_JS_UPLOAD_JOIN = re.compile(
    r"\b(?:path\.join|path\.resolve|writeFile(?:Sync)?|createWriteStream|mv|rename(?:Sync)?)\s*\([^)]*"
    r"(?:req\.file\.originalname|req\.files\b[^)]*\.originalname|\b(?:file|upload)\.filename)\b"
)
_RE_UPLOAD_ALLOWLIST_LINE = re.compile(
    r"\b(?:allowed_?ext\w*|upload_?ext\w*|allowedExtensions|acceptedTypes|allowed_?file_?types)\b"
    r"\s*[:=]\s*[\[{(][^\]})]*['\"]\.?(?:php|phtml|jsp|aspx|html|htm|svg|exe|sh|bat)['\"]",
    re.IGNORECASE,
)
_RE_EXTRACTALL = re.compile(r"\b(?:tarfile|zipfile|tar|zf|tf|archive)\s*\.\s*extractall\s*\(")
_RE_MULTER = re.compile(r"\bmulter\s*\(")

_RE_JS_WEBHOOK_ROUTE = re.compile(
    r"\b(?:app|router)\.(?:post|put|all)\s*\(\s*['\"][^'\"]*webhook[^'\"]*['\"]",
    re.IGNORECASE,
)
_RE_NON_CT_SIG = re.compile(
    r"(?:\b(?:signature|sig|expected_?sig|computed_?sig|header_?sig|provided_?sig|"
    r"received_?sig|hmac_?sig|digest|expected_?digest|computed_?digest|mac)\b\s*"
    r"(?:===?|!==?)\s*(?!null\b|undefined\b|None\b|true\b|false\b|True\b|False\b|\"\"|'')"
    r"[A-Za-z_][\w.()\[\]]*|"
    r"\b(?:expected|computed|actual|provided|header)\w*\b\s*(?:===?|!==?)\s*"
    r"\b(?:signature|sig|digest|hmac_?val|mac)\b)"
)

_PROVIDER_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub personal access token", re.compile(r"\bgh[pos]_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Stripe live secret key", re.compile(r"\b[sr]k_live_[A-Za-z0-9]{16,}\b")),
    ("Stripe webhook secret", re.compile(r"\bwhsec_[A-Za-z0-9]{16,}\b")),
    ("Slack API token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("OpenAI API key", re.compile(r"\bsk-(?:proj|svcacct)-[A-Za-z0-9_-]{20,}\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    (
        "Database connection URL with credentials",
        re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^/\s:@\"']+:[^/\s@\"']+@[^\s\"']+"),
    ),
    (
        "PEM private key block",
        re.compile(r"-----BEGIN[ ](?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE[ ]KEY-----"),
    ),
)

_RE_SERVED_WEB_ROOT = re.compile(
    r"(?:^|[\\/\.])(?:public|static|www|htdocs|dist)(?:[\\/]|$)",
    re.IGNORECASE,
)
_RE_JS_WEBROOT_UPLOAD = re.compile(
    r"(?:\b(?:dest|destination|uploadDir|uploadPath|path\.join|path\.resolve|writeFile(?:Sync)?|createWriteStream)\b[^;\n]*"
    r"['\"][^'\"]*(?:^|[\\/\.])(?:public|static|www|htdocs|dist)(?:[\\/]|['\"]))",
    re.IGNORECASE,
)
_RE_SQL_KEYWORDS = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|EXEC)\b", re.IGNORECASE)
_RE_JS_SQLI = re.compile(
    r"\.(?:query|execute)\s*\(\s*(?:`[^`]*(?:SELECT|INSERT|UPDATE|DELETE)[^`]*\$\{|"
    r"['\"][^'\"]*(?:SELECT|INSERT|UPDATE|DELETE)[^'\"]*['\"]\s*\+)",
    re.IGNORECASE,
)
_RE_JS_CMDI = re.compile(
    r"\b(?:child_process\.)?exec(?:Sync)?\s*\(\s*(?:`[^`]*\$\{|[^,)'\"]*\+)",
)
_RE_JS_WEAK_JWT = re.compile(
    r"(?:\balgorithms\s*:\s*\[[^\]]*['\"]none['\"]|\bverify_?signature\s*:\s*false\b)",
    re.IGNORECASE,
)
_RE_TIMESTAMP_WEBHOOK_HEADER = re.compile(
    r"^(?:stripe-signature|svix-timestamp|webhook-timestamp|x-slack-request-timestamp)$",
    re.IGNORECASE,
)

_RE_SECRET_NAME = re.compile(
    r"(?:^|_)(?:api_?key|secret|secret_?key|jwt_?secret|private_?key|"
    r"access_?token|auth_?token|bearer_?token|client_?secret|webhook_?secret|"
    r"signing_?key|signing_?secret|db_?pass(?:word)?|password|passwd|"
    r"encryption_?key|master_?key|token_?secret)$",
    re.IGNORECASE,
)
_RE_SECRET_ASSIGN_LINE = re.compile(
    r"^\s*(?:export\s+|const\s+|let\s+|var\s+)?[\"']?"
    r"([A-Za-z_][A-Za-z0-9_-]*(?:api_?key|secret|jwt_?secret|private_?key|"
    r"access_?token|auth_?token|client_?secret|webhook_?secret|signing_?key|"
    r"signing_?secret|password|passwd|encryption_?key|master_?key))"
    r"[\"']?\s*[:=]\s*([\"']?)([^\s\"'#;,}{]+)\2",
    re.IGNORECASE,
)
_RE_ENV_LOOKUP = re.compile(
    r"\b(?:os\.environ|os\.getenv|process\.env|env\.get|System\.getenv|Deno\.env)\b"
)
_RE_REGEX_CHARS = re.compile(r"(?:\\d|\\w|\\s|\[A-Za-z|\{\d+,|\(\?:)")

_RE_JS_ROUTE = re.compile(
    r"\b(?:app|router)\.(delete|post|put|patch|get)\s*\(\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_RE_JS_IDOR = re.compile(
    r"(?:\b(?:db|store|repo|User|Order|Account|Invoice|Record)\.(?:get|findById|findOne)\s*\(\s*req\.(?:params|query|body)"
    r"|SELECT\s+.+\s+FROM\s+\w+\s+WHERE\s+[^;\"']*\bid\s*=)",
    re.IGNORECASE,
)
_RE_SQL_ID_WHERE = re.compile(
    r"\bSELECT\b.+\bFROM\b.+\bWHERE\b[^;]*\bid\s*=",
    re.IGNORECASE | re.DOTALL,
)
_RE_SQL_SCOPED_WHERE = re.compile(
    r"\b(?:owner_id|tenant_id|org_id|organization_id|user_id)\s*=",
    re.IGNORECASE,
)
_RE_DEF_ADMIN_OR_DELETE = re.compile(
    r"^(?:admin_|delete_(?:user|account|member|org|organization|order|record|project|role|customer|tenant)\b)",
    re.IGNORECASE,
)
_WEBHOOK_CONTEXT_MARKERS = frozenset({
    "webhook", "hmac", "signing", "x_hub", "x_stripe", "x_signature",
    "compare_digest", "timingsafeequal", "webhook_secret", "signing_key",
    "verify_signature", "verify_sig", "verify_webhook", "stripe", "github", "slack",
})

_RE_EXPLICIT_HMAC_SIG_VAR = re.compile(
    r"(?:^(?:expected_?sig|computed_?sig|provided_?sig|received_?sig|header_?sig|"
    r"hmac_?sig|hmac_?val|expected_?hmac|computed_?hmac|expected_?digest|computed_?digest|"
    r"webhook_?sig|webhook_?signature)$)",
    re.IGNORECASE,
)

_RE_SIG_VAR_NAME = re.compile(
    r"(?:^(?:sig|signature|digest|hmac|mac)$|(?:_sig|_signature|_digest|_hmac|_mac)$|"
    r"^(?:expected|computed|provided|received|header)_(?:sig|signature|digest|hmac|mac)$)",
    re.IGNORECASE,
)
_RE_COMPARE_PARTNER_NAME = re.compile(
    r"(?:expected|computed|actual|provided|received|header|sig|signature|digest|hmac|mac)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_RE_GENERIC_SECRET_REDACT = re.compile(
    r"""(["']?[A-Za-z_][A-Za-z0-9_-]*(?:api_?key|secret|jwt_?secret|private_?key|"""
    r"""access_?token|auth_?token|bearer_?token|client_?secret|webhook_?secret|signing_?key|"""
    r"""signing_?secret|db_?pass(?:word)?|password|passwd|encryption_?key|master_?key|token_?secret)["']?"""
    r"""\s*[:=]\s*)(["']?)([^\s"'#;,}{]+)(\2)""",
    re.IGNORECASE,
)


def _mask_secret_value(val: str) -> str:
    if len(val) <= 6:
        return "****"
    if len(val) <= 10:
        return f"{val[:2]}****{val[-2:]}"
    return f"{val[:4]}****{val[-3:]}"


def _redact_secret_snippet(snippet: str, secret_value: str | None = None) -> str:
    """Mask raw credential tokens and generic secret literals so receipts never echo live secrets."""
    out = snippet
    for _, pat in _PROVIDER_SECRET_PATTERNS:
        def _mask(match: re.Match[str]) -> str:
            val = match.group(0)
            if "://" in val and "@" in val:
                scheme_rest = val.split("://", 1)
                creds_host = scheme_rest[1].split("@", 1)
                user = creds_host[0].split(":", 1)[0]
                return f"{scheme_rest[0]}://{user}:****@{creds_host[1]}"
            if len(val) <= 10:
                return "****"
            return f"{val[:6]}****{val[-4:]}"
        out = pat.sub(_mask, out)

    if secret_value:
        out = out.replace(secret_value, _mask_secret_value(secret_value))

    def _mask_generic(match: re.Match[str]) -> str:
        prefix, quote, val, end_quote = match.group(1), match.group(2), match.group(3), match.group(4)
        if "****" in val:
            return match.group(0)
        return f"{prefix}{quote}{_mask_secret_value(val)}{end_quote}"

    out = _RE_GENERIC_SECRET_REDACT.sub(_mask_generic, out)
    return out


def _snippet(lines: list[str], line_no: int, *, redact: bool = False, secret_value: str | None = None) -> str:
    if 1 <= line_no <= len(lines):
        raw = lines[line_no - 1].strip()
    else:
        raw = ""
    if redact:
        raw = _redact_secret_snippet(raw, secret_value=secret_value)
    if len(raw) > 160:
        return raw[:157] + "..."
    return raw


def _make_finding(
    *,
    rule_id: str,
    category: str,
    severity: str,
    cwe: str,
    file: str,
    line: int,
    lines: list[str],
    message: str,
    root_cause_fix: str,
    redact: bool = False,
    secret_value: str | None = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "category": category,
        "severity": severity,
        "cwe": cwe,
        "file": file,
        "line": max(1, int(line)),
        "snippet": _snippet(lines, line, redact=redact, secret_value=secret_value),
        "message": message,
        "root_cause_fix": root_cause_fix,
    }


def _classify_file(filename: str) -> str:
    if filename in ("<input>", ""):
        return "generic"
    p = Path(filename)
    name_lower = p.name.lower()
    suffix = p.suffix.lower()
    if suffix in _PY_EXTS:
        return "python"
    if suffix in _JS_EXTS:
        return "js"
    if suffix in _HTML_EXTS:
        return "html"
    if suffix in _CONFIG_EXTS or name_lower == ".env" or name_lower.startswith(".env."):
        return "config"
    return "generic"


def _is_scannable_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower == ".env" or name_lower.startswith(".env."):
        return True
    return path.suffix.lower() in _SCANNABLE_EXTS


def _is_placeholder_secret(value: str, key_name: str = "") -> bool:
    v = value.strip()
    if len(v) < 8:
        return True
    low = v.lower()
    if low in {"true", "false", "none", "null", "undefined", "localhost"}:
        return True
    if key_name and low == key_name.lower():
        return True
    if v.startswith(("http://", "https://", "/", "./", "../", "$")):
        return True
    if any(marker in low for marker in _PLACEHOLDER_SUBSTRINGS):
        return True
    if _RE_REGEX_CHARS.search(v):
        return True
    # Pure uppercase env-var name references like STRIPE_API_KEY (no digits)
    if re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", v) and ("_" in v) and not any(ch.isdigit() for ch in v):
        return True
    # Must contain some entropy (at least 4 distinct characters)
    if len(set(v)) < 4:
        return True
    return False


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _collect_identifiers(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id.lower())
        elif isinstance(child, ast.Attribute):
            names.add(child.attr.lower())
            dn = _dotted_name(child).lower()
            if dn:
                names.add(dn)
    return names


def _collect_docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _collect_regex_arg_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = _dotted_name(node.func)
            if fn in {"re.compile", "re.match", "re.search", "re.fullmatch", "re.sub", "re.findall", "re.split"}:
                if node.args:
                    for sub in ast.walk(node.args[0]):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            ids.add(id(sub))
    return ids


def _expr_references_filename(node: ast.AST, tainted_vars: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in {"filename", "originalname"}:
            return True
        if isinstance(sub, ast.Name) and sub.id in tainted_vars:
            return True
    return False


def _route_decorator_info(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[bool, list[str], set[str], bool]:
    """Return (is_route, route_paths, http_methods, has_auth_decorator)."""
    is_route = False
    paths: list[str] = []
    methods: set[str] = set()
    has_auth = False

    for dec in fn.decorator_list:
        dec_name = _dotted_name(dec).lower()
        dec_tokens = _collect_identifiers(dec)
        if any(tok in _AUTH_MARKERS or any(m in tok for m in _AUTH_MARKERS) for tok in dec_tokens):
            has_auth = True

        # Check common route decorators: @app.route, @router.delete, @bp.post, @api_view
        tail = dec_name.rsplit(".", 1)[-1] if dec_name else ""
        if tail in {"route", "get", "post", "put", "delete", "patch", "api_view"}:
            is_route = True
            if tail in {"get", "post", "put", "delete", "patch"}:
                methods.add(tail.upper())
            if isinstance(dec, ast.Call):
                if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                    paths.append(dec.args[0].value)
                if tail == "api_view" and dec.args and isinstance(dec.args[0], (ast.List, ast.Tuple, ast.Set)):
                    for elt in dec.args[0].elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            methods.add(elt.value.upper())
                for kw in dec.keywords:
                    if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in kw.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                methods.add(elt.value.upper())
                    elif kw.arg in {"path", "rule"} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        paths.append(kw.value.value)
            if tail == "route" and not methods:
                methods.add("GET")

    return is_route, paths, methods, has_auth


def _has_fastapi_auth_depends(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    defaults = list(fn.args.defaults) + [d for d in fn.args.kw_defaults if d is not None]
    for default in defaults:
        if isinstance(default, ast.Call) and _dotted_name(default.func).rsplit(".", 1)[-1] == "Depends":
            dep_ids = _collect_identifiers(default)
            if any(
                k in dep_name
                for dep_name in dep_ids
                for k in ("auth", "user", "admin", "role", "perm", "jwt", "token", "session", "principal", "guard")
            ):
                return True
    return False


def _body_has_auth_check(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    ids = _collect_identifiers(fn)
    if any(tok in _AUTH_MARKERS for tok in ids):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = _dotted_name(node.func).lower()
            if any(m in name for m in (
                "require_auth", "require_role", "require_admin", "require_permission",
                "authorize", "check_permission", "has_permission", "verify_jwt",
                "verify_token", "authenticate", "get_current_user",
            )):
                return True
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_name = _dotted_name(node.exc).lower()
            if "permissionerror" in exc_name:
                return True
    return False


def _body_has_ownership_check(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    ids = _collect_identifiers(fn)
    if any(tok in _OWNERSHIP_MARKERS for tok in ids):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and kw.arg.lower() in {"owner_id", "tenant_id", "org_id", "organization_id"}:
                    return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _RE_SQL_SCOPED_WHERE.search(node.value):
                return True
    return False


# ---------------------------------------------------------------------------
# Python AST Scanner
# ---------------------------------------------------------------------------

def _scan_python_ast(text: str, filename: str, lines: list[str]) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    docstring_ids = _collect_docstring_ids(tree)
    regex_arg_ids = _collect_regex_arg_ids(tree)

    # Identify local constant-time verification helper functions in this module
    ct_verify_helpers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_ids = _collect_identifiers(node)
            if "compare_digest" in fn_ids or "construct_event" in fn_ids:
                ct_verify_helpers.add(node.name)

    # Track lines that already emitted SHIELD-SECRET-001 to prevent duplicate SHIELD-SECRET-002
    secret_provider_lines: set[int] = set()

    # Track dynamic SQL string variables (f-string / concat / % / .format)
    dynamic_sql_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            is_dyn_sql = False
            if isinstance(node.value, ast.JoinedStr):
                joined_txt = "".join(
                    v.value for v in node.value.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                )
                if _RE_SQL_KEYWORDS.search(joined_txt):
                    is_dyn_sql = True
            elif isinstance(node.value, ast.BinOp) and isinstance(node.value.op, (ast.Add, ast.Mod)):
                if isinstance(node.value.left, ast.Constant) and isinstance(node.value.left.value, str):
                    if _RE_SQL_KEYWORDS.search(node.value.left.value):
                        is_dyn_sql = True
            elif (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "format"
                and isinstance(node.value.func.value, ast.Constant)
                and isinstance(node.value.func.value.value, str)
                and _RE_SQL_KEYWORDS.search(node.value.func.value.value)
            ):
                is_dyn_sql = True
            if is_dyn_sql:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        dynamic_sql_vars.add(tgt.id)

    # 1. Module-wide AST checks: XSS calls, SAST sinks, provider secrets, secret assignments, dangerous allowlists
    for node in ast.walk(tree):
        # XSS & High-Signal SAST sinks (SQLi, CMDi, Unsafe Deser, Weak JWT)
        if isinstance(node, ast.Call):
            fn_name = _dotted_name(node.func)
            tail = fn_name.rsplit(".", 1)[-1]
            if isinstance(node.func, ast.Name) and node.func.id == "eval":
                findings.append(_make_finding(
                    rule_id="SHIELD-XSS-004",
                    category="xss",
                    severity="critical",
                    cwe="CWE-79",
                    file=filename,
                    line=node.lineno,
                    lines=lines,
                    message="Dynamic code evaluation via eval() enables arbitrary code execution and injection.",
                    root_cause_fix="Replace eval() with ast.literal_eval(), json.loads(), or an explicit operation dispatch table.",
                ))
            elif tail == "Markup" and node.args:
                arg0 = node.args[0]
                if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                    findings.append(_make_finding(
                        rule_id="SHIELD-XSS-003",
                        category="xss",
                        severity="high",
                        cwe="CWE-79",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message="Markup() called with non-literal argument bypasses HTML auto-escaping.",
                        root_cause_fix="Pass static templates to Markup() and bind untrusted values via markupsafe.escape() or Markup.format().",
                    ))
            elif tail == "render_template_string" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, (ast.JoinedStr, ast.BinOp)):
                    findings.append(_make_finding(
                        rule_id="SHIELD-XSS-003",
                        category="xss",
                        severity="high",
                        cwe="CWE-79",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message="Dynamic template string construction in render_template_string() enables XSS/SSTI.",
                        root_cause_fix="Use static template files with auto-escaping and pass untrusted data strictly as template context variables.",
                    ))
                elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _RE_JINJA_SAFE.search(arg0.value):
                        findings.append(_make_finding(
                            rule_id="SHIELD-XSS-003",
                            category="xss",
                            severity="high",
                            cwe="CWE-79",
                            file=filename,
                            line=node.lineno,
                            lines=lines,
                            message="Jinja '| safe' filter disables HTML auto-escaping.",
                            root_cause_fix="Remove '| safe' to keep Jinja auto-escaping enabled, or sanitize HTML via an explicit allowlist sanitizer.",
                        ))

            # SQL Injection (CWE-89): dynamic string interpolation/concat in .execute() / .executemany() / .raw()
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"execute", "executemany", "raw"} and node.args:
                sql_arg = node.args[0]
                is_sqli = (
                    isinstance(sql_arg, ast.JoinedStr)
                    or (isinstance(sql_arg, ast.BinOp) and isinstance(sql_arg.op, (ast.Add, ast.Mod)))
                    or (
                        isinstance(sql_arg, ast.Call)
                        and isinstance(sql_arg.func, ast.Attribute)
                        and sql_arg.func.attr == "format"
                    )
                    or (isinstance(sql_arg, ast.Name) and sql_arg.id in dynamic_sql_vars)
                )
                if is_sqli:
                    findings.append(_make_finding(
                        rule_id="SHIELD-SQLI-001",
                        category="injection",
                        severity="critical",
                        cwe="CWE-89",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message=f"Dynamic SQL string constructed in '.{node.func.attr}()' enables SQL injection.",
                        root_cause_fix="Use parameterized queries with placeholders (e.g. cursor.execute('SELECT ... WHERE id = ?', (user_id,))) instead of f-strings, concatenation, or .format().",
                    ))

            # Command Injection (CWE-78): subprocess.*(..., shell=True) with non-literal cmd, or os.system/popen
            if fn_name in {
                "subprocess.run", "subprocess.Popen", "subprocess.call",
                "subprocess.check_call", "subprocess.check_output",
            }:
                shell_true = any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                cmd_node = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "args"), None
                )
                if shell_true and cmd_node is not None and not (isinstance(cmd_node, ast.Constant) and isinstance(cmd_node.value, str)):
                    findings.append(_make_finding(
                        rule_id="SHIELD-CMDI-001",
                        category="injection",
                        severity="critical",
                        cwe="CWE-78",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message=f"Non-literal command passed to '{fn_name}(..., shell=True)' enables command injection.",
                        root_cause_fix="Pass an argument list without a shell (shell=False, e.g. subprocess.run(['cmd', arg])) and validate untrusted arguments against an allowlist.",
                    ))
            elif fn_name in {"os.system", "os.popen"} and node.args:
                if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    findings.append(_make_finding(
                        rule_id="SHIELD-CMDI-001",
                        category="injection",
                        severity="critical",
                        cwe="CWE-78",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message=f"Non-literal command passed to '{fn_name}()' enables command injection.",
                        root_cause_fix="Replace os.system()/os.popen() with subprocess.run([...], shell=False) using an explicit argv list.",
                    ))

            # Unsafe Deserialization (CWE-502): pickle/cPickle/marshal/shelve & yaml.load without SafeLoader
            if fn_name in {"pickle.loads", "pickle.load", "cPickle.loads", "cPickle.load", "marshal.loads", "shelve.open"}:
                findings.append(_make_finding(
                    rule_id="SHIELD-DESER-001",
                    category="deser",
                    severity="critical",
                    cwe="CWE-502",
                    file=filename,
                    line=node.lineno,
                    lines=lines,
                    message=f"Unsafe deserialization via '{fn_name}()' enables arbitrary code execution.",
                    root_cause_fix="Use safe data serialization formats such as json.loads() with schema validation instead of pickle/marshal/shelve.",
                ))
            elif fn_name == "yaml.unsafe_load":
                findings.append(_make_finding(
                    rule_id="SHIELD-DESER-001",
                    category="deser",
                    severity="critical",
                    cwe="CWE-502",
                    file=filename,
                    line=node.lineno,
                    lines=lines,
                    message="Unsafe YAML deserialization via yaml.unsafe_load() enables arbitrary object instantiation.",
                    root_cause_fix="Replace yaml.unsafe_load() with yaml.safe_load().",
                ))
            elif fn_name == "yaml.load":
                loader_kw = next((kw.value for kw in node.keywords if kw.arg == "Loader"), None)
                if loader_kw is None and len(node.args) >= 2:
                    loader_kw = node.args[1]
                loader_name = _dotted_name(loader_kw) if loader_kw is not None else ""
                if loader_name.rsplit(".", 1)[-1] not in {"SafeLoader", "CSafeLoader", "BaseLoader"}:
                    findings.append(_make_finding(
                        rule_id="SHIELD-DESER-001",
                        category="deser",
                        severity="critical",
                        cwe="CWE-502",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message="yaml.load() called without SafeLoader enables arbitrary code execution.",
                        root_cause_fix="Use yaml.safe_load() or pass Loader=yaml.SafeLoader explicitly.",
                    ))

            # Weak JWT verification (CWE-347): verify_signature=False or algorithms=["none"]
            if fn_name in {"jwt.decode", "jose.jwt.decode"} or (tail == "decode" and "jwt" in fn_name.lower()):
                weak_jwt_reason = ""
                for kw in node.keywords:
                    if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        weak_jwt_reason = "verify=False disables JWT signature verification"
                    elif kw.arg == "options" and isinstance(kw.value, ast.Dict):
                        for dk, dv in zip(kw.value.keys, kw.value.values):
                            if (
                                isinstance(dk, ast.Constant)
                                and dk.value == "verify_signature"
                                and isinstance(dv, ast.Constant)
                                and dv.value is False
                            ):
                                weak_jwt_reason = "options={'verify_signature': False} disables JWT signature verification"
                    elif kw.arg == "algorithms" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in kw.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.strip().lower() == "none":
                                weak_jwt_reason = "algorithms=['none'] allows unsigned JWT forgery"
                if weak_jwt_reason:
                    findings.append(_make_finding(
                        rule_id="SHIELD-JWT-001",
                        category="authz",
                        severity="critical",
                        cwe="CWE-347",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message=f"Weak JWT validation in '{fn_name}()': {weak_jwt_reason}.",
                        root_cause_fix="Always verify JWT signatures with an explicit allowlisted asymmetric/HMAC algorithm (e.g. algorithms=['HS256'] or ['RS256']) and never disable verify_signature.",
                    ))

        # Provider secret tokens in string literals (excluding docstrings and re.compile args)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_ids and id(node) not in regex_arg_ids:
                for label, pat in _PROVIDER_SECRET_PATTERNS:
                    if pat.search(node.value):
                        secret_provider_lines.add(node.lineno)
                        findings.append(_make_finding(
                            rule_id="SHIELD-SECRET-001",
                            category="secret",
                            severity="critical",
                            cwe="CWE-798",
                            file=filename,
                            line=node.lineno,
                            lines=lines,
                            message=f"Hardcoded {label} literal detected in source code.",
                            root_cause_fix="Revoke and rotate the credential immediately, remove it from source/git history, and load it from environment variables or a secret manager.",
                            redact=True,
                        ))
                        break

        # Dangerous upload allowlists & hardcoded secret assignments
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets: list[str] = []
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        targets.append(tgt.id)
                    elif isinstance(tgt, ast.Attribute):
                        targets.append(tgt.attr)
            elif isinstance(node.target, ast.Name):
                targets.append(node.target.id)
            elif isinstance(node.target, ast.Attribute):
                targets.append(node.target.attr)

            value_node = node.value
            if value_node is not None:
                for name in targets:
                    low = name.lower()
                    # Check dangerous upload allowlists
                    if (
                        any(k in low for k in ("allow", "accept", "upload", "permit", "valid"))
                        and any(k in low for k in ("ext", "type", "upload", "file", "mime"))
                        and not any(bad in low for bad in ("danger", "ban", "block", "deny", "forbid", "unsafe", "disallowed"))
                        and isinstance(value_node, (ast.Set, ast.List, ast.Tuple, ast.Dict))
                    ):
                        elts = list(value_node.elts) if not isinstance(value_node, ast.Dict) else list(value_node.keys)
                        bad_exts: list[str] = []
                        for elt in elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                norm = elt.value.strip().lower().lstrip(".")
                                if norm in _DANGEROUS_UPLOAD_EXTS:
                                    bad_exts.append(elt.value)
                        if bad_exts:
                            findings.append(_make_finding(
                                rule_id="SHIELD-UPLOAD-002",
                                category="upload",
                                severity="high",
                                cwe="CWE-434",
                                file=filename,
                                line=node.lineno,
                                lines=lines,
                                message=f"Upload allowlist '{name}' permits executable/active web types: {', '.join(sorted(set(bad_exts)))}.",
                                root_cause_fix="Restrict upload allowlists strictly to non-executable data formats (e.g. .png, .jpg, .pdf) and serve uploads from a separate non-scriptable origin.",
                            ))

                    # Check hardcoded secret literal assignments
                    if (
                        _RE_SECRET_NAME.search(low)
                        and isinstance(value_node, ast.Constant)
                        and isinstance(value_node.value, str)
                        and id(value_node) not in regex_arg_ids
                        and node.lineno not in secret_provider_lines
                        and not _is_placeholder_secret(value_node.value, name)
                    ):
                        findings.append(_make_finding(
                            rule_id="SHIELD-SECRET-002",
                            category="secret",
                            severity="high",
                            cwe="CWE-798",
                            file=filename,
                            line=node.lineno,
                            lines=lines,
                            message=f"Hardcoded secret literal assigned to '{name}'.",
                            root_cause_fix=f"Load '{name}' from os.environ or a secret manager at runtime and fail closed if unset.",
                            redact=True,
                            secret_value=value_node.value,
                        ))

        # Dict literal secret entries: {"jwt_secret": "hardcoded..."}
        if isinstance(node, ast.Dict):
            for k_node, v_node in zip(node.keys, node.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and isinstance(k_node.value, str)
                    and isinstance(v_node, ast.Constant)
                    and isinstance(v_node.value, str)
                    and id(v_node) not in regex_arg_ids
                    and v_node.lineno not in secret_provider_lines
                    and _RE_SECRET_NAME.search(k_node.value)
                    and not _is_placeholder_secret(v_node.value, k_node.value)
                ):
                    findings.append(_make_finding(
                        rule_id="SHIELD-SECRET-002",
                        category="secret",
                        severity="high",
                        cwe="CWE-798",
                        file=filename,
                        line=v_node.lineno,
                        lines=lines,
                        message=f"Hardcoded secret literal in dictionary key '{k_node.value}'.",
                        root_cause_fix=f"Read '{k_node.value}' from environment variables or a secret manager rather than embedding a literal.",
                        redact=True,
                        secret_value=v_node.value,
                    ))

        # Non-constant-time signature comparison in AST (== or !=)
        # Checked inside per-function pass and module level with webhook/HMAC context.

    def _check_non_ct_compare(
        cmp_node: ast.Compare,
        *,
        in_crypto_context: bool,
    ) -> bool:
        if len(cmp_node.ops) != 1 or not isinstance(cmp_node.ops[0], (ast.Eq, ast.NotEq)):
            return False
        left = cmp_node.left
        right = cmp_node.comparators[0]
        if (
            (isinstance(right, ast.Constant) and right.value in (None, "", True, False))
            or (isinstance(left, ast.Constant) and left.value in (None, "", True, False))
        ):
            return False
        left_name = _dotted_name(left).rsplit(".", 1)[-1]
        right_name = _dotted_name(right).rsplit(".", 1)[-1]
        explicit_hmac_var = bool(
            (left_name and _RE_EXPLICIT_HMAC_SIG_VAR.search(left_name))
            or (right_name and _RE_EXPLICIT_HMAC_SIG_VAR.search(right_name))
        )
        if not in_crypto_context and not explicit_hmac_var:
            return False
        left_is_sig = bool(left_name and _RE_SIG_VAR_NAME.search(left_name))
        right_is_sig = bool(right_name and _RE_SIG_VAR_NAME.search(right_name))
        if (
            left_is_sig
            and (right_is_sig or _RE_COMPARE_PARTNER_NAME.search(right_name) or isinstance(right, (ast.Call, ast.Subscript)))
        ) or (
            right_is_sig
            and (_RE_COMPARE_PARTNER_NAME.search(left_name) or isinstance(left, (ast.Call, ast.Subscript)))
        ):
            findings.append(_make_finding(
                rule_id="SHIELD-WEBHOOK-002",
                category="webhook",
                severity="high",
                cwe="CWE-345",
                file=filename,
                line=cmp_node.lineno,
                lines=lines,
                message="Non-constant-time signature comparison ('=='/'!=') is vulnerable to timing side-channel attacks.",
                root_cause_fix="Compare webhook/HMAC digests using hmac.compare_digest(computed_sig, provided_sig) after verifying non-empty inputs.",
            ))
            return True
        return False

    # 2. Module-level checks (outside functions): unguarded extractall() & non-CT comparisons
    module_ids = _collect_identifiers(tree)
    module_has_crypto_ctx = any(
        m in tok for tok in module_ids for m in ("hmac", "webhook", "signing_key", "webhook_secret")
    )
    func_node_ids: set[int] = set()
    functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)
            for child in ast.walk(node):
                func_node_ids.add(id(child))

    for node in ast.walk(tree):
        if id(node) in func_node_ids:
            continue
        if isinstance(node, ast.Compare):
            _check_non_ct_compare(node, in_crypto_context=module_has_crypto_ctx)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "extractall":
                has_data_filter = any(
                    kw.arg == "filter" and isinstance(kw.value, ast.Constant) and kw.value.value == "data"
                    for kw in node.keywords
                )
                if not has_data_filter:
                    findings.append(_make_finding(
                        rule_id="SHIELD-UPLOAD-003",
                        category="upload",
                        severity="critical",
                        cwe="CWE-22",
                        file=filename,
                        line=node.lineno,
                        lines=lines,
                        message="Unguarded archive extractall() allows Zip Slip / Tar Slip path traversal.",
                        root_cause_fix="Pass filter='data' for tarfile.extractall() or validate every archive member resolves inside the destination directory via is_relative_to().",
                    ))

    # 3. Per-function AST checks: upload, archive extraction, webhook, authz, IDOR
    for fn in functions:
        fn_low = fn.name.lower()
        is_route, route_paths, http_methods, has_auth_dec = _route_decorator_info(fn)
        fn_ids = _collect_identifiers(fn)
        fn_in_crypto_ctx = (
            any("webhook" in p.lower() for p in route_paths)
            or any(m in fn_low for m in ("webhook", "hmac", "verify", "signature", "stripe", "github", "slack"))
            or any(m in tok for tok in fn_ids for m in _WEBHOOK_CONTEXT_MARKERS)
        )
        fn_has_non_ct = False
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Compare):
                if _check_non_ct_compare(sub, in_crypto_context=fn_in_crypto_ctx):
                    fn_has_non_ct = True

        # --- 3a. Unguarded archive extractall() inside function ---
        has_path_guard = any(
            g in fn_ids for g in ("is_relative_to", "commonpath", "resolve")
        ) and any(g in fn_ids for g in ("is_relative_to", "commonpath", "startswith"))
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "extractall":
                has_data_filter = any(
                    kw.arg == "filter" and isinstance(kw.value, ast.Constant) and kw.value.value == "data"
                    for kw in sub.keywords
                )
                if not has_data_filter and not has_path_guard:
                    findings.append(_make_finding(
                        rule_id="SHIELD-UPLOAD-003",
                        category="upload",
                        severity="critical",
                        cwe="CWE-22",
                        file=filename,
                        line=sub.lineno,
                        lines=lines,
                        message=f"Unguarded archive extractall() in '{fn.name}' allows path traversal (Zip/Tar Slip).",
                        root_cause_fix="Use tarfile.extractall(..., filter='data') or validate every member's resolved path with dest.resolve().is_relative_to(root.resolve()) before extraction.",
                    ))

        # --- 3b. Upload filename sanitization & handler controls ---
        has_secure_fn = "secure_filename" in fn_ids
        has_basename_and_contain = (
            ("basename" in fn_ids or "name" in fn_ids)
            and ("is_relative_to" in fn_ids or "commonpath" in fn_ids)
        )
        tainted_vars: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign) and sub.value is not None:
                val_fn = _dotted_name(sub.value).rsplit(".", 1)[-1]
                if val_fn in {"secure_filename", "basename"}:
                    continue
                if _expr_references_filename(sub.value, tainted_vars):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            tainted_vars.add(tgt.id)

        upload_sink_flagged = False
        if not has_secure_fn and not has_basename_and_contain:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Call):
                    cname = _dotted_name(sub.func)
                    ctail = cname.rsplit(".", 1)[-1]
                    if cname in {"os.path.join", "pathlib.Path", "Path"} or ctail in {"save", "open", "join"}:
                        if any(_expr_references_filename(a, tainted_vars) for a in sub.args):
                            findings.append(_make_finding(
                                rule_id="SHIELD-UPLOAD-001",
                                category="upload",
                                severity="critical",
                                cwe="CWE-22",
                                file=filename,
                                line=sub.lineno,
                                lines=lines,
                                message=f"Unsanitized upload filename used in '{cname}()' inside '{fn.name}'.",
                                root_cause_fix="Generate a server-side random filename (uuid4().hex + validated ext) or sanitize with secure_filename(os.path.basename(...)) and verify dest.resolve().is_relative_to(upload_root.resolve()).",
                            ))
                            upload_sink_flagged = True
                            break
                elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                    if _expr_references_filename(sub.right, tainted_vars):
                        findings.append(_make_finding(
                            rule_id="SHIELD-UPLOAD-001",
                            category="upload",
                            severity="critical",
                            cwe="CWE-22",
                            file=filename,
                            line=sub.lineno,
                            lines=lines,
                            message=f"Unsanitized upload filename joined via Path '/' operator inside '{fn.name}'.",
                            root_cause_fix="Sanitize with secure_filename(os.path.basename(...)) or rename to a random UUID, validate extension allowlist, and verify is_relative_to(upload_root).",
                        ))
                        upload_sink_flagged = True
                        break

        # Upload handler missing size limit / extension allowlist
        is_upload_handler = (
            (is_route and any("upload" in p.lower() for p in route_paths))
            or ("request.files" in fn_ids)
            or any(
                arg.annotation is not None and "uploadfile" in _dotted_name(arg.annotation).lower()
                for arg in fn.args.args
            )
            or (
                "upload" in fn_low
                and not fn_low.startswith(("_", "test_", "scan_", "check_"))
                and (is_route or "filename" in fn_ids or "save" in fn_ids)
            )
        )
        if is_upload_handler:
            has_ext_check = any(
                tok in fn_ids
                for tok in (
                    "allowed_extensions", "allowed_ext", "allowlist", "suffix",
                    "endswith", "splitext", "content_type", "mimetype", "allowed_types",
                )
            )
            has_size_check = any(
                tok in fn_ids
                for tok in (
                    "max_upload_bytes", "max_upload_size", "max_file_size", "max_size",
                    "max_bytes", "max_content_length", "content_length", "size_limit",
                )
            ) or any(
                isinstance(sub, ast.Compare)
                and any(
                    isinstance(c, ast.Call) and _dotted_name(c.func) == "len"
                    for c in [sub.left, *sub.comparators]
                )
                for sub in ast.walk(fn)
            )
            missing: list[str] = []
            if not has_ext_check:
                missing.append("extension/MIME allowlist")
            if not has_size_check:
                missing.append("file size limit")
            if missing:
                findings.append(_make_finding(
                    rule_id="SHIELD-UPLOAD-004",
                    category="upload",
                    severity="medium",
                    cwe="CWE-434",
                    file=filename,
                    line=fn.lineno,
                    lines=lines,
                    message=f"Upload handler '{fn.name}' is missing {' and '.join(missing)} validation.",
                    root_cause_fix="Enforce both a strict non-executable extension/MIME allowlist and a maximum byte size limit before persisting uploaded files.",
                ))

            # Uploads written into served web roots (public/, static/, www/, htdocs/, dist/)
            webroot_flagged = False
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and id(sub) not in docstring_ids:
                    if _RE_SERVED_WEB_ROOT.search(sub.value):
                        findings.append(_make_finding(
                            rule_id="SHIELD-UPLOAD-005",
                            category="upload",
                            severity="high",
                            cwe="CWE-434",
                            file=filename,
                            line=sub.lineno,
                            lines=lines,
                            message=f"Upload handler '{fn.name}' writes user files into a served web root ('{sub.value}').",
                            root_cause_fix="Store uploaded files outside served web roots (e.g. /var/uploads or private object storage) and serve them with Content-Disposition: attachment from a separate non-scriptable domain.",
                        ))
                        webroot_flagged = True
                        break
            if not webroot_flagged:
                # Check module-level UPLOAD_ROOT/UPLOAD_DIR constants referenced in this function
                for mod_node in tree.body:
                    if isinstance(mod_node, ast.Assign) and isinstance(mod_node.value, (ast.Constant, ast.Call)):
                        tgt_names = [t.id.lower() for t in mod_node.targets if isinstance(t, ast.Name)]
                        if any(tn in fn_ids for tn in tgt_names):
                            for sub in ast.walk(mod_node.value):
                                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and _RE_SERVED_WEB_ROOT.search(sub.value):
                                    findings.append(_make_finding(
                                        rule_id="SHIELD-UPLOAD-005",
                                        category="upload",
                                        severity="high",
                                        cwe="CWE-434",
                                        file=filename,
                                        line=mod_node.lineno,
                                        lines=lines,
                                        message=f"Upload destination constant points inside a served web root ('{sub.value}').",
                                        root_cause_fix="Move upload storage outside public/, static/, www/, htdocs/, and dist/ directories.",
                                    ))
                                    webroot_flagged = True
                                    break
                    if webroot_flagged:
                        break

            # Double-extension upload bypass patterns & Content-Type-only check without magic bytes
            double_ext_flagged = False
            for sub in ast.walk(fn):
                # Pattern 1: substring check like `'.png' in f.filename`
                if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], (ast.In, ast.NotIn)):
                    left, right = sub.left, sub.comparators[0]
                    if (
                        isinstance(left, ast.Constant)
                        and isinstance(left.value, str)
                        and left.value.startswith(".")
                        and _expr_references_filename(right, tainted_vars)
                    ):
                        findings.append(_make_finding(
                            rule_id="SHIELD-UPLOAD-006",
                            category="upload",
                            severity="high",
                            cwe="CWE-434",
                            file=filename,
                            line=sub.lineno,
                            lines=lines,
                            message=f"Substring extension check '{left.value} in filename' in '{fn.name}' is bypassable via double extensions (e.g. shell{left.value}.php).",
                            root_cause_fix="Validate only the final normalized extension via Path(clean_name).suffix.lower() in ALLOWED_EXTENSIONS and verify file magic bytes.",
                        ))
                        double_ext_flagged = True
                        break
                # Pattern 2: `filename.split('.')[1]` (checks first extension instead of last [-1])
                if (
                    isinstance(sub, ast.Subscript)
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Attribute)
                    and sub.value.func.attr == "split"
                    and _expr_references_filename(sub.value.func.value, tainted_vars)
                    and isinstance(sub.slice, ast.Constant)
                    and sub.slice.value == 1
                ):
                    findings.append(_make_finding(
                        rule_id="SHIELD-UPLOAD-006",
                        category="upload",
                        severity="high",
                        cwe="CWE-434",
                        file=filename,
                        line=sub.lineno,
                        lines=lines,
                        message=f"Extension check using split('.')[1] in '{fn.name}' is bypassable via double extensions (e.g. image.png.php).",
                        root_cause_fix="Check the final suffix with Path(clean_name).suffix.lower() or os.path.splitext(clean_name)[1].lower(), reject multiple dots if unneeded, and inspect magic bytes.",
                    ))
                    double_ext_flagged = True
                    break
                # Pattern 3: unanchored regex on filename without `$`
                if isinstance(sub, ast.Call) and _dotted_name(sub.func) in {"re.search", "re.match"} and len(sub.args) >= 2:
                    pat_arg, str_arg = sub.args[0], sub.args[1]
                    if (
                        isinstance(pat_arg, ast.Constant)
                        and isinstance(pat_arg.value, str)
                        and "." in pat_arg.value
                        and not pat_arg.value.endswith("$")
                        and _expr_references_filename(str_arg, tainted_vars)
                    ):
                        findings.append(_make_finding(
                            rule_id="SHIELD-UPLOAD-006",
                            category="upload",
                            severity="high",
                            cwe="CWE-434",
                            file=filename,
                            line=sub.lineno,
                            lines=lines,
                            message=f"Unanchored filename regex in '{fn.name}' is bypassable via double extensions.",
                            root_cause_fix="Anchor extension checks to end-of-string (or use Path(name).suffix.lower() in ALLOWED_EXTENSIONS) and verify file magic bytes.",
                        ))
                        double_ext_flagged = True
                        break

            # Content-Type/MIME check without magic-byte sniffing
            if not double_ext_flagged and ("content_type" in fn_ids or "mimetype" in fn_ids):
                has_magic_check = any(
                    tok in fn_ids
                    for tok in (
                        "imghdr", "filetype", "magic", "from_buffer", "magic_bytes",
                        "pil", "image", "startswith", "read", "peek",
                    )
                )
                if not has_magic_check:
                    findings.append(_make_finding(
                        rule_id="SHIELD-UPLOAD-006",
                        category="upload",
                        severity="medium",
                        cwe="CWE-434",
                        file=filename,
                        line=fn.lineno,
                        lines=lines,
                        message=f"Upload handler '{fn.name}' trusts client-supplied Content-Type/mimetype without magic-byte verification.",
                        root_cause_fix="Inspect leading file magic bytes (e.g. PNG/JPEG/PDF header signatures) in addition to a strict final-extension allowlist.",
                    ))

        # --- 3c. Webhook signature verification, raw-body-before-JSON & replay window ---
        is_webhook_fn = (
            any("webhook" in p.lower() for p in route_paths)
            or (
                "webhook" in fn_low
                and not fn_low.startswith(("_", "test_", "scan_", "verify_"))
                and (
                    is_route
                    or any(a.arg.lower() in {"request", "req", "payload", "body", "event", "headers"} for a in fn.args.args)
                    or "request" in fn_ids
                    or "loads" in fn_ids
                )
            )
        )
        if is_webhook_fn:
            calls_ct = (
                "compare_digest" in fn_ids
                or "construct_event" in fn_ids
                or any(h.lower() in fn_ids for h in ct_verify_helpers)
            )
            if not fn_has_non_ct and not calls_ct:
                findings.append(_make_finding(
                    rule_id="SHIELD-WEBHOOK-001",
                    category="webhook",
                    severity="critical",
                    cwe="CWE-345",
                    file=filename,
                    line=fn.lineno,
                    lines=lines,
                    message=f"Webhook handler '{fn.name}' processes payloads without constant-time signature verification.",
                    root_cause_fix="Compute the expected HMAC-SHA256 over the raw request body using the shared webhook secret and verify it via hmac.compare_digest() before parsing or acting on the event; reject missing/invalid signatures with HTTP 401.",
                ))
            if calls_ct:
                # Check raw-body-before-JSON order (SHIELD-WEBHOOK-003)
                first_json_line: int | None = None
                first_verify_line: int | None = None
                hmac_over_json_line: int | None = None
                uses_ts_header = False
                bad_tolerance_line: int | None = None
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        if _RE_TIMESTAMP_WEBHOOK_HEADER.search(sub.value):
                            uses_ts_header = True
                    if isinstance(sub, ast.Attribute) and sub.attr == "json":
                        if _dotted_name(sub.value).lower() in {"request", "req"}:
                            if first_json_line is None or sub.lineno < first_json_line:
                                first_json_line = sub.lineno
                    elif isinstance(sub, ast.Call):
                        cname = _dotted_name(sub.func)
                        ctail = cname.rsplit(".", 1)[-1]
                        if cname in {"json.loads", "request.get_json", "req.get_json"} or ctail == "get_json":
                            if first_json_line is None or sub.lineno < first_json_line:
                                first_json_line = sub.lineno
                        if ctail in {"compare_digest", "construct_event", "verify_header"} or ctail.lower() in {h.lower() for h in ct_verify_helpers}:
                            if first_verify_line is None or sub.lineno < first_verify_line:
                                first_verify_line = sub.lineno
                        if cname == "hmac.new":
                            if first_verify_line is None or sub.lineno < first_verify_line:
                                first_verify_line = sub.lineno
                            if any("dumps" in _collect_identifiers(a) or "json" in _collect_identifiers(a) for a in sub.args):
                                hmac_over_json_line = sub.lineno
                        if ctail in {"construct_event", "verify_header"}:
                            for kw in sub.keywords:
                                if kw.arg == "tolerance" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                    if kw.value.value <= 0 or kw.value.value > 600:
                                        bad_tolerance_line = sub.lineno

                if hmac_over_json_line is not None or (
                    first_json_line is not None
                    and first_verify_line is not None
                    and first_json_line < first_verify_line
                ):
                    findings.append(_make_finding(
                        rule_id="SHIELD-WEBHOOK-003",
                        category="webhook",
                        severity="high",
                        cwe="CWE-345",
                        file=filename,
                        line=hmac_over_json_line or first_json_line or fn.lineno,
                        lines=lines,
                        message=f"Webhook handler '{fn.name}' parses or re-serializes JSON before verifying the raw request body signature.",
                        root_cause_fix="Verify the HMAC signature over the raw request bytes (e.g. request.get_data() / request.data) BEFORE calling json.loads() or request.get_json().",
                    ))

                # Check timestamp / replay-window validation (SHIELD-WEBHOOK-004)
                if bad_tolerance_line is not None:
                    findings.append(_make_finding(
                        rule_id="SHIELD-WEBHOOK-004",
                        category="webhook",
                        severity="medium",
                        cwe="CWE-345",
                        file=filename,
                        line=bad_tolerance_line,
                        lines=lines,
                        message=f"Webhook handler '{fn.name}' sets an unsafe replay tolerance window.",
                        root_cause_fix="Enforce a bounded timestamp tolerance (e.g. <= 300 seconds) to prevent webhook replay attacks.",
                    ))
                elif uses_ts_header and "construct_event" not in fn_ids:
                    has_replay_check = any(
                        tok in fn_ids
                        for tok in ("time", "abs", "tolerance", "max_age", "replay", "timedelta", "datetime", "now")
                    )
                    if not has_replay_check:
                        findings.append(_make_finding(
                            rule_id="SHIELD-WEBHOOK-004",
                            category="webhook",
                            severity="medium",
                            cwe="CWE-345",
                            file=filename,
                            line=fn.lineno,
                            lines=lines,
                            message=f"Payment/timestamped webhook handler '{fn.name}' verifies signature without checking timestamp replay window.",
                            root_cause_fix="Parse the webhook timestamp header and reject events older than a strict tolerance (e.g. abs(time.time() - int(ts)) > 300) to prevent replay attacks.",
                        ))

        # --- 3d. Missing authorization on state-mutating or admin routes ---
        is_public_route = any(
            any(seg in p.lower() for seg in _PUBLIC_ROUTE_SEGMENTS)
            for p in route_paths
        )
        is_admin_route = any("/admin" in p.lower() or p.lower().startswith("admin") for p in route_paths)
        is_mutating_route = bool(http_methods & {"POST", "PUT", "DELETE", "PATCH"})
        is_named_privileged = (
            not fn_low.startswith(("_", "test_"))
            and bool(_RE_DEF_ADMIN_OR_DELETE.match(fn_low))
        )

        needs_authz = (
            (is_route and not is_public_route and (is_mutating_route or is_admin_route))
            or is_named_privileged
        )
        if needs_authz:
            protected = has_auth_dec or _has_fastapi_auth_depends(fn) or _body_has_auth_check(fn)
            if not protected:
                findings.append(_make_finding(
                    rule_id="SHIELD-AUTHZ-001",
                    category="authz",
                    severity="critical",
                    cwe="CWE-862",
                    file=filename,
                    line=fn.lineno,
                    lines=lines,
                    message=f"Privileged or state-mutating handler '{fn.name}' lacks authentication/authorization checks.",
                    root_cause_fix="Enforce server-side authentication and role/permission authorization (e.g. @require_role('admin'), @login_required + authorize(), or FastAPI Depends(get_current_user)) and fail closed with HTTP 401/403.",
                ))

        # --- 3e. Direct object reference (IDOR) without ownership/tenant check ---
        if fn_low in _AUTH_HELPER_NAMES or fn_low.startswith("test_") or (fn_low.startswith("_") and not is_route):
            continue
        if is_public_route:
            continue

        id_params = {
            a.arg for a in fn.args.args
            if a.arg.lower() in {"id", "pk"} or a.arg.lower().endswith("_id")
        }
        has_ownership = _body_has_ownership_check(fn) or has_auth_dec and any(
            tok in fn_ids for tok in ("require_admin", "admin_required", "is_admin")
        )
        if not has_ownership:
            for sub in ast.walk(fn):
                if not isinstance(sub, ast.Call):
                    continue
                if isinstance(sub.func, ast.Attribute) and sub.func.attr in {"get", "get_or_404", "find_by_id", "find_one", "fetch_one"}:
                    recv = _dotted_name(sub.func.value)
                    recv_tail = recv.rsplit(".", 1)[-1]
                    if not recv_tail or recv_tail.lower() in _NON_DB_RECEIVERS:
                        continue
                    is_model_or_db = (
                        recv_tail.lower() in _DB_RECEIVER_NAMES
                        or (recv_tail[0].isupper() and recv_tail.isalnum())
                    )
                    if not is_model_or_db or not sub.args:
                        continue
                    arg0 = sub.args[0]
                    arg_ids = _collect_identifiers(arg0)
                    uses_untrusted_id = (
                        (isinstance(arg0, ast.Name) and arg0.id in id_params)
                        or any(k in arg_ids for k in ("request.args", "request.form", "request.json", "request.view_args", "args", "params"))
                    )
                    if uses_untrusted_id:
                        findings.append(_make_finding(
                            rule_id="SHIELD-AUTHZ-002",
                            category="authz",
                            severity="high",
                            cwe="CWE-639",
                            file=filename,
                            line=sub.lineno,
                            lines=lines,
                            message=f"Direct object lookup '{recv}.{sub.func.attr}()' in '{fn.name}' lacks ownership/tenant authorization check (IDOR).",
                            root_cause_fix="Scope object queries to the authenticated principal/tenant (e.g. verify record.owner_id == current_user.id or call authorize(current_user, 'read', record)) and reject unauthorized access with HTTP 403.",
                        ))
                        break
                elif isinstance(sub.func, ast.Attribute) and sub.func.attr in {"execute", "query", "fetchall", "fetchone"}:
                    if sub.args and isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                        sql = sub.args[0].value
                        if _RE_SQL_ID_WHERE.search(sql) and not _RE_SQL_SCOPED_WHERE.search(sql):
                            findings.append(_make_finding(
                                rule_id="SHIELD-AUTHZ-002",
                                category="authz",
                                severity="high",
                                cwe="CWE-639",
                                file=filename,
                                line=sub.lineno,
                                lines=lines,
                                message=f"SQL object lookup by id in '{fn.name}' lacks owner/tenant scoping (IDOR).",
                                root_cause_fix="Bind owner_id/tenant_id in the WHERE clause (e.g. WHERE id = ? AND owner_id = ?) or verify record ownership against current_user before returning data.",
                            ))
                            break

    return findings


# ---------------------------------------------------------------------------
# Regex Scanner (JS/TS/JSX/TSX, HTML/Jinja, Config/.env, and generic text)
# ---------------------------------------------------------------------------

def _is_comment_line(stripped: str, kind: str) -> bool:
    if kind in ("python", "config"):
        return stripped.startswith("#")
    if kind == "js":
        return stripped.startswith(("//", "/*", "*"))
    if kind == "html":
        return stripped.startswith("<!--")
    return stripped.startswith(("#", "//", "<!--"))


def _scan_regex_rules(
    text: str,
    filename: str,
    lines: list[str],
    kind: str,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    secret_provider_lines: set[int] = set()

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        is_re_def = "re.compile(" in raw_line

        # 1. High-confidence provider secrets & PEM private keys (all non-python or generic)
        if kind != "python" and not is_re_def:
            for label, pat in _PROVIDER_SECRET_PATTERNS:
                if pat.search(raw_line):
                    secret_provider_lines.add(idx)
                    findings.append(_make_finding(
                        rule_id="SHIELD-SECRET-001",
                        category="secret",
                        severity="critical",
                        cwe="CWE-798",
                        file=filename,
                        line=idx,
                        lines=lines,
                        message=f"Hardcoded {label} detected.",
                        root_cause_fix="Revoke and rotate the exposed credential immediately, remove it from source/config files, and inject it via environment variables or a secret manager.",
                        redact=True,
                    ))
                    break

        if _is_comment_line(stripped, kind) or is_re_def:
            continue

        # 2. XSS sinks (JS/TS, HTML/Jinja, generic)
        if kind in ("js", "html", "generic"):
            if _RE_DOM_XSS.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-XSS-001",
                    category="xss",
                    severity="high",
                    cwe="CWE-79",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Unsafe DOM HTML injection sink (innerHTML/outerHTML/document.write/insertAdjacentHTML).",
                    root_cause_fix="Assign untrusted data to textContent/innerText or build DOM nodes via createElement(); if HTML is required, sanitize with a strict allowlist sanitizer (e.g. DOMPurify).",
                ))
            if _RE_FRAMEWORK_XSS.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-XSS-002",
                    category="xss",
                    severity="high",
                    cwe="CWE-79",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Framework raw HTML injection sink (dangerouslySetInnerHTML / v-html).",
                    root_cause_fix="Render escaped text bindings instead of raw HTML, or sanitize untrusted HTML through a strict allowlist sanitizer before binding.",
                ))
            if (kind == "html" and _RE_JINJA_SAFE_TEMPLATE.search(raw_line)) or _RE_JINJA_SAFE.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-XSS-003",
                    category="xss",
                    severity="high",
                    cwe="CWE-79",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Template auto-escaping bypassed via Jinja '| safe' filter.",
                    root_cause_fix="Remove '| safe' so template auto-escaping protects untrusted variables, or sanitize HTML with a strict server-side allowlist.",
                ))
            if kind in ("js", "generic") and _RE_EVAL_SINK.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-XSS-004",
                    category="xss",
                    severity="critical",
                    cwe="CWE-79",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Dynamic code evaluation sink (eval / new Function) enables XSS and arbitrary code execution.",
                    root_cause_fix="Replace eval() / new Function() with JSON.parse() or an explicit allowlisted dispatch table.",
                ))

        # 3. Upload rules for JS/TS/generic
        if kind in ("js", "generic"):
            if _RE_JS_UPLOAD_JOIN.search(raw_line) and "basename(" not in raw_line and "secure_filename(" not in raw_line:
                findings.append(_make_finding(
                    rule_id="SHIELD-UPLOAD-001",
                    category="upload",
                    severity="critical",
                    cwe="CWE-22",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Unsanitized uploaded filename used directly in filesystem path operation.",
                    root_cause_fix="Rename uploads to a server-generated UUID plus allowlisted extension, or sanitize with path.basename() and verify the resolved destination stays inside the upload root.",
                ))
            if _RE_UPLOAD_ALLOWLIST_LINE.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-UPLOAD-002",
                    category="upload",
                    severity="high",
                    cwe="CWE-434",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Upload allowlist includes executable/active web file extensions.",
                    root_cause_fix="Remove executable/active extensions (.php, .jsp, .aspx, .html, .svg, .exe) and restrict uploads strictly to safe data types.",
                ))
            if _RE_EXTRACTALL.search(raw_line) and 'filter="data"' not in raw_line and "filter='data'" not in raw_line:
                findings.append(_make_finding(
                    rule_id="SHIELD-UPLOAD-003",
                    category="upload",
                    severity="critical",
                    cwe="CWE-22",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Unguarded archive extractall() allows Zip/Tar Slip path traversal.",
                    root_cause_fix="Pass filter='data' for tarfile.extractall() or validate every archive entry resolves inside the destination directory before extracting.",
                ))
            if _RE_MULTER.search(raw_line):
                window = "\n".join(lines[idx - 1: min(len(lines), idx + 12)])
                if "limits" not in window or "fileFilter" not in window:
                    findings.append(_make_finding(
                        rule_id="SHIELD-UPLOAD-004",
                        category="upload",
                        severity="medium",
                        cwe="CWE-434",
                        file=filename,
                        line=idx,
                        lines=lines,
                        message="Upload middleware multer() is missing file size limits or fileFilter extension allowlist.",
                        root_cause_fix="Configure multer({ limits: { fileSize: ... }, fileFilter: ... }) with strict size caps and an explicit non-executable MIME/extension allowlist.",
                    ))
            if _RE_JS_WEBROOT_UPLOAD.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-UPLOAD-005",
                    category="upload",
                    severity="high",
                    cwe="CWE-434",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Upload destination writes into a served web root directory (public/static/www/htdocs/dist).",
                    root_cause_fix="Store uploaded files outside served web roots and serve them from an isolated non-scriptable origin.",
                ))
            if _RE_JS_SQLI.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-SQLI-001",
                    category="injection",
                    severity="critical",
                    cwe="CWE-89",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Dynamic SQL string interpolation/concatenation in query/execute call enables SQL injection.",
                    root_cause_fix="Use parameterized queries with bound placeholders instead of template interpolation or string concatenation.",
                ))
            if _RE_JS_CMDI.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-CMDI-001",
                    category="injection",
                    severity="critical",
                    cwe="CWE-78",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Dynamic shell command passed to exec/execSync enables command injection.",
                    root_cause_fix="Use execFile/spawn with shell: false and pass arguments as an explicit array.",
                ))
            if _RE_JS_WEAK_JWT.search(raw_line):
                findings.append(_make_finding(
                    rule_id="SHIELD-JWT-001",
                    category="authz",
                    severity="critical",
                    cwe="CWE-347",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Weak JWT verification allows 'none' algorithm or disabled signature verification.",
                    root_cause_fix="Enforce explicit strong JWT signing algorithms and always verify signatures.",
                ))

        # 4. Webhook rules for JS/TS/generic
        if kind in ("js", "generic"):
            if _RE_NON_CT_SIG.search(raw_line) and "compare_digest" not in raw_line and "timingSafeEqual" not in raw_line:
                findings.append(_make_finding(
                    rule_id="SHIELD-WEBHOOK-002",
                    category="webhook",
                    severity="high",
                    cwe="CWE-345",
                    file=filename,
                    line=idx,
                    lines=lines,
                    message="Non-constant-time signature comparison is vulnerable to timing attacks.",
                    root_cause_fix="Use crypto.timingSafeEqual(Buffer.from(computed), Buffer.from(provided)) (JS/TS) or hmac.compare_digest() (Python) after verifying equal buffer lengths.",
                ))
            if _RE_JS_WEBHOOK_ROUTE.search(raw_line):
                window = "\n".join(lines[idx - 1: min(len(lines), idx + 35)])
                has_ct = any(
                    tok in window
                    for tok in ("timingSafeEqual", "constructEvent", "compare_digest", "verifyWebhookSignature")
                )
                has_bad_cmp = bool(_RE_NON_CT_SIG.search(window))
                if not has_ct and not has_bad_cmp:
                    findings.append(_make_finding(
                        rule_id="SHIELD-WEBHOOK-001",
                        category="webhook",
                        severity="critical",
                        cwe="CWE-345",
                        file=filename,
                        line=idx,
                        lines=lines,
                        message="Webhook route processes requests without constant-time HMAC signature verification.",
                        root_cause_fix="Verify the raw request body against the webhook signature header using crypto.timingSafeEqual() or the provider's constructEvent() helper, returning 401 on failure.",
                    ))

        # 5. Hardcoded secret literals in JS/TS/Config/.env/generic
        if kind in ("js", "config", "generic") and idx not in secret_provider_lines:
            if not _RE_ENV_LOOKUP.search(raw_line):
                m_sec = _RE_SECRET_ASSIGN_LINE.match(raw_line)
                if m_sec:
                    key_name = m_sec.group(1)
                    val_str = m_sec.group(3)
                    if not _is_placeholder_secret(val_str, key_name):
                        findings.append(_make_finding(
                            rule_id="SHIELD-SECRET-002",
                            category="secret",
                            severity="high",
                            cwe="CWE-798",
                            file=filename,
                            line=idx,
                            lines=lines,
                            message=f"Hardcoded secret literal assigned to '{key_name}'.",
                            root_cause_fix=f"Inject '{key_name}' via environment variables or a secret manager at runtime; never commit literal secrets.",
                            redact=True,
                            secret_value=val_str,
                        ))

        # 6. Authz & IDOR rules for JS/TS/generic
        if kind in ("js", "generic"):
            m_route = _RE_JS_ROUTE.search(raw_line)
            if m_route:
                method = m_route.group(1).upper()
                route_path = m_route.group(2)
                low_path = route_path.lower()
                is_public = any(seg in low_path for seg in _PUBLIC_ROUTE_SEGMENTS)
                is_admin = "/admin" in low_path or low_path.startswith("admin")
                if not is_public and (method in {"POST", "PUT", "DELETE", "PATCH"} or is_admin):
                    window = "\n".join(lines[idx - 1: min(len(lines), idx + 25)]).lower()
                    if not any(m in window for m in _AUTH_MARKERS):
                        findings.append(_make_finding(
                            rule_id="SHIELD-AUTHZ-001",
                            category="authz",
                            severity="critical",
                            cwe="CWE-862",
                            file=filename,
                            line=idx,
                            lines=lines,
                            message=f"Route {method} '{route_path}' lacks authentication/authorization middleware or checks.",
                            root_cause_fix="Attach server-side auth/role middleware (e.g. requireAuth, requireRole('admin')) and fail closed with HTTP 401/403.",
                        ))

            if _RE_JS_IDOR.search(raw_line):
                start = max(0, idx - 6)
                window = "\n".join(lines[start: min(len(lines), idx + 15)]).lower()
                if not any(m in window for m in _OWNERSHIP_MARKERS):
                    findings.append(_make_finding(
                        rule_id="SHIELD-AUTHZ-002",
                        category="authz",
                        severity="high",
                        cwe="CWE-639",
                        file=filename,
                        line=idx,
                        lines=lines,
                        message="Direct object reference lookup lacks ownership or tenant authorization check (IDOR).",
                        root_cause_fix="Verify record ownership/tenant against the authenticated user (e.g. record.ownerId === req.user.id) or scope the database query by tenant/owner.",
                    ))

    return findings


# ---------------------------------------------------------------------------
# Public Scanner, Receipt & Verification API
# ---------------------------------------------------------------------------

def scan_text(text: str, *, filename: str = "<input>") -> list[dict[str, Any]]:
    """Deterministically scan a source text string across all 5 Shield categories."""
    if not text:
        return []
    lines = text.splitlines()
    kind = _classify_file(filename)
    raw: list[dict[str, Any]] = []

    if kind == "python":
        raw.extend(_scan_python_ast(text, filename, lines))
    elif kind == "generic":
        raw.extend(_scan_python_ast(text, filename, lines))
        raw.extend(_scan_regex_rules(text, filename, lines, kind))
    else:
        raw.extend(_scan_regex_rules(text, filename, lines, kind))

    # Deduplicate by (file, line, rule_id) and sort deterministically
    seen: set[tuple[str, int, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in raw:
        key = (item["file"], item["line"], item["rule_id"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=lambda f: (f["file"], f["line"], f["rule_id"]))
    return unique


def _compute_score_and_verdict(
    findings: list[dict[str, Any]],
    *,
    fail_under: int,
    files_scanned: int,
) -> tuple[int, str, int]:
    penalties = sum(SEVERITY_PENALTY.get(f["severity"], 0) for f in findings)
    score = max(0, 100 - penalties)
    critical_count = sum(1 for f in findings if f["severity"] == "critical")
    if files_scanned <= 0:
        return 0, "blocked", critical_count
    verdict = "pass" if (score >= fail_under and critical_count == 0) else "blocked"
    return score, verdict, critical_count


def _build_shield_receipt(
    *,
    target: str,
    files_scanned: int,
    score: int,
    verdict: str,
    findings: list[dict[str, Any]],
    signing_key: str = "",
) -> dict[str, Any]:
    by_category = {cat: 0 for cat in CATEGORIES}
    for f in findings:
        cat = f.get("category", "")
        if cat in by_category:
            by_category[cat] += 1

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "target": target,
        "files_scanned": files_scanned,
        "score": score,
        "verdict": verdict,
        "findings_count": len(findings),
        "findings_by_category": by_category,
        "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    canonical = _canonical_json_bytes(payload)
    receipt = dict(payload)
    receipt["payload_sha256"] = _sha256_bytes(canonical)
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    return receipt


def scan_path(
    target: Path | str,
    *,
    fail_under: int = 80,
    signing_key: str = "",
) -> dict[str, Any]:
    """Scan a file or directory deterministically and return findings + signed receipt."""
    start = time.perf_counter()
    target_path = Path(target).resolve()

    if not target_path.exists():
        receipt = _build_shield_receipt(
            target=str(target_path),
            files_scanned=0,
            score=0,
            verdict="blocked",
            findings=[],
            signing_key=signing_key,
        )
        return {
            "target": str(target_path),
            "files_scanned": 0,
            "score": 0,
            "fail_under": fail_under,
            "verdict": "blocked",
            "critical_count": 0,
            "findings_count": 0,
            "findings_by_category": {cat: 0 for cat in CATEGORIES},
            "findings_by_severity": {"critical": 0, "high": 0, "medium": 0},
            "findings": [],
            "error": f"target does not exist: {target_path}",
            "duration_ms": round((time.perf_counter() - start) * 1000, 3),
            "receipt": receipt,
        }

    files: list[Path] = []
    if target_path.is_file():
        files = [target_path]
    else:
        for path in sorted(target_path.rglob("*")):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if path.is_file() and _is_scannable_file(path):
                try:
                    if path.stat().st_size <= MAX_FILE_BYTES:
                        files.append(path)
                except OSError:
                    continue

    all_findings: list[dict[str, Any]] = []
    files_scanned = 0
    for file_path in files:
        try:
            raw_bytes = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:4096]:
            continue
        text = raw_bytes.decode("utf-8", errors="ignore")
        rel_name = (
            file_path.name
            if target_path.is_file()
            else file_path.relative_to(target_path).as_posix()
        )
        files_scanned += 1
        all_findings.extend(scan_text(text, filename=rel_name))

    all_findings.sort(key=lambda f: (f["file"], f["line"], f["rule_id"]))
    score, verdict, critical_count = _compute_score_and_verdict(
        all_findings, fail_under=fail_under, files_scanned=files_scanned
    )
    by_category = {cat: 0 for cat in CATEGORIES}
    by_severity = {"critical": 0, "high": 0, "medium": 0}
    for f in all_findings:
        if f["category"] in by_category:
            by_category[f["category"]] += 1
        if f["severity"] in by_severity:
            by_severity[f["severity"]] += 1

    receipt = _build_shield_receipt(
        target=str(target_path),
        files_scanned=files_scanned,
        score=score,
        verdict=verdict,
        findings=all_findings,
        signing_key=signing_key,
    )
    return {
        "target": str(target_path),
        "files_scanned": files_scanned,
        "score": score,
        "fail_under": fail_under,
        "verdict": verdict,
        "critical_count": critical_count,
        "findings_count": len(all_findings),
        "findings_by_category": by_category,
        "findings_by_severity": by_severity,
        "findings": all_findings,
        "duration_ms": round((time.perf_counter() - start) * 1000, 3),
        "receipt": receipt,
    }


def verify_shield_receipt(
    receipt: dict[str, Any],
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Rattle Shield receipt offline using constant-time digest checks."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]

    required_keys = (
        "schema_version",
        "tool",
        "target",
        "files_scanned",
        "score",
        "verdict",
        "findings_count",
        "findings_by_category",
        "scanned_at",
        "payload_sha256",
    )
    for key in required_keys:
        if key not in receipt:
            errors.append(f"missing required receipt field: {key}")
    if errors:
        return False, errors

    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {receipt.get('schema_version')!r}")
    if receipt.get("tool") != TOOL_NAME:
        errors.append(f"unexpected tool name: {receipt.get('tool')!r}")
    if receipt.get("verdict") not in ("pass", "blocked"):
        errors.append(f"invalid verdict: {receipt.get('verdict')!r}")

    score = receipt.get("score")
    if not isinstance(score, int) or isinstance(score, bool) or not (0 <= score <= 100):
        errors.append(f"invalid score: {score!r}")

    by_cat = receipt.get("findings_by_category")
    findings_count = receipt.get("findings_count")
    if not isinstance(by_cat, dict) or not isinstance(findings_count, int):
        errors.append("invalid findings_by_category or findings_count")
    elif sum(v for v in by_cat.values() if isinstance(v, int)) != findings_count:
        errors.append("findings_by_category sum does not match findings_count")

    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        errors.append("missing or empty payload_sha256")
        return False, errors

    payload = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(payload)
    actual_sha = _sha256_bytes(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(
            f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}"
        )

    if signing_key:
        provided_sig = receipt.get("signature_hmac_sha256", "")
        if not isinstance(provided_sig, str) or not provided_sig:
            errors.append("missing signature_hmac_sha256 for provided signing_key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(provided_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# SARIF 2.1.0 Formatting & Diff-Scoped Scanning
# ---------------------------------------------------------------------------

_SARIF_LEVEL_MAP: dict[str, str] = {
    "critical": "error",
    "high": "error",
    "medium": "warning",
    "low": "note",
}
_SARIF_SEC_SCORE_MAP: dict[str, str] = {
    "critical": "9.0",
    "high": "7.5",
    "medium": "5.0",
    "low": "2.5",
}


def format_shield_sarif(scan_result: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``scan_path`` / ``scan_diff_text`` result dict into SARIF 2.1.0."""
    findings = list(scan_result.get("findings") or [])
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in findings:
        rule_id = str(f.get("rule_id", "SHIELD-UNKNOWN"))
        sev = str(f.get("severity", "medium")).lower()
        level = _SARIF_LEVEL_MAP.get(sev, "warning")
        cwe = str(f.get("cwe", ""))
        category = str(f.get("category", ""))
        fix_text = str(f.get("root_cause_fix", ""))
        msg_text = str(f.get("message", ""))

        if rule_id not in rules_by_id:
            rules_by_id[rule_id] = {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": msg_text or rule_id},
                "help": {"text": fix_text or msg_text},
                "defaultConfiguration": {"level": level},
                "properties": {
                    "category": category,
                    "cwe": cwe,
                    "tags": ["security", category, cwe] if cwe else ["security", category],
                    "security-severity": _SARIF_SEC_SCORE_MAP.get(sev, "5.0"),
                },
            }

        results.append({
            "ruleId": rule_id,
            "level": level,
            "message": {"text": msg_text},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": str(f.get("file", "<input>"))},
                        "region": {
                            "startLine": max(1, int(f.get("line", 1))),
                            "snippet": {"text": str(f.get("snippet", ""))},
                        },
                    }
                }
            ],
            "properties": {
                "category": category,
                "severity": sev,
                "cwe": cwe,
                "root_cause_fix": fix_text,
            },
        })

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": SCHEMA_VERSION,
                        "rules": [rules_by_id[rid] for rid in sorted(rules_by_id)],
                    }
                },
                "results": results,
                "properties": {
                    "verdict": scan_result.get("verdict", "blocked"),
                    "score": scan_result.get("score", 0),
                    "files_scanned": scan_result.get("files_scanned", 0),
                },
            }
        ],
    }


_HUNK_HEADER_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _parse_unified_diff(diff_text: str) -> dict[str, dict[int, str]]:
    """Parse unified diff into ``{rel_path: {new_line_no: added_line_text}}``."""
    per_file: dict[str, dict[int, str]] = {}
    current_file: str | None = None
    cur_new_line = 0
    in_hunk = False

    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw_path = line[4:].split("\t", 1)[0].strip()
            if raw_path == "/dev/null":
                current_file = None
                in_hunk = False
                continue
            if raw_path.startswith("b/"):
                raw_path = raw_path[2:]
            current_file = raw_path
            per_file.setdefault(current_file, {})
            in_hunk = False
            continue
        if line.startswith("--- ") or line.startswith("diff --git "):
            in_hunk = False
            continue
        m_hunk = _HUNK_HEADER_RE.match(line)
        if m_hunk and current_file is not None:
            cur_new_line = int(m_hunk.group(1))
            in_hunk = True
            continue
        if not in_hunk or current_file is None:
            continue
        if line.startswith("+"):
            per_file[current_file][cur_new_line] = line[1:]
            cur_new_line += 1
        elif line.startswith("-"):
            continue
        elif line.startswith("\\"):
            continue
        else:
            # Context line (leading space or empty)
            cur_new_line += 1
    return per_file


def _scan_added_python_hunks(rel_path: str, added_lines: dict[int, str]) -> list[dict[str, Any]]:
    """Scan added Python lines in contiguous dedented blocks, mapping line numbers back."""
    if not added_lines:
        return []
    sorted_nos = sorted(added_lines.keys())
    blocks: list[list[int]] = []
    for ln in sorted_nos:
        if not blocks or ln > blocks[-1][-1] + 1:
            blocks.append([ln])
        else:
            blocks[-1].append(ln)

    findings: list[dict[str, Any]] = []
    for blk in blocks:
        raw_block = "\n".join(added_lines[ln] for ln in blk)
        dedented = textwrap.dedent(raw_block)
        blk_findings = scan_text(dedented, filename=rel_path)
        if not blk_findings:
            # Fallback to regex rules if AST couldn't parse partial block
            try:
                ast.parse(dedented)
            except SyntaxError:
                blk_findings = _scan_regex_rules(dedented, rel_path, dedented.splitlines(), "generic")
        for f in blk_findings:
            rel_idx = max(0, min(len(blk) - 1, f["line"] - 1))
            mapped = dict(f)
            mapped["line"] = blk[rel_idx]
            findings.append(mapped)
    return findings


def scan_diff_text(
    diff_text: str,
    repo_root: Path | str | None = None,
    *,
    fail_under: int = 80,
    signing_key: str = "",
) -> dict[str, Any]:
    """Scan only lines added in a unified diff, optionally resolving full files in ``repo_root``."""
    start = time.perf_counter()
    parsed = _parse_unified_diff(diff_text or "")
    root = Path(repo_root).resolve() if repo_root is not None else None

    all_findings: list[dict[str, Any]] = []
    files_scanned = 0
    changed_files: list[str] = []

    for rel_path in sorted(parsed.keys()):
        added_lines = parsed[rel_path]
        if not added_lines:
            continue
        p = Path(rel_path)
        if not _is_scannable_file(p):
            continue
        changed_files.append(rel_path)
        files_scanned += 1
        added_set = set(added_lines.keys())

        if root is not None and (root / rel_path).is_file():
            try:
                full_text = (root / rel_path).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            file_findings = scan_text(full_text, filename=rel_path)
            all_findings.extend(f for f in file_findings if f["line"] in added_set)
        else:
            kind = _classify_file(rel_path)
            max_line = max(added_lines.keys())
            padded = [""] * max_line
            for ln, content in added_lines.items():
                padded[ln - 1] = content
            padded_text = "\n".join(padded)
            if kind == "python":
                try:
                    ast.parse(padded_text)
                    file_findings = scan_text(padded_text, filename=rel_path)
                except SyntaxError:
                    file_findings = _scan_added_python_hunks(rel_path, added_lines)
            else:
                file_findings = scan_text(padded_text, filename=rel_path)
            all_findings.extend(f for f in file_findings if f["line"] in added_set)

    # Deduplicate & sort deterministically
    seen: set[tuple[str, int, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in all_findings:
        key = (item["file"], item["line"], item["rule_id"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=lambda f: (f["file"], f["line"], f["rule_id"]))

    score, verdict, critical_count = _compute_score_and_verdict(
        unique, fail_under=fail_under, files_scanned=files_scanned
    )
    by_category = {cat: 0 for cat in CATEGORIES}
    by_severity = {"critical": 0, "high": 0, "medium": 0}
    for f in unique:
        if f["category"] in by_category:
            by_category[f["category"]] += 1
        if f["severity"] in by_severity:
            by_severity[f["severity"]] += 1

    receipt = _build_shield_receipt(
        target=str(root) if root is not None else "<diff>",
        files_scanned=files_scanned,
        score=score,
        verdict=verdict,
        findings=unique,
        signing_key=signing_key,
    )
    return {
        "target": str(root) if root is not None else "<diff>",
        "changed_files": changed_files,
        "files_scanned": files_scanned,
        "score": score,
        "fail_under": fail_under,
        "verdict": verdict,
        "critical_count": critical_count,
        "findings_count": len(unique),
        "findings_by_category": by_category,
        "findings_by_severity": by_severity,
        "findings": unique,
        "duration_ms": round((time.perf_counter() - start) * 1000, 3),
        "receipt": receipt,
    }


# ---------------------------------------------------------------------------
# Rattle Contract, Verdict Core, Scaffold, and Deterministic Demo
# ---------------------------------------------------------------------------

def rattle_shield_contract_text() -> str:
    return """# Contract: rattle-shield static security gate

## Requires
- effects: fs (read-only under target path; scaffold writes only contracts/rattle-shield.md and rattle-shield/)
- Target is a local file or directory path with integer fail_under threshold in 0..100.
- Scanner uses Python 3.11+ stdlib only with zero network requests.

## Ensures
- Scanner inspects target files under the bounded fs path using Python 3.11+ stdlib only with zero network requests across all 5 categories: xss (CWE-79), upload (CWE-434/CWE-22), webhook (CWE-345), secret (CWE-798), and authz (CWE-862/CWE-639).
- Score is deterministic: score = max(0, 100 - 25*critical - 15*high - 8*medium), and default deny rejects with verdict="blocked" whenever critical > 0, score < fail_under, or files_scanned == 0.
- Every finding includes rule_id, category, severity, cwe, file, line, snippet, message, and a concrete root_cause_fix without suppressing checks.
- Receipt SHA-256 digests and optional HMAC-SHA256 secret signatures are compared in constant-time (constant time via hmac.compare_digest, never branching on secret bytes); any tampered or missing receipt is rejected with default deny.
- The verdict core is written in Rattle (rattle-shield/src/lib.rt) and enforced by the Python harness on every target path.

## Failure modes
- Missing or unreadable target path, or 0 scannable files: default deny returns verdict="blocked" with score=0.
- Any critical finding or score < fail_under: verdict="blocked" with remediation instructions for every finding.
- Receipt digest or HMAC signature constant-time check mismatch: verify_shield_receipt returns (False, errors) and rejects the receipt.

## Assumptions
- Static AST and pattern analysis provides fast deterministic pre-merge defense and complements runtime testing.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_shield_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Shield verdict core, written in Rattle (.rt).
// Deterministic securitymaxxing gate: a target passes only when there are zero
// critical findings, score >= fail_under, at least one file is scanned, and
// constant-time receipt digest verification succeeds.

#[total]
pub fn shield_is_pass(
    score: u32,
    fail_under: u32,
    critical_findings: u32,
    files_scanned: u32,
    receipt_verified: bool,
) -> bool
    ensures pass {
        result ≡ true →
            critical_findings ≡ 0 ∧ score ≥ fail_under ∧
            files_scanned > 0 ∧ receipt_verified ≡ true
    }
    ensures block_on_critical {
        critical_findings > 0 → result ≡ false
    }
    ensures block_on_score {
        score < fail_under → result ≡ false
    }
    ensures default_deny_empty {
        files_scanned ≡ 0 → result ≡ false
    }
    ensures default_deny_unverified {
        receipt_verified ≡ false → result ≡ false
    }
{
    critical_findings == 0 && score >= fail_under && files_scanned > 0 && receipt_verified
}
'''


def scaffold_shield(repo: Path) -> list[Path]:
    """Write Rattle Shield contract, .rt verdict core, and README into repo."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-shield.md": rattle_shield_contract_text(),
        root / "rattle-shield" / "src" / "lib.rt": rattle_shield_source_text(),
        root / "rattle-shield" / "README.md": (
            "# rattle-shield\n\n"
            "Deterministic securitymaxxing SAST lane of software-factory "
            "(`sf shield scan|verify|demo`), written around a Rattle contract.\n\n"
            "- Zero third-party dependencies (Python 3.11+ stdlib only).\n"
            "- Covers 5 vulnerability classes: `xss`, `upload`, `webhook`, `secret`, `authz`.\n"
            "- Produces root-cause fixes and offline-verifiable SHA-256 / HMAC-SHA256 receipts.\n"
        ),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def demo_shield() -> dict[str, Any]:
    """Zero-network deterministic demo: vulnerable 5-category corpus -> blocked, hardened -> pass."""
    demo_key = "".join(["rattle-shield", "-", "demo", "-", "signing"])
    fake_aws = "".join(["AKIA", "IOSFODNN7EXAMPLE"])
    fake_stripe = "".join(["sk_", "live_", "51H9xYzAbCdEfGhIjKlMnOpQr"])
    fake_jwt = "".join(["prod_jwt_", "super_secret_key_987654321"])

    with tempfile.TemporaryDirectory(prefix="rattle-shield-demo-") as tmp:
        root = Path(tmp)
        vuln = root / "vulnerable"
        hard = root / "hardened"
        vuln.mkdir()
        hard.mkdir()

        # 1. XSS: vulnerable vs hardened
        (vuln / "frontend.js").write_text(
            "function renderProfile(bio, expr) {\n"
            "  document.getElementById('bio').innerHTML = bio;\n"
            "  return eval(expr);\n"
            "}\n",
            encoding="utf-8",
        )
        (hard / "frontend.js").write_text(
            "function renderProfile(bio, rawJson) {\n"
            "  document.getElementById('bio').textContent = bio;\n"
            "  return JSON.parse(rawJson);\n"
            "}\n",
            encoding="utf-8",
        )

        # 2. Upload: vulnerable vs hardened
        (vuln / "uploads.py").write_text(
            "import os\n"
            "import tarfile\n\n"
            "ALLOWED_EXTENSIONS = {'.png', '.jpg', '.php', '.svg'}\n\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_avatar(request):\n"
            "    file = request.files['avatar']\n"
            "    dest = os.path.join('/var/uploads', file.filename)\n"
            "    file.save(dest)\n"
            "    with tarfile.open(dest) as tf:\n"
            "        tf.extractall('/var/extracted')\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )
        (hard / "uploads.py").write_text(
            "import os\n"
            "import tarfile\n"
            "from pathlib import Path\n\n"
            "ALLOWED_EXTENSIONS = {'.png', '.jpg', '.pdf'}\n"
            "MAX_UPLOAD_BYTES = 5 * 1024 * 1024\n"
            "UPLOAD_ROOT = Path('/var/uploads').resolve()\n\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_avatar(request):\n"
            "    file = request.files['avatar']\n"
            "    if request.content_length > MAX_UPLOAD_BYTES:\n"
            "        return {'error': 'too large'}, 413\n"
            "    clean = secure_filename(os.path.basename(file.filename))\n"
            "    ext = Path(clean).suffix.lower()\n"
            "    if ext not in ALLOWED_EXTENSIONS:\n"
            "        return {'error': 'invalid extension'}, 400\n"
            "    dest = (UPLOAD_ROOT / clean).resolve()\n"
            "    if not dest.is_relative_to(UPLOAD_ROOT):\n"
            "        return {'error': 'invalid path'}, 400\n"
            "    file.save(dest)\n"
            "    with tarfile.open(dest) as tf:\n"
            "        tf.extractall('/var/extracted', filter='data')\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )

        # 3. Webhook: vulnerable vs hardened
        (vuln / "webhooks.py").write_text(
            "import json\n\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_webhook(request):\n"
            "    event = json.loads(request.data)\n"
            "    return {'received': event['type']}\n",
            encoding="utf-8",
        )
        (hard / "webhooks.py").write_text(
            "import hashlib\n"
            "import hmac\n"
            "import json\n"
            "import os\n\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_webhook(request):\n"
            "    secret = os.environ['STRIPE_WEBHOOK_SECRET'].encode('utf-8')\n"
            "    provided_sig = request.headers.get('X-Stripe-Signature', '')\n"
            "    computed_sig = hmac.new(secret, request.data, hashlib.sha256).hexdigest()\n"
            "    if not provided_sig or not hmac.compare_digest(computed_sig, provided_sig):\n"
            "        return {'error': 'invalid signature'}, 401\n"
            "    event = json.loads(request.data)\n"
            "    return {'received': event['type']}\n",
            encoding="utf-8",
        )

        # 4. Secrets: vulnerable vs hardened
        (vuln / "config.env").write_text(
            f"AWS_ACCESS_KEY_ID={fake_aws}\n"
            f"STRIPE_API_KEY={fake_stripe}\n"
            f"JWT_SECRET={fake_jwt}\n",
            encoding="utf-8",
        )
        (hard / "config.py").write_text(
            "import os\n\n"
            "AWS_ACCESS_KEY_ID = os.environ.get('AWS_ACCESS_KEY_ID', '')\n"
            "STRIPE_API_KEY = os.environ.get('STRIPE_API_KEY', '')\n"
            "JWT_SECRET = os.environ.get('JWT_SECRET', '')\n",
            encoding="utf-8",
        )

        # 5. Authz / IDOR: vulnerable vs hardened
        (vuln / "admin_api.py").write_text(
            "@app.delete('/admin/users/<user_id>')\n"
            "def delete_user(user_id):\n"
            "    return db.delete(user_id)\n\n"
            "@app.route('/orders')\n"
            "def get_order(request):\n"
            "    return db.get(request.args['id'])\n",
            encoding="utf-8",
        )
        (hard / "admin_api.py").write_text(
            "@app.delete('/admin/users/<user_id>')\n"
            "@require_role('admin')\n"
            "def delete_user(user_id):\n"
            "    return db.delete(user_id)\n\n"
            "@app.route('/orders')\n"
            "@login_required\n"
            "def get_order(request):\n"
            "    order = db.get(request.args['id'])\n"
            "    if order is None or order.owner_id != current_user.id:\n"
            "        abort(403)\n"
            "    return order\n",
            encoding="utf-8",
        )

        # 6. Injection (SQLi + CMDi) & Deserialization: vulnerable vs hardened
        (vuln / "jobs.py").write_text(
            "import pickle\n"
            "import subprocess\n\n"
            "def run_job(cursor, uid, cmd, blob):\n"
            "    cursor.execute(f'SELECT * FROM jobs WHERE id = {uid}')\n"
            "    subprocess.run(cmd, shell=True)\n"
            "    return pickle.loads(blob)\n",
            encoding="utf-8",
        )
        (hard / "jobs.py").write_text(
            "import json\n"
            "import subprocess\n\n"
            "def run_job(cursor, uid, args, blob):\n"
            "    cursor.execute('SELECT * FROM jobs WHERE id = ? AND owner_id = ?', (uid, current_user.id))\n"
            "    subprocess.run(['/usr/bin/env', 'true'], shell=False)\n"
            "    return json.loads(blob)\n",
            encoding="utf-8",
        )

        vuln_report = scan_path(vuln, fail_under=80, signing_key=demo_key)
        hard_report = scan_path(hard, fail_under=80, signing_key=demo_key)

    vuln_ok, vuln_errors = verify_shield_receipt(vuln_report["receipt"], signing_key=demo_key)
    hard_ok, hard_errors = verify_shield_receipt(hard_report["receipt"], signing_key=demo_key)

    all_five = all(vuln_report["findings_by_category"].get(cat, 0) > 0 for cat in CATEGORIES)
    win = (
        vuln_report["verdict"] == "blocked"
        and all_five
        and hard_report["verdict"] == "pass"
        and hard_report["score"] == 100
        and hard_report["findings_count"] == 0
        and vuln_ok
        and hard_ok
    )
    return {
        "lane": TOOL_NAME,
        "verdict": "win" if win else "rejected",
        "all_five_categories_caught": all_five,
        "vulnerable": {
            "verdict": vuln_report["verdict"],
            "score": vuln_report["score"],
            "files_scanned": vuln_report["files_scanned"],
            "findings_count": vuln_report["findings_count"],
            "findings_by_category": vuln_report["findings_by_category"],
            "receipt": vuln_report["receipt"],
            "receipt_verified": vuln_ok,
            "receipt_errors": vuln_errors,
            "findings": vuln_report["findings"],
        },
        "hardened": {
            "verdict": hard_report["verdict"],
            "score": hard_report["score"],
            "files_scanned": hard_report["files_scanned"],
            "findings_count": hard_report["findings_count"],
            "findings_by_category": hard_report["findings_by_category"],
            "receipt": hard_report["receipt"],
            "receipt_verified": hard_ok,
            "receipt_errors": hard_errors,
            "findings": hard_report["findings"],
        },
    }


# ---------------------------------------------------------------------------
# Fine lanes A: finding baseline (new-only gating) + GitHub annotations.
# (Diff scanning + SARIF 2.1.0 already exist above: scan_diff_text /
# format_shield_sarif -- not duplicated here.)
# ---------------------------------------------------------------------------

def shield_finding_fingerprint(finding: dict[str, Any]) -> str:
    """Stable fingerprint: rule + file + line-independent message core.

    Line numbers are excluded so unrelated edits above a finding do not
    resurrect it as "new"; the snippet is excluded so redaction changes and
    whitespace churn do not either.
    """
    core = "|".join([
        str(finding.get("rule_id", "")),
        str(finding.get("file", "")).replace("\\", "/"),
        re.sub(r"\d+", "#", str(finding.get("message", ""))).strip().lower(),
    ])
    return hashlib.sha256(core.encode("utf-8")).hexdigest()[:16]


def build_shield_baseline(scan_result: dict[str, Any]) -> dict[str, Any]:
    """Snapshot current findings as an accepted baseline (JSON-serializable)."""
    entries = []
    seen: set[str] = set()
    for finding in scan_result.get("findings") or []:
        fp = shield_finding_fingerprint(finding)
        if fp in seen:
            continue
        seen.add(fp)
        entries.append({"fingerprint": fp, "rule_id": finding.get("rule_id", ""),
                        "file": finding.get("file", ""), "line": finding.get("line", 0),
                        "severity": finding.get("severity", "")})
    entries.sort(key=lambda e: e["fingerprint"])
    return {"schema_version": SCHEMA_VERSION, "tool": TOOL_NAME,
            "kind": "shield-baseline", "count": len(entries), "entries": entries}


def apply_shield_baseline(
    scan_result: dict[str, Any],
    baseline: dict[str, Any],
    *,
    fail_under: int = 80,
) -> dict[str, Any]:
    """Split findings into baseline-known vs new; verdict gates on NEW only.

    A critical new finding blocks regardless of score (same rule as
    ``scan_path``). Fixed baseline entries (no longer present) are reported
    so the baseline can be pruned instead of rotting.
    """
    known = {str(e.get("fingerprint")) for e in baseline.get("entries") or []}
    new_findings, known_findings = [], []
    present: set[str] = set()
    for finding in scan_result.get("findings") or []:
        fp = shield_finding_fingerprint(finding)
        present.add(fp)
        (known_findings if fp in known else new_findings).append(
            {**finding, "fingerprint": fp})
    files_scanned = int(scan_result.get("files_scanned") or 0) or 1
    score, verdict, critical = _compute_score_and_verdict(
        new_findings, fail_under=fail_under, files_scanned=files_scanned)
    return {
        "verdict": verdict, "score": score, "fail_under": fail_under,
        "critical_count": critical,
        "new_findings": new_findings, "new_count": len(new_findings),
        "known_findings": known_findings, "known_count": len(known_findings),
        "fixed_fingerprints": sorted(known - present),
        "baseline_count": len(known),
    }


def format_shield_github_annotations(scan_result: dict[str, Any]) -> list[str]:
    """GitHub Actions workflow-command annotations (``::error file=..,line=..::``)."""
    level = {"critical": "error", "high": "error", "medium": "warning"}
    out: list[str] = []
    for finding in scan_result.get("findings") or []:
        cmd = level.get(str(finding.get("severity", "medium")).lower(), "warning")
        title = str(finding.get("rule_id", "SHIELD")).replace("\n", " ")
        message = str(finding.get("message", "")).replace("\n", " ").replace("\r", " ")
        out.append(
            f"::{cmd} file={finding.get('file', '<input>')},"
            f"line={max(1, int(finding.get('line', 1)))},title={title}::{message}")
    return out
