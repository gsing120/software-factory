import copy
import tempfile
import unittest
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.shield import (
    CATEGORIES,
    demo_shield,
    rattle_shield_contract_text,
    rattle_shield_source_text,
    scaffold_shield,
    scan_path,
    scan_text,
    verify_shield_receipt,
)

REQUIRED_FINDING_KEYS = {
    "rule_id",
    "category",
    "severity",
    "cwe",
    "file",
    "line",
    "snippet",
    "message",
    "root_cause_fix",
}


class ShieldScannerTests(unittest.TestCase):
    def _assert_finding_schema(self, findings: list[dict]) -> None:
        self.assertTrue(findings)
        for f in findings:
            self.assertTrue(REQUIRED_FINDING_KEYS.issubset(f.keys()), f"Missing keys in {f}")
            self.assertIn(f["category"], CATEGORIES)
            self.assertIn(f["severity"], ("critical", "high", "medium"))
            self.assertTrue(f["rule_id"].startswith("SHIELD-"))
            self.assertTrue(f["cwe"].startswith("CWE-"))
            self.assertGreaterEqual(f["line"], 1)
            self.assertTrue(f["root_cause_fix"].strip())

    # ------------------------------------------------------------------
    # 1. XSS (CWE-79)
    # ------------------------------------------------------------------
    def test_xss_detects_all_sinks_and_passes_hardened(self) -> None:
        js_vuln = (
            "el.innerHTML = userBio;\n"
            "box.outerHTML = raw;\n"
            "document.write(name);\n"
            "node.insertAdjacentHTML('beforeend', html);\n"
            "const view = <div dangerouslySetInnerHTML={{ __html: bio }} />;\n"
            "const fn = new Function('a', userCode);\n"
            "eval(expr);\n"
        )
        findings = scan_text(js_vuln, filename="ui.tsx")
        self._assert_finding_schema(findings)
        rule_ids = {f["rule_id"] for f in findings}
        self.assertIn("SHIELD-XSS-001", rule_ids)
        self.assertIn("SHIELD-XSS-002", rule_ids)
        self.assertIn("SHIELD-XSS-004", rule_ids)
        self.assertTrue(all(f["category"] == "xss" and f["cwe"] == "CWE-79" for f in findings))

        vue_jinja_vuln = (
            "<div v-html=\"userBio\"></div>\n"
            "<p>{{ bio | safe }}</p>\n"
        )
        tpl_findings = scan_text(vue_jinja_vuln, filename="profile.html")
        self._assert_finding_schema(tpl_findings)
        self.assertEqual({f["rule_id"] for f in tpl_findings}, {"SHIELD-XSS-002", "SHIELD-XSS-003"})

        py_vuln = (
            "from markupsafe import Markup\n"
            "def render(name):\n"
            "    out = Markup(f'<b>{name}</b>')\n"
            "    return eval(name)\n"
        )
        py_findings = scan_text(py_vuln, filename="views.py")
        self._assert_finding_schema(py_findings)
        self.assertEqual({f["rule_id"] for f in py_findings}, {"SHIELD-XSS-003", "SHIELD-XSS-004"})

        # Hardened root-cause fixed versions must produce 0 findings
        js_safe = (
            "el.textContent = userBio;\n"
            "const data = JSON.parse(rawJson);\n"
        )
        self.assertEqual(scan_text(js_safe, filename="ui.tsx"), [])

        tpl_safe = "<p>{{ bio }}</p>\n"
        self.assertEqual(scan_text(tpl_safe, filename="profile.html"), [])

        py_safe = (
            "import ast\n"
            "from markupsafe import Markup, escape\n"
            "def render(name):\n"
            "    out = Markup('<b>{}</b>').format(name)\n"
            "    static = Markup('<span>ok</span>')\n"
            "    return ast.literal_eval('123'), out, static, escape(name)\n"
        )
        self.assertEqual(scan_text(py_safe, filename="views.py"), [])

    # ------------------------------------------------------------------
    # 2. Insecure Uploads (CWE-434 / CWE-22)
    # ------------------------------------------------------------------
    def test_upload_detects_traversal_allowlist_extractall_and_missing_controls(self) -> None:
        py_vuln = (
            "import os\n"
            "import tarfile\n"
            "import zipfile\n\n"
            "ALLOWED_EXTENSIONS = {'.png', '.php', '.svg', '.exe', '.html'}\n\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_file(request):\n"
            "    f = request.files['doc']\n"
            "    dest = os.path.join('/uploads', f.filename)\n"
            "    f.save(dest)\n"
            "    with tarfile.open(dest) as tf:\n"
            "        tf.extractall('/tmp/out')\n"
            "    with zipfile.ZipFile(dest) as zf:\n"
            "        zf.extractall('/tmp/zip')\n"
        )
        findings = scan_text(py_vuln, filename="uploads.py")
        self._assert_finding_schema(findings)
        rule_ids = {f["rule_id"] for f in findings}
        self.assertIn("SHIELD-UPLOAD-001", rule_ids)
        self.assertIn("SHIELD-UPLOAD-002", rule_ids)
        self.assertIn("SHIELD-UPLOAD-003", rule_ids)
        self.assertTrue(all(f["category"] == "upload" for f in findings))

        # Upload handler with secure_filename but missing size limit & allowlist -> SHIELD-UPLOAD-004
        py_missing_limits = (
            "from werkzeug.utils import secure_filename\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_doc(request):\n"
            "    f = request.files['doc']\n"
            "    name = secure_filename(f.filename)\n"
            "    f.save('/uploads/' + name)\n"
        )
        limit_findings = scan_text(py_missing_limits, filename="uploads.py")
        self.assertEqual([f["rule_id"] for f in limit_findings], ["SHIELD-UPLOAD-004"])

        # JS unsanitized req.file.originalname + unconfigured multer()
        js_vuln = (
            "const upload = multer();\n"
            "app.post('/upload', requireAuth, (req, res) => {\n"
            "  const dest = path.join('/uploads', req.file.originalname);\n"
            "  res.json({ dest });\n"
            "});\n"
        )
        js_findings = scan_text(js_vuln, filename="upload.js")
        self.assertIn("SHIELD-UPLOAD-001", {f["rule_id"] for f in js_findings})
        self.assertIn("SHIELD-UPLOAD-004", {f["rule_id"] for f in js_findings})

        # Hardened Python upload handler -> 0 findings
        py_safe = (
            "import os\n"
            "import tarfile\n"
            "from pathlib import Path\n"
            "from werkzeug.utils import secure_filename\n\n"
            "ALLOWED_EXTENSIONS = {'.png', '.jpg', '.pdf'}\n"
            "MAX_UPLOAD_BYTES = 2 * 1024 * 1024\n"
            "UPLOAD_ROOT = Path('/var/uploads').resolve()\n\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_file(request):\n"
            "    f = request.files['doc']\n"
            "    if request.content_length > MAX_UPLOAD_BYTES:\n"
            "        return {'error': 'too large'}, 413\n"
            "    clean = secure_filename(os.path.basename(f.filename))\n"
            "    if Path(clean).suffix.lower() not in ALLOWED_EXTENSIONS:\n"
            "        return {'error': 'bad type'}, 400\n"
            "    dest = (UPLOAD_ROOT / clean).resolve()\n"
            "    if not dest.is_relative_to(UPLOAD_ROOT):\n"
            "        return {'error': 'invalid path'}, 400\n"
            "    f.save(dest)\n"
            "    with tarfile.open(dest) as tf:\n"
            "        tf.extractall('/tmp/out', filter='data')\n"
            "    return {'ok': True}\n"
        )
        self.assertEqual(scan_text(py_safe, filename="uploads.py"), [])

    # ------------------------------------------------------------------
    # 3. Unverified Webhooks (CWE-345)
    # ------------------------------------------------------------------
    def test_webhook_detects_unverified_and_non_constant_time(self) -> None:
        py_unverified = (
            "import json\n"
            "@app.post('/webhook/github')\n"
            "def github_webhook(request):\n"
            "    event = json.loads(request.data)\n"
            "    return {'event': event['action']}\n"
        )
        f_unverified = scan_text(py_unverified, filename="hooks.py")
        self._assert_finding_schema(f_unverified)
        self.assertEqual([f["rule_id"] for f in f_unverified], ["SHIELD-WEBHOOK-001"])
        self.assertEqual(f_unverified[0]["cwe"], "CWE-345")

        py_timing = (
            "import hashlib, hmac, os\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_webhook(request):\n"
            "    secret = os.environ['STRIPE_WEBHOOK_SECRET'].encode()\n"
            "    expected = hmac.new(secret, request.data, hashlib.sha256).hexdigest()\n"
            "    signature = request.headers.get('X-Stripe-Signature', '')\n"
            "    if signature == expected:\n"
            "        return {'ok': True}\n"
            "    return {'error': 'bad'}, 401\n"
        )
        f_timing = scan_text(py_timing, filename="hooks.py")
        self._assert_finding_schema(f_timing)
        self.assertEqual([f["rule_id"] for f in f_timing], ["SHIELD-WEBHOOK-002"])

        js_unverified = (
            "app.post('/webhook/stripe', (req, res) => {\n"
            "  processEvent(req.body);\n"
            "  res.sendStatus(200);\n"
            "});\n"
        )
        f_js = scan_text(js_unverified, filename="hooks.ts")
        self.assertEqual([f["rule_id"] for f in f_js], ["SHIELD-WEBHOOK-001"])

        # Hardened constant-time webhook handlers -> 0 findings
        py_safe = (
            "import hashlib, hmac, json, os\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_webhook(request):\n"
            "    secret = os.environ['STRIPE_WEBHOOK_SECRET'].encode()\n"
            "    expected = hmac.new(secret, request.data, hashlib.sha256).hexdigest()\n"
            "    signature = request.headers.get('X-Stripe-Signature', '')\n"
            "    if not signature or not hmac.compare_digest(expected, signature):\n"
            "        return {'error': 'unauthorized'}, 401\n"
            "    return {'ok': json.loads(request.data)['id']}\n"
        )
        self.assertEqual(scan_text(py_safe, filename="hooks.py"), [])

        js_safe = (
            "app.post('/webhook/stripe', (req, res) => {\n"
            "  const ok = crypto.timingSafeEqual(Buffer.from(computed), Buffer.from(provided));\n"
            "  if (!ok) return res.sendStatus(401);\n"
            "  res.sendStatus(200);\n"
            "});\n"
        )
        self.assertEqual(scan_text(js_safe, filename="hooks.ts"), [])

    # ------------------------------------------------------------------
    # 4. Hardcoded Secrets (CWE-798)
    # ------------------------------------------------------------------
    def test_secrets_detects_provider_tokens_and_literals_without_false_positives(self) -> None:
        aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
        gh_pat = "ghp_" + "1234567890abcdefghij123456"
        stripe_key = "sk_" + "live_" + "51H9xYzAbCdEfGhIjKlMn"
        wh_secret = "whsec_" + "a1b2c3d4e5f6g7h8i9j0"
        slack_tok = "xoxb-" + "123456789012-123456789012-abcdef"
        pem_hdr = "-----BEGIN " + "RSA " + "PRIVATE KEY-----"

        env_vuln = (
            f"AWS_ACCESS_KEY_ID={aws_key}\n"
            f"GITHUB_TOKEN={gh_pat}\n"
            f"STRIPE_KEY={stripe_key}\n"
            f"WEBHOOK_SECRET={wh_secret}\n"
            f"SLACK_TOKEN={slack_tok}\n"
            f"PRIVATE_KEY=\"{pem_hdr}\"\n"
            "JWT_SECRET=supersecretvalue12345\n"
        )
        findings = scan_text(env_vuln, filename=".env")
        self._assert_finding_schema(findings)
        self.assertEqual(len(findings), 7)
        self.assertEqual(sum(1 for f in findings if f["rule_id"] == "SHIELD-SECRET-001"), 6)
        self.assertEqual(sum(1 for f in findings if f["rule_id"] == "SHIELD-SECRET-002"), 1)
        # Raw AWS key must be redacted in finding snippet
        self.assertNotIn(aws_key, findings[0]["snippet"])

        py_literal = 'JWT_SECRET = "prod_jwt_signing_value_9988"\n'
        py_f = scan_text(py_literal, filename="settings.py")
        self.assertEqual([f["rule_id"] for f in py_f], ["SHIELD-SECRET-002"])

        # Clean env lookups and placeholders must NOT be flagged
        py_clean = (
            '"""Example docs: API_KEY = "changeme" or <placeholder>."""\n'
            "import os\n"
            "API_KEY = os.environ.get('API_KEY', '')\n"
            "JWT_SECRET = os.getenv('JWT_SECRET')\n"
            "EMPTY_SECRET = ''\n"
            "DOC_SECRET = '<YOUR_SECRET_HERE>'\n"
            "SAMPLE_PASSWORD = 'example_password_value'\n"
            "DEFAULT_PASSWORD = 'changeme_immediately'\n"
        )
        self.assertEqual(scan_text(py_clean, filename="settings.py"), [])

        js_clean = (
            "const API_KEY = process.env.API_KEY;\n"
            "const JWT_SECRET = '<placeholder>';\n"
        )
        self.assertEqual(scan_text(js_clean, filename="config.ts"), [])

    # ------------------------------------------------------------------
    # 5. Missing Authorization & IDOR (CWE-862 / CWE-639)
    # ------------------------------------------------------------------
    def test_authz_detects_unprotected_routes_and_idor_and_passes_hardened(self) -> None:
        py_vuln = (
            "@app.route('/items', methods=['POST'])\n"
            "def create_item(request):\n"
            "    return db.insert(request.json)\n\n"
            "@router.delete('/admin/users/{user_id}')\n"
            "def delete_user(user_id):\n"
            "    return db.delete(user_id)\n\n"
            "@app.route('/users/<user_id>')\n"
            "@login_required\n"
            "def get_profile(user_id):\n"
            "    return User.get(user_id)\n\n"
            "@app.route('/orders')\n"
            "@login_required\n"
            "def get_order(request):\n"
            "    return cursor.execute('SELECT * FROM orders WHERE id = ?', (request.args['id'],))\n"
        )
        findings = scan_text(py_vuln, filename="routes.py")
        self._assert_finding_schema(findings)
        rule_ids = [f["rule_id"] for f in findings]
        self.assertEqual(rule_ids.count("SHIELD-AUTHZ-001"), 2)
        self.assertEqual(rule_ids.count("SHIELD-AUTHZ-002"), 2)

        js_vuln = (
            "app.delete('/users/:id', (req, res) => {\n"
            "  res.json(db.get(req.params.id));\n"
            "});\n"
        )
        js_f = scan_text(js_vuln, filename="routes.js")
        self.assertIn("SHIELD-AUTHZ-001", {f["rule_id"] for f in js_f})
        self.assertIn("SHIELD-AUTHZ-002", {f["rule_id"] for f in js_f})

        # Hardened routes -> 0 findings
        py_safe = (
            "@app.route('/items', methods=['POST'])\n"
            "@login_required\n"
            "def create_item(request):\n"
            "    return db.insert(request.json)\n\n"
            "@router.delete('/admin/users/{user_id}')\n"
            "def delete_user(user_id, actor=Depends(get_current_user)):\n"
            "    require_role(actor, 'admin')\n"
            "    return db.delete(user_id)\n\n"
            "@app.route('/users/<user_id>')\n"
            "@login_required\n"
            "def get_profile(user_id):\n"
            "    record = User.get(user_id)\n"
            "    if record.owner_id != current_user.id:\n"
            "        abort(403)\n"
            "    return record\n\n"
            "@app.route('/orders')\n"
            "@login_required\n"
            "def get_order(request):\n"
            "    return cursor.execute(\n"
            "        'SELECT * FROM orders WHERE id = ? AND tenant_id = ?',\n"
            "        (request.args['id'], current_user.tenant_id),\n"
            "    )\n"
        )
        self.assertEqual(scan_text(py_safe, filename="routes.py"), [])

        js_safe = (
            "app.delete('/users/:id', requireAuth, (req, res) => {\n"
            "  const rec = db.get(req.params.id);\n"
            "  if (rec.ownerId !== req.user.id) return res.sendStatus(403);\n"
            "  res.json({ deleted: true });\n"
            "});\n"
        )
        self.assertEqual(scan_text(js_safe, filename="routes.js"), [])

    # ------------------------------------------------------------------
    # 6. Scoring, Default Deny, Receipt Verification & Tamper Detection
    # ------------------------------------------------------------------
    def test_scoring_and_receipt_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Single critical finding -> score 75, blocked even with fail_under=50
            (root / "bad.js").write_text("eval(userInput);\n", encoding="utf-8")
            rep = scan_path(root, fail_under=50, signing_key="unit-test-secret")
            self.assertEqual(rep["score"], 75)
            self.assertEqual(rep["verdict"], "blocked")
            self.assertEqual(rep["critical_count"], 1)

            receipt = rep["receipt"]
            self.assertEqual(receipt["schema_version"], "1.0")
            self.assertEqual(receipt["tool"], "rattle-shield")

            ok, errs = verify_shield_receipt(receipt)
            self.assertTrue(ok, errs)
            ok_signed, errs_signed = verify_shield_receipt(receipt, signing_key="unit-test-secret")
            self.assertTrue(ok_signed, errs_signed)

            # Wrong signing key must fail
            ok_wrong, errs_wrong = verify_shield_receipt(receipt, signing_key="wrong-key")
            self.assertFalse(ok_wrong)
            self.assertTrue(any("signature_hmac_sha256" in e for e in errs_wrong))

            # Tampered score must fail SHA-256 verification
            tampered = copy.deepcopy(receipt)
            tampered["score"] = 100
            tampered["verdict"] = "pass"
            ok_tampered, errs_tampered = verify_shield_receipt(tampered)
            self.assertFalse(ok_tampered)
            self.assertTrue(any("payload_sha256" in e for e in errs_tampered))

            # Non-existent path -> default deny blocked
            missing = scan_path(root / "does-not-exist")
            self.assertEqual(missing["verdict"], "blocked")
            self.assertEqual(missing["score"], 0)
            self.assertEqual(missing["files_scanned"], 0)
            self.assertTrue(verify_shield_receipt(missing["receipt"])[0])

    def test_self_scan_shield_module_has_zero_false_positives(self) -> None:
        shield_path = Path(__file__).resolve().parent.parent / "software_factory" / "shield.py"
        report = scan_path(shield_path)
        self.assertEqual(report["verdict"], "pass", report["findings"])
        self.assertEqual(report["score"], 100)
        self.assertEqual(report["findings_count"], 0)

    # ------------------------------------------------------------------
    # 7. Scaffold, Contract Guard, and Deterministic Demo
    # ------------------------------------------------------------------
    def test_scaffold_and_rattle_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            written = scaffold_shield(root)
            self.assertEqual(len(written), 3)
            self.assertTrue((root / "contracts" / "rattle-shield.md").is_file())
            self.assertTrue((root / "rattle-shield" / "src" / "lib.rt").is_file())
            self.assertTrue((root / "rattle-shield" / "README.md").is_file())
            # Second call is idempotent
            self.assertEqual(scaffold_shield(root), [])

            gate = check_rattle_contracts(root)
            self.assertTrue(gate.passed, gate.output_tail)

        contract = rattle_shield_contract_text()
        self.assertIn("effects: fs", contract)
        self.assertIn("default deny", contract)
        self.assertIn("constant-time", contract)
        self.assertIn("@assumed(review-by: 2027-01-20)", contract)

        rt_src = rattle_shield_source_text()
        self.assertIn("#[total]", rt_src)
        self.assertIn("ensures", rt_src)
        for bad in ("unproved", "axioms", "TODO", "FIXME"):
            self.assertNotIn(bad, rt_src)

        repo_root = Path(__file__).resolve().parent.parent
        repo_gate = check_rattle_contracts(repo_root)
        self.assertTrue(repo_gate.passed, repo_gate.output_tail)

    def test_demo_shield_blocks_vulnerable_and_passes_hardened(self) -> None:
        result = demo_shield()
        self.assertEqual(result["verdict"], "win")
        self.assertTrue(result["all_five_categories_caught"])
        self.assertEqual(result["vulnerable"]["verdict"], "blocked")
        self.assertTrue(result["vulnerable"]["receipt_verified"])
        for cat in CATEGORIES:
            self.assertGreater(result["vulnerable"]["findings_by_category"][cat], 0, f"missing {cat}")

        self.assertEqual(result["hardened"]["verdict"], "pass")
        self.assertEqual(result["hardened"]["score"], 100)
        self.assertEqual(result["hardened"]["findings_count"], 0)
        self.assertTrue(result["hardened"]["receipt_verified"])


if __name__ == "__main__":
    unittest.main()
