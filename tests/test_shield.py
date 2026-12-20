import copy
import tempfile
import unittest
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.shield import (
    CATEGORIES,
    demo_shield,
    format_shield_sarif,
    rattle_shield_contract_text,
    rattle_shield_source_text,
    scaffold_shield,
    scan_diff_text,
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

    def test_p0_generic_secret_redaction_and_new_provider_patterns(self) -> None:
        raw_jwt = "supersecretvalue12345"
        py_lit = f'JWT_SECRET = "{raw_jwt}"\n'
        f_py = scan_text(py_lit, filename="settings.py")
        self.assertEqual(len(f_py), 1)
        self.assertEqual(f_py[0]["rule_id"], "SHIELD-SECRET-002")
        self.assertNotIn(raw_jwt, f_py[0]["snippet"])
        self.assertIn("****", f_py[0]["snippet"])

        env_lit = f"JWT_SECRET={raw_jwt}\n"
        f_env = scan_text(env_lit, filename=".env")
        self.assertEqual(len(f_env), 1)
        self.assertNotIn(raw_jwt, f_env[0]["snippet"])

        openai_k = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        anth_k = "sk-" + "ant-" + "api03-AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        goog_k = "AIza" + "SyD1234567890abcdefghijklmnopqrstuv"
        db_url = "postgres://" + "admin:MyProdPass987@" + "db.internal:5432/app"
        multi = (
            f"OPENAI_KEY = '{openai_k}'\n"
            f"ANTHROPIC_KEY = '{anth_k}'\n"
            f"GOOGLE_KEY = '{goog_k}'\n"
            f"DATABASE_URL = '{db_url}'\n"
        )
        f_prov = scan_text(multi, filename="creds.py")
        self.assertEqual(len(f_prov), 4)
        self.assertTrue(all(f["rule_id"] == "SHIELD-SECRET-001" for f in f_prov))
        for raw_val in (openai_k, anth_k, goog_k, "MyProdPass987"):
            for f in f_prov:
                self.assertNotIn(raw_val, f["snippet"])

    def test_upload_pt3_webroot_double_ext_and_no_004_suppression(self) -> None:
        # SHIELD-UPLOAD-004 must NOT be suppressed when SHIELD-UPLOAD-001 fires
        py_both = (
            "import os\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_file(request):\n"
            "    f = request.files['doc']\n"
            "    dest = os.path.join('/var/uploads', f.filename)\n"
            "    f.save(dest)\n"
        )
        r_both = {f["rule_id"] for f in scan_text(py_both, filename="up.py")}
        self.assertIn("SHIELD-UPLOAD-001", r_both)
        self.assertIn("SHIELD-UPLOAD-004", r_both)

        # Uploads into served web roots (public/, static/, www/, htdocs/, dist/)
        py_webroot = (
            "from pathlib import Path\n"
            "from werkzeug.utils import secure_filename\n"
            "ALLOWED_EXTENSIONS = {'.png'}\n"
            "MAX_UPLOAD_BYTES = 1024\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_avatar(request):\n"
            "    f = request.files['img']\n"
            "    if request.content_length > MAX_UPLOAD_BYTES:\n"
            "        return 413\n"
            "    clean = secure_filename(f.filename)\n"
            "    if Path(clean).suffix.lower() not in ALLOWED_EXTENSIONS:\n"
            "        return 400\n"
            "    dest = Path('public/uploads') / clean\n"
            "    f.save(dest)\n"
        )
        r_web = {f["rule_id"] for f in scan_text(py_webroot, filename="up.py")}
        self.assertIn("SHIELD-UPLOAD-005", r_web)

        # Double-extension bypass + Content-Type-only without magic bytes
        py_double_ext = (
            "from werkzeug.utils import secure_filename\n"
            "MAX_UPLOAD_BYTES = 1024\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_img(request):\n"
            "    f = request.files['img']\n"
            "    if request.content_length > MAX_UPLOAD_BYTES: return 413\n"
            "    if '.png' not in f.filename: return 400\n"
            "    f.save('/var/uploads/' + secure_filename(f.filename))\n"
        )
        r_dbl = {f["rule_id"] for f in scan_text(py_double_ext, filename="up.py")}
        self.assertIn("SHIELD-UPLOAD-006", r_dbl)

        py_ct_only = (
            "from werkzeug.utils import secure_filename\n"
            "MAX_UPLOAD_BYTES = 1024\n"
            "@app.post('/upload')\n"
            "@login_required\n"
            "def upload_img(request):\n"
            "    f = request.files['img']\n"
            "    if request.content_length > MAX_UPLOAD_BYTES: return 413\n"
            "    if f.content_type != 'image/png': return 400\n"
            "    f.save('/var/uploads/' + secure_filename(f.filename))\n"
        )
        r_ct = {f["rule_id"] for f in scan_text(py_ct_only, filename="up.py")}
        self.assertIn("SHIELD-UPLOAD-006", r_ct)

    def test_webhook_raw_body_order_and_replay_window(self) -> None:
        # JSON parsed BEFORE signature verification -> SHIELD-WEBHOOK-003
        py_order = (
            "import hashlib, hmac, json, os\n"
            "@app.post('/webhook/payment')\n"
            "def payment_webhook(request):\n"
            "    event = json.loads(request.data)\n"
            "    secret = os.environ['WH_SECRET'].encode()\n"
            "    expected = hmac.new(secret, request.data, hashlib.sha256).hexdigest()\n"
            "    sig = request.headers.get('X-Sig', '')\n"
            "    if not hmac.compare_digest(expected, sig): return 401\n"
            "    return event\n"
        )
        r_ord = {f["rule_id"] for f in scan_text(py_order, filename="wh.py")}
        self.assertIn("SHIELD-WEBHOOK-003", r_ord)

        # Stripe-Signature header verified without timestamp replay check -> SHIELD-WEBHOOK-004
        py_replay = (
            "import hashlib, hmac, json, os\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_hook(request):\n"
            "    sig = request.headers.get('Stripe-Signature', '')\n"
            "    secret = os.environ['STRIPE_SECRET'].encode()\n"
            "    expected = hmac.new(secret, request.data, hashlib.sha256).hexdigest()\n"
            "    if not hmac.compare_digest(expected, sig): return 401\n"
            "    return json.loads(request.data)\n"
        )
        r_rep = {f["rule_id"] for f in scan_text(py_replay, filename="wh.py")}
        self.assertIn("SHIELD-WEBHOOK-004", r_rep)

        # Stripe construct_event with tolerance=0 -> SHIELD-WEBHOOK-004
        py_tol = (
            "import os, stripe\n"
            "@app.post('/webhook/stripe')\n"
            "def stripe_hook(request):\n"
            "    sig = request.headers.get('Stripe-Signature', '')\n"
            "    return stripe.Webhook.construct_event(request.data, sig, os.environ['S'], tolerance=0)\n"
        )
        r_tol = {f["rule_id"] for f in scan_text(py_tol, filename="wh.py")}
        self.assertIn("SHIELD-WEBHOOK-004", r_tol)

    def test_high_signal_sast_sqli_cmdi_deser_and_weak_jwt(self) -> None:
        vuln_py = (
            "import jwt, pickle, subprocess, yaml\n"
            "def bad(cursor, uid, cmd, blob, yml_str, token, key):\n"
            "    cursor.execute(f'SELECT * FROM users WHERE id = {uid}')\n"
            "    subprocess.run(cmd, shell=True)\n"
            "    a = pickle.loads(blob)\n"
            "    b = yaml.load(yml_str)\n"
            "    c = jwt.decode(token, key, options={'verify_signature': False})\n"
            "    d = jwt.decode(token, key, algorithms=['none'])\n"
            "    return a, b, c, d\n"
        )
        findings = scan_text(vuln_py, filename="sast.py")
        self._assert_finding_schema(findings)
        by_rule = {f["rule_id"]: f for f in findings}
        self.assertEqual(by_rule["SHIELD-SQLI-001"]["cwe"], "CWE-89")
        self.assertEqual(by_rule["SHIELD-CMDI-001"]["cwe"], "CWE-78")
        self.assertEqual(by_rule["SHIELD-DESER-001"]["cwe"], "CWE-502")
        self.assertEqual(by_rule["SHIELD-JWT-001"]["cwe"], "CWE-347")

        safe_py = (
            "import json, jwt, subprocess, yaml\n"
            "def good(cursor, uid, blob, yml_str, token, key):\n"
            "    cursor.execute('SELECT * FROM users WHERE id = ? AND owner_id = ?', (uid, current_user.id))\n"
            "    subprocess.run(['echo', 'ok'], shell=False)\n"
            "    a = json.loads(blob)\n"
            "    b = yaml.safe_load(yml_str)\n"
            "    b2 = yaml.load(yml_str, Loader=yaml.SafeLoader)\n"
            "    c = jwt.decode(token, key, algorithms=['HS256'])\n"
            "    return a, b, b2, c\n"
        )
        self.assertEqual(scan_text(safe_py, filename="sast.py"), [])

    def test_format_shield_sarif_and_scan_diff_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "app.py"
            target.write_text(
                "import pickle\n"
                "def old_vuln(b):\n"
                "    return pickle.loads(b)\n"
                "def new_vuln(cursor, uid):\n"
                "    cursor.execute(f'DELETE FROM items WHERE id = {uid}')\n",
                encoding="utf-8",
            )
            # Diff only adds lines 4-5; old line 3 must NOT be reported in diff-scoped scan!
            diff = (
                "diff --git a/app.py b/app.py\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -3,0 +4,2 @@\n"
                "+def new_vuln(cursor, uid):\n"
                "+    cursor.execute(f'DELETE FROM items WHERE id = {uid}')\n"
            )
            diff_rep = scan_diff_text(diff, repo_root=root)
            self.assertEqual(diff_rep["verdict"], "blocked")
            self.assertEqual([f["rule_id"] for f in diff_rep["findings"]], ["SHIELD-SQLI-001"])
            self.assertEqual(diff_rep["findings"][0]["line"], 5)

            # Standalone diff scan (repo_root=None) with indented hunk
            standalone_diff = (
                "--- a/svc.py\n"
                "+++ b/svc.py\n"
                "@@ -10,0 +11,2 @@\n"
                "+    import subprocess\n"
                "+    subprocess.run(user_cmd, shell=True)\n"
            )
            st_rep = scan_diff_text(standalone_diff)
            self.assertEqual(st_rep["verdict"], "blocked")
            self.assertEqual([f["rule_id"] for f in st_rep["findings"]], ["SHIELD-CMDI-001"])
            self.assertEqual(st_rep["findings"][0]["line"], 12)

            # SARIF 2.1.0 output
            sarif = format_shield_sarif(diff_rep)
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertIn("sarif-2.1.0", sarif["$schema"])
            self.assertEqual(sarif["runs"][0]["tool"]["driver"]["name"], "rattle-shield")
            self.assertEqual(len(sarif["runs"][0]["results"]), 1)
            self.assertEqual(sarif["runs"][0]["results"][0]["ruleId"], "SHIELD-SQLI-001")
            self.assertEqual(sarif["runs"][0]["results"][0]["level"], "error")


if __name__ == "__main__":
    unittest.main()
