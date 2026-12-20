# Contract: rattle-browse headless agent browser

## Requires
- effects: network (https://target-host or http://target-host when allow_network is true)
- Target is one of http://, https:// (when allow_network is true), file://, a local .html/.htm/.txt path, a data:text/html URI, or inline HTML.
- Response size budget max_bytes and timeout timeout_s are positive finite limits.
- Private/loopback/link-local/cloud-metadata hosts require explicit allow_private_hosts opt-in.

## Ensures
- Target scheme validation enforces default deny: javascript:, vbscript:, ftp:, gopher:, chrome:, and non-allowlisted schemes return verdict rejected.
- SSRF checks reject loopback, link-local, cloud metadata (169.254.169.254), private, reserved, multicast, and unspecified IPs on initial fetch and redirect hops unless allow_private_hosts is true.
- Hidden DOM subtrees (display:none, visibility:hidden, opacity:0, font-size:0, hidden, aria-hidden="true") are stripped from extracted text and markdown, and detected prompt-injection strings are recorded in injection_alerts.
- Dangerous link schemes (javascript:, vbscript:, data:text/html) are excluded from links and quarantined in blocked_links.
- Every browse operation emits a canonical SHA-256 proof receipt with optional HMAC-SHA256 signature verified in constant-time via hmac.compare_digest.
- The verdict core is written in Rattle (rattle-browse/src/lib.rt) and mirrored by the Python harness.

## Failure modes
- Unsafe scheme, SSRF hit, disabled network, missing file, or byte budget overflow: return verdict rejected with structured reasons and a verifiable proof receipt.
- Tampered receipt payload or mismatched HMAC signature: verify_page_receipt returns false with explicit mismatch diagnostics.
- Malformed HTML or unclosed tags: parser recovers without crashing and strips script/style/noscript/template/iframe content.

## Assumptions
- Built-in lane covers static HTML/DOM extraction, links, and forms using Python stdlib only; JavaScript execution requires an external headless browser.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
