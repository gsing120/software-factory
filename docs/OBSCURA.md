# Obscura: an optional browser engine for Rattle Browse

The static lane (`sf browse`, standard library only) does not run JavaScript. If you install
[Obscura](https://github.com/h4ckf0r0day/obscura), the factory can render a page through it and put
the result through the same brakes.

Obscura (h4ckf0r0day/obscura) is licensed under Apache-2.0. Not vendored; used only if installed.
The factory never downloads, builds or requires it.

## What has and has not been checked

The command templates below were written from the upstream README at commit
`508d54ebe01904df040f5952761a2c1b672dff4a` (2026-12-23, read 2026-12-25). **No Obscura binary was
run while writing this adapter.** The tests use a fake engine. So every template is used only when
the installed binary's own `--help` confirms each word of it; otherwise the command stops with
`capability_unverified:<kind>` and exit code 3.

## Use

```bash
sf browse doctor                      # found? hashed? which capabilities are confirmed?
sf browse fetch URL --engine obscura [--screenshot page.png]
sf browse verify receipt.json --artifacts-dir .   # re-hashes the screenshot
sf browse bench [--runs 5] [--out DIR]            # loopback fixtures, static lane vs engine
```

The binary is `SF_OBSCURA_BIN`, else `obscura` on `PATH`.

## Order of one engine request

1. The URL must be http(s) and pass the SSRF check before any process starts. A URL that two parsers
   could read differently (backslashes, control characters, `user@host`) is refused.
2. `robots.txt` is fetched by the static lane and obeyed for agent `sf-browse`. There is no skip flag.
3. At least 1 second between engine starts for one host (longer if robots asks, up to 30).
4. The argument list comes from the templates only. No shell. The environment holds `PATH`,
   `HOME`, `LANG`, `TMPDIR` and nothing else; `HOME` and `TMPDIR` are a new temporary folder.
5. Timeout and output cap. The engine is stopped when its output passes the cap. A timeout or
   oversized page is rejected, never a partial win.
6. The reported final URL and sub-resources are checked again. A private address discards the output,
   and so does a final URL that `robots.txt` on its own host forbids.
7. The rendered HTML goes through hidden-text stripping, injection alerts and link quarantine.
8. Screenshots and PDFs are hashed into the receipt (schema 1.1).

One request starts the engine up to three times (page, `location.href`, `--dump assets`), plus one
per artifact.

**Residual risk:** a page's script can reach an internal address while it runs. The factory detects
that only when the engine reports it, after the fact. Obscura's README says it blocks private
addresses by default; this was not verified here. Run it in a network sandbox for untrusted targets.

## Lawful boundary

Public or authorised pages only. The factory adds no anti-detection, fingerprint spoofing, stealth
mode, CAPTCHA handling or bot-wall bypass, and refuses such a flag even from your own config
(`SF-BROWSE-LAWFUL`). `click`, `fill` and arbitrary `evaluate` are not offered.

## Templates

Override in `factory.toml` when your version's flags differ:

```toml
[browse.obscura]
version_argv    = ["--version"]
html_argv       = ["fetch", "{url}", "--quiet", "--dump", "html"]
screenshot_argv = ["fetch", "{url}", "--quiet", "--screenshot", "{out}"]
pdf_argv        = []   # the README documents no PDF flag on the command line
final_url_argv  = ["fetch", "{url}", "--quiet", "--eval", "location.href"]
assets_argv     = ["fetch", "{url}", "--quiet", "--dump", "assets"]
```

Over MCP, `browse_page` takes `engine`, and `browse_snapshot`, `browse_screenshot` and `browse_pdf`
are listed only when an engine with that capability is confirmed.

## The reel's claims

| Claim from the source video | Measured here |
|---|---|
| 40 pages in the time Chrome does 3 | no |
| Renders 94 of 98 sites | no |
| About 30 MB | no |
| One fifteenth of Chrome's memory | no (no Chrome here either) |
