"""Stand-in for the optional browser engine. Tests copy it, set a shebang and point SF_OBSCURA_BIN at it.

The engine's environment is an allowlist, so behaviour comes from behaviour.json next to the copy.
Every call is appended to runs.log there.
"""
import json
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELP = ("usage: obscura [--version] <command>\n  fetch  serve  scrape\n  --quiet --dump <html|assets|text>\n"
        "  --screenshot <PATH> --eval <JS> --allow-private-network\n")
PAGE = "<!doctype html><title>rendered</title><h1>RENDERED-BY-ENGINE</h1><a href='https://93.184.216.34/next'>next</a>"


def main() -> int:
    config_path = HERE / "behaviour.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    args = sys.argv[1:]
    if "--help" in args:
        print(config.get("help", HELP))
        return 0
    if "--version" in args:
        print("obscura 0.0.0-fake")
        return 0
    with (HERE / "runs.log").open("a") as log:
        log.write(json.dumps({"argv": args, "env": sorted(os.environ)}) + "\n")
    if config.get("hang"):
        signal.pause()  # never returns by itself; the adapter's timeout has to end it
    if "--screenshot" in args:
        Path(args[args.index("--screenshot") + 1]).write_bytes(
            config.get("screenshot_magic", "\x89PNG\r\n\x1a\n").encode("latin-1") + b"fake-pixels")
    elif "--eval" in args:
        print(config.get("final_url", args[1]))
    elif "assets" in args:
        for url in config.get("assets", []):
            print(json.dumps({"url": url}))
    else:
        sys.stdout.write(config.get("html", PAGE) + "x" * config.get("flood", 0))
    return config.get("exit", 0)


if __name__ == "__main__":
    raise SystemExit(main())
