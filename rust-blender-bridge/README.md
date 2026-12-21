# rust-blender-bridge (clean-room)

Rust MCP server driving a **persistent** Blender process over a unix
socket, built for the Blender+Rust human pipeline. Original code; no code
copied from EL4CTEO/rust-blender-mcp (Apache-2.0, Blender 4.2+; this VM
has Blender 4.0.2, and the upstream clone failed the local execution-risk
check, so it was audited by reading only and never built or run).

Concept-level ideas adopted: typed tools instead of free Python, batch in
one round trip, persistent IPC instead of cold scripts, guarded exec.

## Use

```sh
cargo build --release
RBB_BRIDGE_PY=$PWD/blender_bridge.py ./target/release/rust-blender-bridge        # MCP stdio
RBB_BRIDGE_PY=$PWD/blender_bridge.py ./target/release/rust-blender-bridge --bench
RBB_BRIDGE_PY=$PWD/blender_bridge.py ./target/release/rust-blender-bridge --call scene_info '{}'
```

MCP client config: `{"mcpServers": {"blender": {"command": ".../rust-blender-bridge",
"env": {"RBB_BRIDGE_PY": ".../blender_bridge.py"}}}}`

Tools: `scene_info`, `object_create`, `batch` (≤200, creates roll back on
failure), `import_glb`, `human_audit` (verts/morphs/joints/facial joints),
`set_shape_key`, `render_preview` (Cycles CPU, denoising off), `export_glb`,
`clear_prefix`, `exec` (refused unless `--exec guarded`).

## Security

- Unix socket only, mode 0600, per-session 32-byte random token
  (`hmac.compare_digest`); no TCP listener, nothing to expose remotely.
- `exec` off by default. Guarded mode denylists os/sys/subprocess/socket/
  open/eval/etc. That is defence in depth, **not a sandbox**: Blender
  Python is trusted-operator code. Never enable it for untrusted prompts.
- File paths allowlisted to `~/workspace` and `/tmp`.
- Blender is GPL, used only as an external subprocess; outputs are own
  work. This crate is MIT; sole dependency serde_json (MIT/Apache-2.0).

## Honest speed note

The win is persistence, not Rust-vs-Python: a warm scene read is ~0.04 ms
here vs ~4.1 s for a cold `blender -b` script, but Blender operator cost
dominates real work (100 cube creates ≈1.4 s typed or batched). See
`hidden_files/rust-blender-mcp/bench.json` in the photoreal-human goal.
