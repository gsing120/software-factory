//! Clean-room Rust MCP bridge to a persistent Blender process.
//!
//! Original implementation (no code copied from EL4CTEO/rust-blender-mcp,
//! which is Apache-2.0 but requires Blender 4.2+; this VM has 4.0.2).
//! Ideas adopted at the concept level only: typed tools over free Python,
//! batch in one round trip, persistent IPC instead of cold scripts,
//! guarded exec. Transport is a unix socket with a per-session token;
//! there is no TCP listener.
//!
//! Modes:
//!   (default)        MCP stdio JSON-RPC server (initialize/tools/list/tools/call)
//!   --bench          latency benchmark vs cold Blender Python scripts, JSON out
//!   --call OP JSON   one typed tool call, JSON out (for scripts/tests)
//! Flags: --blender PATH --bridge-py PATH --exec off|guarded (default off)

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Cfg {
    blender: String,
    bridge_py: PathBuf,
    exec: String,
}

fn parse_cfg() -> (Cfg, Vec<String>) {
    let mut cfg = Cfg {
        blender: "blender".into(),
        bridge_py: std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("../../blender_bridge.py")))
            .unwrap_or_else(|| PathBuf::from("blender_bridge.py")),
        exec: "off".into(),
    };
    if let Ok(p) = std::env::var("RBB_BRIDGE_PY") {
        cfg.bridge_py = PathBuf::from(p);
    }
    let mut rest = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--blender" => cfg.blender = it.next().unwrap_or_default(),
            "--bridge-py" => cfg.bridge_py = PathBuf::from(it.next().unwrap_or_default()),
            "--exec" => cfg.exec = it.next().unwrap_or_else(|| "off".into()),
            _ => rest.push(a),
        }
    }
    (cfg, rest)
}

fn token() -> String {
    // Per-session token from /dev/urandom; never logged.
    let mut b = [0u8; 32];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut b);
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

struct Bridge {
    child: Child,
    sock: PathBuf,
    token: String,
    stream: Option<BufReader<UnixStream>>,
}

impl Bridge {
    fn spawn(cfg: &Cfg) -> Result<Bridge, String> {
        let sock = std::env::temp_dir().join(format!("rbb-{}.sock", std::process::id()));
        let tok = token();
        let child = Command::new(&cfg.blender)
            .args(["-b", "--factory-startup", "--python"])
            .arg(&cfg.bridge_py)
            .args(["--"])
            .arg(&sock)
            .arg(&tok)
            .arg(&cfg.exec)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn blender: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(60);
        while !sock.exists() {
            if Instant::now() > deadline {
                return Err("blender bridge socket never appeared".into());
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Ok(Bridge { child, sock, token: tok, stream: None })
    }

    fn call(&mut self, op: &str, args: Value) -> Result<Value, String> {
        if self.stream.is_none() {
            let s = UnixStream::connect(&self.sock).map_err(|e| e.to_string())?;
            self.stream = Some(BufReader::new(s));
        }
        let req = json!({"token": self.token, "op": op, "args": args});
        let reader = self.stream.as_mut().unwrap();
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .map_err(|e| e.to_string())?;
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if v["ok"].as_bool() == Some(true) {
            Ok(v["result"].clone())
        } else {
            Err(v["error"].as_str().unwrap_or("bridge error").to_string())
        }
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.call("quit", json!({}));
        let _ = self.child.kill();
        let _ = std::fs::remove_file(&self.sock);
    }
}

fn tools() -> Value {
    let t = |name: &str, desc: &str, props: Value, req: Value| {
        json!({"name": name, "description": desc,
               "inputSchema": {"type": "object", "properties": props, "required": req}})
    };
    json!([
        t("scene_info", "List objects/meshes/materials in the live Blender scene", json!({}), json!([])),
        t("object_create", "Create a cube/uv_sphere/plane primitive",
          json!({"kind": {"type": "string"}, "name": {"type": "string"},
                 "location": {"type": "array"}}), json!(["name"])),
        t("batch", "Run up to 200 typed ops in one round trip; creates roll back on failure",
          json!({"steps": {"type": "array"}}), json!(["steps"])),
        t("import_glb", "Import a GLB from ~/workspace or /tmp",
          json!({"path": {"type": "string"}}), json!(["path"])),
        t("human_audit", "Human pipeline audit: verts, morphs, joints, facial joints", json!({}), json!([])),
        t("set_shape_key", "Set a shape key (ARKit/viseme) value 0..1",
          json!({"name": {"type": "string"}, "value": {"type": "number"}}), json!(["name", "value"])),
        t("render_preview", "Cycles CPU preview render to a workspace/tmp path",
          json!({"path": {"type": "string"}, "samples": {"type": "integer"}}), json!(["path"])),
        t("export_glb", "Export scene GLB with morphs, skins, animations",
          json!({"path": {"type": "string"}}), json!(["path"])),
        t("clear_prefix", "Remove scene objects whose name starts with prefix",
          json!({"prefix": {"type": "string"}}), json!(["prefix"])),
        t("exec", "Guarded Blender Python; refused unless server started --exec guarded",
          json!({"code": {"type": "string"}}), json!(["code"])),
    ])
}

fn mcp_server(cfg: &Cfg) {
    let mut bridge: Option<Bridge> = None;
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(&line) else { continue };
        let id = req.get("id").cloned();
        let method = req["method"].as_str().unwrap_or("");
        let result: Result<Value, String> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "rust-blender-bridge", "version": "0.1.0"}})),
            "tools/list" => Ok(json!({"tools": tools()})),
            "tools/call" => {
                let name = req["params"]["name"].as_str().unwrap_or("").to_string();
                let args = req["params"]["arguments"].clone();
                if bridge.is_none() {
                    match Bridge::spawn(cfg) {
                        Ok(b) => bridge = Some(b),
                        Err(e) => {
                            reply(id, Err(e));
                            continue;
                        }
                    }
                }
                bridge.as_mut().unwrap().call(&name, args).map(|r| {
                    json!({"content": [{"type": "text", "text": r.to_string()}],
                           "structuredContent": r})
                })
            }
            _ if id.is_none() => continue, // notification
            _ => Err(format!("unknown method {method}")),
        };
        reply(id, result);
    }
}

fn reply(id: Option<Value>, result: Result<Value, String>) {
    let Some(id) = id else { return };
    let msg = match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err(e) => json!({"jsonrpc": "2.0", "id": id,
                         "error": {"code": -32000, "message": e}}),
    };
    println!("{msg}");
    let _ = std::io::stdout().flush();
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn cold_script_ms(cfg: &Cfg, code: &str) -> f64 {
    let t = Instant::now();
    let _ = Command::new(&cfg.blender)
        .args(["-b", "--factory-startup", "--python-expr", code])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    t.elapsed().as_secs_f64() * 1000.0
}

fn bench(cfg: &Cfg) -> Result<Value, String> {
    // Baseline: our current pipeline shape, one cold Blender Python script
    // per job (blender_rust.py / blender_human.py style).
    let cold_scene = median((0..3).map(|_| {
        cold_script_ms(cfg, "import bpy; print(len(bpy.data.objects))")
    }).collect());
    let cold_build100 = cold_script_ms(cfg,
        "import bpy\nfor i in range(100):\n bpy.ops.mesh.primitive_cube_add(location=(i,0,0))");

    let t0 = Instant::now();
    let mut b = Bridge::spawn(cfg)?;
    let ping = b.call("ping", json!({}))?;
    let startup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut scene_ms = Vec::new();
    for _ in 0..50 {
        let t = Instant::now();
        b.call("scene_info", json!({}))?;
        scene_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let t = Instant::now();
    for i in 0..100 {
        b.call("object_create", json!({"kind": "cube", "name": format!("Bench_typed_{i}")}))?;
    }
    let typed100_ms = t.elapsed().as_secs_f64() * 1000.0;
    b.call("clear_prefix", json!({"prefix": "Bench_typed_"}))?;
    let steps: Vec<Value> = (0..100)
        .map(|i| json!({"op": "object_create",
                        "args": {"kind": "cube", "name": format!("Bench_batch_{i}")}}))
        .collect();
    let t = Instant::now();
    b.call("batch", json!({"steps": steps}))?;
    let batch100_ms = t.elapsed().as_secs_f64() * 1000.0;
    let info = b.call("scene_info", json!({}))?;

    Ok(json!({
        "blender": ping["blender"],
        "baseline_cold_script": {
            "scene_read_median_ms": cold_scene,
            "build_100_one_script_ms": cold_build100,
            "note": "one cold `blender -b --python-expr` process per job, our current pipeline shape"},
        "rust_bridge_persistent": {
            "startup_to_first_call_ms": startup_ms,
            "scene_info_median_ms": median(scene_ms),
            "build_100_typed_calls_ms": typed100_ms,
            "build_100_one_batch_ms": batch100_ms,
            "objects_after": info["objects"].as_array().map(|a| a.len())},
    }))
}

fn main() {
    let (cfg, rest) = parse_cfg();
    match rest.first().map(|s| s.as_str()) {
        Some("--bench") => match bench(&cfg) {
            Ok(mut v) => {
                // Fix speedup with the real median (kept simple above).
                let cold = v["baseline_cold_script"]["scene_read_median_ms"].as_f64().unwrap_or(0.0);
                let warm = v["rust_bridge_persistent"]["scene_info_median_ms"].as_f64().unwrap_or(1.0);
                v["speedup_scene_read_vs_cold"] = json!(cold / warm.max(0.001));
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Err(e) => {
                eprintln!("bench failed: {e}");
                std::process::exit(1);
            }
        },
        Some("--call") => {
            let op = rest.get(1).cloned().unwrap_or_default();
            let args: Value = rest
                .get(2)
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or(json!({}));
            match Bridge::spawn(&cfg).and_then(|mut b| b.call(&op, args)) {
                Ok(r) => println!("{}", serde_json::to_string_pretty(&r).unwrap()),
                Err(e) => {
                    eprintln!("call failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("--tools") => println!("{}", serde_json::to_string_pretty(&tools()).unwrap()),
        _ => mcp_server(&cfg),
    }
}
