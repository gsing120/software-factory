"""Clean-room Blender-side bridge (original code, runs inside Blender).

Spawned by the Rust MCP server:
  blender -b --factory-startup --python blender_bridge.py -- <socket> <token>

Unix socket only (no TCP), per-session random token checked with
hmac.compare_digest, one JSON object per line in each direction.
Paths are allowlisted to ~/workspace and /tmp. exec is refused unless the
Rust server was started with --exec guarded, and even then a denylist
applies (defence in depth, not a sandbox: Blender Python is trusted code).
"""
import hmac
import json
import os
import socket
import sys

import bpy

ARGS = sys.argv[sys.argv.index("--") + 1:]
SOCK_PATH, TOKEN = ARGS[0], ARGS[1]
EXEC_MODE = ARGS[2] if len(ARGS) > 2 else "off"
ALLOWED_ROOTS = [os.path.expanduser("~/workspace"), "/tmp"]
DENY = ("import os", "import sys", "subprocess", "socket", "open(",
        "eval(", "exec(", "__import__", "shutil", "pathlib", "requests",
        "urllib", "ctypes", "bpy.ops.wm.quit", "os.", "sys.")


def allowed_path(p):
    rp = os.path.realpath(os.path.expanduser(str(p)))
    if not any(rp == r or rp.startswith(r + os.sep) for r in ALLOWED_ROOTS):
        raise ValueError(f"path outside allowlist: {rp}")
    return rp


def scene_info(_a):
    return {"objects": [{"name": o.name, "type": o.type} for o in bpy.data.objects],
            "meshes": len(bpy.data.meshes), "materials": len(bpy.data.materials),
            "blender": bpy.app.version_string}


def create_object(a):
    kind, name = a.get("kind", "cube"), str(a["name"])
    loc = a.get("location", [0, 0, 0])
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(location=loc)
    elif kind == "uv_sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(location=loc)
    elif kind == "plane":
        bpy.ops.mesh.primitive_plane_add(location=loc)
    else:
        raise ValueError(f"unknown kind {kind}")
    ob = bpy.context.active_object
    ob.name = name
    return {"created": ob.name}


def batch(a):
    """All-or-nothing for creates: roll back new objects on any failure."""
    before = {o.name for o in bpy.data.objects}
    results = []
    try:
        for step in a["steps"][:200]:
            results.append(dispatch(step["op"], step.get("args", {})))
    except Exception:
        for o in list(bpy.data.objects):
            if o.name not in before:
                bpy.data.objects.remove(o, do_unlink=True)
        raise
    return {"steps": len(results), "results": results}


def import_glb(a):
    path = allowed_path(a["path"])
    before = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o.name for o in bpy.data.objects if o.name not in before]
    return {"imported": new, "path": path}


def human_audit(_a):
    """Morphs/joints audit for the human pipeline export contract."""
    morphs, joints, verts, tris = [], [], 0, 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            verts += len(o.data.vertices)
            tris += len(o.data.polygons)
            if o.data.shape_keys:
                morphs += [k.name for k in o.data.shape_keys.key_blocks[1:]]
        if o.type == "ARMATURE":
            joints += [b.name for b in o.data.bones]
    return {"verts": verts, "polys": tris, "morphs": morphs,
            "morph_count": len(morphs), "joints": joints,
            "joint_count": len(joints),
            "facial_joints": [j for j in joints if any(
                s in j.lower() for s in ("jaw", "eye", "brow", "lip", "tongue"))]}


def set_shape_key(a):
    name, value = str(a["name"]), float(a["value"])
    if not 0.0 <= value <= 1.0:
        raise ValueError("value must be 0..1")
    hits = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            kb = o.data.shape_keys.key_blocks.get(name)
            if kb:
                kb.value = value
                hits += 1
    if not hits:
        raise ValueError(f"shape key not found: {name}")
    return {"set": name, "value": value, "meshes": hits}


def render_preview(a):
    path = allowed_path(a["path"])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(a.get("samples", 16))
    scene.cycles.use_denoising = False  # VM Blender built without OIDN
    scene.cycles.device = "CPU"
    scene.render.resolution_x = int(a.get("width", 512))
    scene.render.resolution_y = int(a.get("height", 512))
    scene.render.filepath = path
    if not scene.camera:
        bpy.ops.object.camera_add(location=(0, -3.2, 1.0),
                                  rotation=(1.45, 0, 0))
        scene.camera = bpy.context.active_object
    bpy.ops.render.render(write_still=True)
    return {"rendered": path, "bytes": os.path.getsize(path)}


def export_glb(a):
    path = allowed_path(a["path"])
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB",
                              export_morph=True, export_skins=True,
                              export_animations=True)
    return {"exported": path, "bytes": os.path.getsize(path)}


def exec_guarded(a):
    if EXEC_MODE != "guarded":
        raise PermissionError("exec is off (start server with --exec guarded)")
    code = str(a["code"])
    low = code.lower()
    for bad in DENY:
        if bad in low:
            raise PermissionError(f"guarded exec denied: {bad}")
    ns = {"bpy": bpy}
    exec(compile(code, "<guarded>", "exec"), ns)  # trusted-operator code only
    return {"result": repr(ns.get("result"))[:2000]}


def clear_prefix(a):
    pre = str(a["prefix"])
    gone = [o.name for o in bpy.data.objects if o.name.startswith(pre)]
    for o in list(bpy.data.objects):
        if o.name.startswith(pre):
            bpy.data.objects.remove(o, do_unlink=True)
    return {"removed": len(gone)}


OPS = {"ping": lambda a: {"pong": True, "blender": bpy.app.version_string},
       "clear_prefix": clear_prefix,
       "scene_info": scene_info, "object_create": create_object,
       "batch": batch, "import_glb": import_glb, "human_audit": human_audit,
       "set_shape_key": set_shape_key, "render_preview": render_preview,
       "export_glb": export_glb, "exec": exec_guarded}


def dispatch(op, args):
    if op not in OPS:
        raise ValueError(f"unknown op {op}")
    return OPS[op](args or {})


def main():
    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK_PATH)
    os.chmod(SOCK_PATH, 0o600)
    srv.listen(4)
    print("BRIDGE_READY", SOCK_PATH, flush=True)
    while True:
        conn, _ = srv.accept()
        with conn, conn.makefile("rwb") as f:
            for line in f:
                try:
                    req = json.loads(line)
                    if not hmac.compare_digest(str(req.get("token", "")), TOKEN):
                        raise PermissionError("bad token")
                    if req.get("op") == "quit":
                        f.write(b'{"ok":true,"result":"bye"}\n'); f.flush()
                        return
                    out = {"ok": True, "result": dispatch(req["op"], req.get("args"))}
                except Exception as e:  # report, never crash the bridge
                    out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                f.write((json.dumps(out) + "\n").encode())
                f.flush()


main()
