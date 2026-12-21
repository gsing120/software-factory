"""Audit a Tripo rigged GLB and add honest procedural facial morphs.

Tripo auto-rig gives a Mixamo body skeleton (no jaw/eye bones) and zero
morph targets: eyes/mouth are painted into one texture, there is no oral
cavity, teeth, tongue, or separate eyelids. The morphs generated here are
surface deformations around estimated face landmarks. They make lip-sync
channels visible; they do NOT create a real mouth interior. Quality gate
stays with the human viewer.
"""
from __future__ import annotations

import array
import base64
import json
import math
import struct
from pathlib import Path

# Face landmarks estimated from geometry (glTF Y-up, face toward +Z):
# nose tip z~0.075 at y~0.88, chin y~0.84, crown y~0.98 (height 0.98 units).
MOUTH = (0.0, 0.858, 0.058)
EYE_Y, EYE_X, EYE_Z = 0.905, 0.021, 0.052
BROW_Y = 0.922
JAW_PIVOT = (0.0, 0.885, 0.005)

MORPH_NAMES = (
    "jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmile",
    "mouthFunnel", "mouthPucker", "mouthStretch", "browInnerUp",
    "viseme_aa", "viseme_oh", "viseme_ou", "viseme_E", "viseme_ih",
    "viseme_PP", "viseme_FF",
)


def parse_glb(path: str | Path) -> tuple[dict, bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    ln = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + ln])
    off = 20 + ln
    bln = struct.unpack("<I", data[off:off + 4])[0]
    return gltf, data[off + 8:off + 8 + bln]


def accessor(gltf: dict, buf: bytes, idx: int) -> list[tuple]:
    a = gltf["accessors"][idx]
    bv = gltf["bufferViews"][a["bufferView"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    fmt = {5126: "f", 5123: "H", 5125: "I", 5121: "B"}[a["componentType"]]
    arr = array.array(fmt)
    start = bv.get("byteOffset", 0)
    arr.frombytes(buf[start:start + a["count"] * n * arr.itemsize])
    return [tuple(arr[i * n:(i + 1) * n]) for i in range(a["count"])]


def audit(path: str | Path) -> dict:
    gltf, buf = parse_glb(path)
    prim = gltf["meshes"][0]["primitives"][0]
    pos = accessor(gltf, buf, prim["attributes"]["POSITION"])
    idx = accessor(gltf, buf, prim["indices"])
    joints = [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]]
    anims = []
    for a in gltf.get("animations", []):
        ends = [gltf["accessors"][s["input"]]["max"][0] for s in a["samplers"]]
        anims.append({"name": a.get("name"), "channels": len(a["channels"]),
                      "duration_s": round(max(ends), 3)})
    facial = [j for j in joints if any(k in j.lower()
              for k in ("jaw", "eye", "brow", "lip", "tongue", "teeth"))]
    return {
        "generator": gltf["asset"].get("generator"),
        "meshes": len(gltf["meshes"]), "materials": len(gltf.get("materials", [])),
        "verts": len(pos), "tris": len(idx) // 3,
        "bbox_min": [round(min(p[i] for p in pos), 4) for i in range(3)],
        "bbox_max": [round(max(p[i] for p in pos), 4) for i in range(3)],
        "joints": len(joints), "joint_names": joints,
        "facial_joints": facial,
        "morph_targets": len(prim.get("targets", [])),
        "animations": anims,
        "images": [{"name": im.get("name"), "mime": im.get("mimeType"),
                    "bytes": gltf["bufferViews"][im["bufferView"]]["byteLength"]}
                   for im in gltf.get("images", [])],
    }


def _gauss(p, c, sx, sy, sz):
    return math.exp(-(((p[0] - c[0]) / sx) ** 2 + ((p[1] - c[1]) / sy) ** 2
                      + ((p[2] - c[2]) / sz) ** 2))


def generate_morphs(positions: list[tuple]) -> dict[str, list[list]]:
    """Sparse deltas {name: [[vert_index, dx, dy, dz], ...]}."""
    out: dict[str, list[list]] = {n: [] for n in MORPH_NAMES}
    for i, p in enumerate(positions):
        x, y, z = p
        if y < 0.80 or z < -0.01:  # face front only
            continue
        d = {n: [0.0, 0.0, 0.0] for n in MORPH_NAMES}
        # jaw: rotate lower-front head down/back around jaw pivot
        w = _gauss(p, (0, 0.848, 0.045), 0.045, 0.028, 0.05)
        if y < 0.878:
            ang = 0.30 * w
            ry, rz = y - JAW_PIVOT[1], z - JAW_PIVOT[2]
            d["jawOpen"][1] = ry * math.cos(ang) - rz * math.sin(ang) - ry
            d["jawOpen"][2] = ry * math.sin(ang) + rz * math.cos(ang) - rz
        for side, sgn in (("Left", 1), ("Right", -1)):
            w = _gauss(p, (sgn * EYE_X, EYE_Y + 0.006, EYE_Z), 0.016, 0.010, 0.03)
            d[f"eyeBlink{side}"][1] = -0.009 * w
            d[f"eyeBlink{side}"][2] = 0.002 * w
            w = _gauss(p, (sgn * EYE_X, BROW_Y, EYE_Z), 0.018, 0.008, 0.03)
            d["browInnerUp"][1] += 0.005 * w
            # smile: mouth corners up/out
            w = _gauss(p, (sgn * 0.020, MOUTH[1], MOUTH[2]), 0.014, 0.012, 0.03)
            d["mouthSmile"][0] += sgn * 0.006 * w
            d["mouthSmile"][1] += 0.006 * w
            d["mouthStretch"][0] += sgn * 0.008 * w
            d["viseme_E"][0] += sgn * 0.007 * w
            d["viseme_ih"][0] += sgn * 0.005 * w
        wm = _gauss(p, MOUTH, 0.026, 0.016, 0.035)
        d["mouthFunnel"][0] = -x * 0.45 * wm
        d["mouthFunnel"][2] = 0.010 * wm
        d["mouthPucker"][0] = -x * 0.55 * wm
        d["mouthPucker"][2] = 0.013 * wm
        d["viseme_oh"][0] = -x * 0.35 * wm
        d["viseme_oh"][2] = 0.008 * wm
        d["viseme_ou"] = list(d["mouthPucker"])
        d["viseme_aa"][1] = d["jawOpen"][1] * 0.9
        d["viseme_aa"][2] = d["jawOpen"][2] * 0.9
        # PP: lips press together (upper down, lower up, slight forward)
        d["viseme_PP"][1] = (-0.004 if y > MOUTH[1] else 0.004) * wm
        d["viseme_PP"][2] = 0.003 * wm
        # FF: lower lip tucks back/up toward upper teeth line
        wl = _gauss(p, (0, MOUTH[1] - 0.008, MOUTH[2]), 0.024, 0.010, 0.03)
        d["viseme_FF"][1] = 0.005 * wl
        d["viseme_FF"][2] = -0.006 * wl
        for n, v in d.items():
            if max(abs(v[0]), abs(v[1]), abs(v[2])) > 1e-5:
                out[n].append([i, round(v[0], 6), round(v[1], 6), round(v[2], 6)])
    return out


def lipsync_demo_curve() -> dict:
    """Bake our lipsync demo phrase and map channels to morph weights."""
    from . import lipsync
    audio = lipsync.synth_phrase()
    curve = lipsync.lipsync(audio, "mama see fish")
    frames = []
    for ch in curve.frames:
        frames.append({
            "jawOpen": round(ch.get("jawOpen", 0), 3),
            "eyeBlinkLeft": round(ch.get("eyeBlinkLeft", ch.get("blink", 0)), 3),
            "eyeBlinkRight": round(ch.get("eyeBlinkRight", ch.get("blink", 0)), 3),
            "mouthFunnel": round(ch.get("mouthFunnel", 0), 3),
            "mouthPucker": round(ch.get("mouthPucker", 0), 3),
            "mouthStretch": round(ch.get("mouthStretchLeft", 0), 3),
            "mouthSmile": round(ch.get("mouthSmileLeft", 0), 3),
            "viseme_PP": round(ch.get("mouthClose", 0), 3),
            "viseme_FF": round(ch.get("teethUpper", 0) * 0.7, 3),
        })
    return {"fps": curve.fps, "frames": frames,
            "channels": list(curve.channels)}


def build_editor(glb_path: str | Path, morphs: dict, curve: dict) -> str:
    b64 = base64.b64encode(Path(glb_path).read_bytes()).decode()
    return _EDITOR.replace("__GLB_B64__", b64) \
        .replace("__MORPHS__", json.dumps(morphs)) \
        .replace("__CURVE__", json.dumps(curve))


_EDITOR = r"""<!doctype html><meta charset=utf-8><title>Tripo Ultra + facial morphs</title>
<style>body{margin:0;background:#141a22;color:#e8edf2;font:14px system-ui}
#ui{position:fixed;left:12px;top:12px;background:#000a;padding:12px;border-radius:10px;max-height:92vh;overflow:auto}
label{display:block;margin:4px 0}input[type=range]{width:150px;vertical-align:middle}
button{margin:4px 2px;padding:6px 12px}</style>
<canvas id=c></canvas><div id=ui><b>Tripo rigged idle + procedural facial morphs</b>
<div id=sliders></div><button id=play>Play lip-sync demo</button>
<button id=idle>Idle on/off</button><div id=hud></div>
<p style=max-width:240px>Morphs deform painted surface; no mouth cavity/teeth/tongue in source mesh.</p></div>
<script>
const B64="__GLB_B64__", MORPHS=__MORPHS__, CURVE=__CURVE__;
const bin=Uint8Array.from(atob(B64),c=>c.charCodeAt(0));
const dv=new DataView(bin.buffer); const jlen=dv.getUint32(12,true);
const G=JSON.parse(new TextDecoder().decode(bin.slice(20,20+jlen)));
const boff=20+jlen+8, buf=bin.slice(boff);
function acc(i){const a=G.accessors[i],bv=G.bufferViews[a.bufferView];
 const n={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16}[a.type];
 const T={5126:Float32Array,5123:Uint16Array,5125:Uint32Array,5121:Uint8Array}[a.componentType];
 return new T(buf.buffer,buf.byteOffset+(bv.byteOffset||0),a.count*n);}
const prim=G.meshes[0].primitives[0];
const POS=acc(prim.attributes.POSITION), NOR=acc(prim.attributes.NORMAL),
 UV=acc(prim.attributes.TEXCOORD_0), JNT=acc(prim.attributes.JOINTS_0),
 WGT=acc(prim.attributes.WEIGHTS_0), IDX=acc(prim.indices);
const NV=POS.length/3;
// node hierarchy + animation
const parent=new Array(G.nodes.length).fill(-1);
G.nodes.forEach((n,i)=>(n.children||[]).forEach(c=>parent[c]=i));
const anim=G.animations[0];
const chans=anim.channels.map(c=>({node:c.target.node,path:c.target.path,
 times:acc(anim.samplers[c.sampler].input), vals:acc(anim.samplers[c.sampler].output)}));
const dur=Math.max(...chans.map(c=>c.times[c.times.length-1]));
function sample(c,t){const ts=c.times;let i=0;while(i<ts.length-2&&ts[i+1]<t)i++;
 const f=Math.min(1,Math.max(0,(t-ts[i])/Math.max(1e-6,ts[i+1]-ts[i])));
 const n=c.path==='rotation'?4:3,out=[];
 for(let k=0;k<n;k++)out.push(c.vals[i*n+k]*(1-f)+c.vals[(i+1)*n+k]*f);
 if(n===4){const l=Math.hypot(...out);return out.map(v=>v/l);} return out;}
function qmat(q,t,s){const[x,y,z,w]=q;
 return [ (1-2*(y*y+z*z))*s[0],2*(x*y+z*w)*s[0],2*(x*z-y*w)*s[0],0,
  2*(x*y-z*w)*s[1],(1-2*(x*x+z*z))*s[1],2*(y*z+x*w)*s[1],0,
  2*(x*z+y*w)*s[2],2*(y*z-x*w)*s[2],(1-2*(x*x+y*y))*s[2],0,
  t[0],t[1],t[2],1];} // column-major
function mul(a,b){const o=new Array(16).fill(0);
 for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];
 return o;}
const IBM=acc(G.skins[0].inverseBindMatrices);
const joints=G.skins[0].joints;
function jointMats(t,useAnim){
 const local=G.nodes.map(n=>({t:n.translation||[0,0,0],r:n.rotation||[0,0,0,1],s:n.scale||[1,1,1]}));
 if(useAnim)for(const c of chans){const v=sample(c,t);
  if(c.path==='translation')local[c.node].t=v;
  else if(c.path==='rotation')local[c.node].r=v; else local[c.node].s=v;}
 const world=new Array(G.nodes.length);
 const calc=i=>{if(world[i])return world[i];
  const m=qmat(local[i].r,local[i].t,local[i].s);
  world[i]=parent[i]<0?m:mul(calc(parent[i]),m);return world[i];};
 return joints.map((j,ji)=>mul(calc(j),Array.from(IBM.slice(ji*16,ji*16+16))));}
// WebGL
const cv=document.getElementById('c'),gl=cv.getContext('webgl2');
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}
const prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,`#version 300 es
layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec2 uv;
uniform mat4 mvp;out vec2 vuv;out vec3 vn;
void main(){vuv=uv;vn=n;gl_Position=mvp*vec4(p,1);}`));
gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec2 vuv;in vec3 vn;uniform sampler2D tex;out vec4 o;
void main(){vec3 c=texture(tex,vuv).rgb;
 float d=.55+.45*max(dot(normalize(vn),normalize(vec3(.4,.6,.8))),0.);
 o=vec4(c*d,1);}`));
gl.linkProgram(prog);gl.useProgram(prog);gl.enable(gl.DEPTH_TEST);
const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
const img=G.images[1],ibv=G.bufferViews[img.bufferView];
const blob=new Blob([buf.slice(ibv.byteOffset||0,(ibv.byteOffset||0)+ibv.byteLength)],{type:img.mimeType});
createImageBitmap(blob).then(bm=>{gl.bindTexture(gl.TEXTURE_2D,tex);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bm);
 gl.generateMipmap(gl.TEXTURE_2D);});
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
const dyn=new Float32Array(NV*3), ndyn=new Float32Array(NV*3);
function mkbuf(loc,data,size,dynamic){const b=gl.createBuffer();
 gl.bindBuffer(gl.ARRAY_BUFFER,b);
 gl.bufferData(gl.ARRAY_BUFFER,data,dynamic?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);
 gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,0,0);
 return b;}
const pb=mkbuf(0,dyn,3,true), nb=mkbuf(1,ndyn,3,true); mkbuf(2,UV,2,false);
const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,IDX,gl.STATIC_DRAW);
const weights={};const sdiv=document.getElementById('sliders');
for(const name of Object.keys(MORPHS)){weights[name]=0;
 const l=document.createElement('label');l.textContent=name+' ';
 const r=document.createElement('input');r.type='range';r.min=0;r.max=1;r.step=.01;r.value=0;
 r.oninput=()=>weights[name]=+r.value;l.appendChild(r);sdiv.appendChild(l);
 l._r=r;weights['_el_'+name]=l;}
let playing=false,playT=0,idle=true,yaw=0,pitch=.05,dist=1.6,cy=.5;
document.getElementById('play').onclick=()=>{playing=true;playT=0;};
document.getElementById('idle').onclick=()=>idle=!idle;
let drag=null;cv.onpointerdown=e=>drag=[e.clientX,e.clientY];
addEventListener('pointerup',()=>drag=null);
addEventListener('pointermove',e=>{if(!drag)return;
 yaw+=(e.clientX-drag[0])*.01;pitch+=(e.clientY-drag[1])*.01;drag=[e.clientX,e.clientY];});
addEventListener('wheel',e=>dist=Math.min(4,Math.max(.4,dist+e.deltaY*.001)));
const q=new URLSearchParams(location.search);
if(q.has('face')){dist=.55;cy=.89;}
if(q.has('yaw'))yaw=+q.get('yaw');
let cx=q.has('cx')?+q.get('cx'):0;
if(q.has('morph'))for(const part of q.get('morph').split(',')){
 const[k,v]=part.split(':');weights[k]=+v;
 const el=weights['_el_'+k];if(el)el._r.value=+v;}
let last=performance.now(),t0=last,frames=0;
function frame(now){requestAnimationFrame(frame);
 const t=(now-t0)/1000;frames++;
 cv.width=innerWidth;cv.height=innerHeight;gl.viewport(0,0,cv.width,cv.height);
 if(playing){playT+=(now-last)/1000;
  const fi=Math.floor(playT*CURVE.fps);
  if(fi>=CURVE.frames.length){playing=false;}
  else for(const[k,v]of Object.entries(CURVE.frames[fi])){
   weights[k]=v;const el=weights['_el_'+k];if(el)el._r.value=v;}}
 last=now;
 const jm=jointMats(idle?t%dur:0.05,idle);
 const morphed=new Float32Array(POS);
 for(const[name,entries]of Object.entries(MORPHS)){const w=weights[name];if(!w)continue;
  for(const[i,dx,dy,dz]of entries){morphed[i*3]+=dx*w;morphed[i*3+1]+=dy*w;morphed[i*3+2]+=dz*w;}}
 for(let i=0;i<NV;i++){let x=0,y=0,z=0,nx=0,ny=0,nz=0;
  for(let k=0;k<4;k++){const w=WGT[i*4+k];if(!w)continue;const m=jm[JNT[i*4+k]];
   const px=morphed[i*3],py=morphed[i*3+1],pz=morphed[i*3+2];
   x+=w*(m[0]*px+m[4]*py+m[8]*pz+m[12]);
   y+=w*(m[1]*px+m[5]*py+m[9]*pz+m[13]);
   z+=w*(m[2]*px+m[6]*py+m[10]*pz+m[14]);
   nx+=w*(m[0]*NOR[i*3]+m[4]*NOR[i*3+1]+m[8]*NOR[i*3+2]);
   ny+=w*(m[1]*NOR[i*3]+m[5]*NOR[i*3+1]+m[9]*NOR[i*3+2]);
   nz+=w*(m[2]*NOR[i*3]+m[6]*NOR[i*3+1]+m[10]*NOR[i*3+2]);}
  dyn.set([x,y,z],i*3);ndyn.set([nx,ny,nz],i*3);}
 gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferSubData(gl.ARRAY_BUFFER,0,dyn);
 gl.bindBuffer(gl.ARRAY_BUFFER,nb);gl.bufferSubData(gl.ARRAY_BUFFER,0,ndyn);
 const asp=cv.width/cv.height,f=1/Math.tan(.45),near=.01,far=20;
 const proj=[f/asp,0,0,0,0,f,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0];
 const cyw=Math.cos(yaw),syw=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const view=[cyw,sp*syw,-cp*syw,0,0,cp,sp,0,syw,-sp*cyw,cp*cyw,0,0,-cy*cp+0,-dist+cy*sp,1];
 // simpler: rotate about Y then translate
 const rot=[cyw,0,-syw,0,0,1,0,0,syw,0,cyw,0,cx,-cy,-dist,1];
 const mvp=mul(proj,rot);
 gl.clearColor(.08,.10,.13,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.uniformMatrix4fv(gl.getUniformLocation(prog,'mvp'),false,mvp);
 gl.drawElements(gl.TRIANGLES,IDX.length,gl.UNSIGNED_SHORT,0);
 if(frames%30===0)document.getElementById('hud').textContent=
  NV+' verts, '+(IDX.length/3)+' tris, idle '+dur.toFixed(1)+'s, t='+t.toFixed(1);
 window.__ready=frames>5;}
requestAnimationFrame(frame);
</script>
"""
