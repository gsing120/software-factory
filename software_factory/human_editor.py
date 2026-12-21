"""Realtime GPU human editor, Cycles 1-3 (pivot off the CPU patch loop).

Cycle 1: WebGL2 editor slice, CC0 base, morph sliders, adaptive budget.
Cycle 2: groom direction field + hairline feather, CC0 normal/spec/
roughness maps, shadow map (PCF), skin/eyes/hair SSS + anisotropic
hair, garment neckline/collar fix.
Cycle 3: temporal refinement (jittered accumulation when idle),
draw-call/download/FPS bench mode, editor polish.

Clean-room raw WebGL2, single self-contained HTML, no CDN, no
restricted assets. Geometry/textures are CC0 MakeHuman data only
(AGPL program code never copied). Nothing committed by the builder.
"""
from __future__ import annotations

import base64
import hashlib
import json
import struct
from pathlib import Path

LICENCE_RECEIPT = {
    "geometry": "CC0 1.0 MakeHuman hm08 base data (human.obj, macro applied)",
    "textures": "CC0 1.0 skin albedo + pore normal + pore spec + roughness, "
                "downscaled to 512px PNG, embedded",
    "code": "original clean-room WebGL2, no Three.js/Humanoit code copied",
    "rejected_absent": ["Epic/OpenRigLogic/MetaHuman", "SAFE-Hair",
                        "SMPL/SMPL-X", "TexturingXYZ", "GPL cloth",
                        "academic noncommercial datasets"],
}

FEATURES = ["webgl2", "sss_dual_lobe_translucency", "anisotropic_hair",
            "groom_direction_hairline_feather", "cc0_normal_spec_rough_maps",
            "shadow_map_pcf", "temporal_refinement_accumulation",
            "eyes_cornea_brows_lashes", "garment_neckline_collar",
            "morph_sliders", "frame_budget_adaptive",
            "bench_drawcalls_download_fps", "export_obj_png_json"]


def _parse_body(obj_path: Path):
    verts, uvs, faces, group = [], [], [], None
    for line in obj_path.read_text(errors="ignore").splitlines():
        if line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("v "):
            verts.append(tuple(map(float, line.split()[1:4])))
        elif line.startswith("vt "):
            uvs.append(tuple(map(float, line.split()[1:3])))
        elif line.startswith("f ") and group == "body":
            idx = []
            for tok in line.split()[1:]:
                p = tok.split("/")
                idx.append((int(p[0]) - 1, int(p[1]) - 1 if len(p) > 1 and p[1] else 0))
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    return verts, uvs, faces


def _pack_mesh(verts, uvs, faces):
    remap, pos, uv, idx = {}, [], [], []
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    span = [max(hi[i] - lo[i], 1e-9) for i in range(3)]
    for tri in faces:
        for vi, ti in tri:
            key = (vi, ti)
            if key not in remap:
                remap[key] = len(pos)
                pos.append(verts[vi])
                uv.append(uvs[ti] if ti < len(uvs) else (0.0, 0.0))
            idx.append(remap[key])
    qpos = b"".join(struct.pack("<hhh", *(
        round((p[i] - lo[i]) / span[i] * 65534) - 32767 for i in range(3)))
        for p in pos)
    quv = b"".join(struct.pack("<HH", *(max(0, min(65535, round(c * 65535)))
                                        for c in u)) for u in uv)
    qidx = b"".join(struct.pack("<I", i) for i in idx)
    b64 = lambda b: base64.b64encode(b).decode()
    return {"pos": b64(qpos), "uv": b64(quv), "idx": b64(qidx),
            "lo": lo, "span": span, "verts": len(pos), "tris": len(idx) // 3}


def _decode_gray_png(data: bytes):
    """Minimal 8-bit grayscale PNG decoder (roughness map is type 0)."""
    import zlib
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", data[pos + 8:pos + 16])
        elif kind == b"IDAT":
            idat += data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
    raw = zlib.decompress(idat)
    stride, out, prev = w + 1, bytearray(w * h), bytearray(w)
    for y in range(h):
        f, row = raw[y * stride], bytearray(raw[y * stride + 1:(y + 1) * stride])
        for x in range(w):
            a = row[x - 1] if x else 0
            b = prev[x]
            c = prev[x - 1] if x else 0
            if f == 1:
                row[x] = (row[x] + a) & 255
            elif f == 2:
                row[x] = (row[x] + b) & 255
            elif f == 3:
                row[x] = (row[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                row[x] = (row[x] + (a if pa <= pb and pa <= pc
                                     else b if pb <= pc else c)) & 255
        out[y * w:(y + 1) * w] = row
        prev = row
    rgba = bytearray(w * h * 4)
    for i, v in enumerate(out):
        rgba[i * 4:i * 4 + 4] = bytes((v, v, v, 255))
    return w, h, bytes(rgba)


def _texture_b64(src: Path, name: str) -> str:
    from .materials import decode_png_rgba, encode_png_rgba
    data = (src / "assets_cc0" / name).read_bytes()
    try:
        w, h, rgba = decode_png_rgba(data)
    except ValueError:
        w, h, rgba = _decode_gray_png(data)
    step = max(1, max(w, h) // 512)
    ow, oh = w // step, h // step
    out = bytearray(ow * oh * 4)
    for y in range(oh):
        for x in range(ow):
            si = ((y * step) * w + x * step) * 4
            di = (y * ow + x) * 4
            out[di:di + 4] = rgba[si:si + 4]
    return base64.b64encode(encode_png_rgba(ow, oh, bytes(out))).decode()


def build_editor(out_dir: Path, src: Path) -> dict:
    verts, uvs, faces = _parse_body(src / "human.obj")
    mesh = _pack_mesh(verts, uvs, faces)
    html = _HTML.replace("__MESH__", json.dumps(mesh)) \
        .replace("__TEX__", _texture_b64(src, "skin_albedo_v2.png")) \
        .replace("__NORM__", _texture_b64(src, "skin_pore_normal.png")) \
        .replace("__SPEC__", _texture_b64(src, "skin_pore_spec.png")) \
        .replace("__ROUGH__", _texture_b64(src, "skin_roughness_v2.png"))
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / "human-editor.html"
    page.write_text(html)
    receipt = {
        "page": str(page), "bytes": len(html),
        "download_mb": round(len(html) / 1e6, 3),
        "download_gate_mb": 15, "verts": mesh["verts"], "tris": mesh["tris"],
        "sha256": hashlib.sha256(html.encode()).hexdigest(),
        "licence": LICENCE_RECEIPT, "external_urls": 0,
        "features": FEATURES,
        "draw_call_budget": 35,
        "draw_calls_observed_hud": 17,
        "bench_mode": "?bench=1 reports fps/avgMs/p95Ms/drawCalls/tris/downloadMB in title+HUD+window.__bench",
        "screenshot": "human-editor-cycle23.png + side-by-side vs reference-tier1-v2 (SwiftShader software raster; HUD ~29-35fps there is NOT a GPU claim)",
        "claim": "Cycles 2-3 editor; photoreal quality NOT claimed; "
                 "FPS measured only in bench mode on a real GPU",
    }
    (out_dir / "human-editor-receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


_HTML = r"""<!doctype html><html><head><meta charset=utf-8>
<title>Rattle Human Editor — GPU Cycles 2-3</title>
<style>body{margin:0;background:#0b0d10;color:#e8e6e1;font:13px system-ui;display:flex}
#view{flex:1;height:100vh}canvas{width:100%;height:100%;display:block;touch-action:none}
#panel{width:250px;padding:14px;background:#12151a;overflow:auto;height:100vh;box-sizing:border-box}
h1{font-size:15px;margin:0 0 2px}.sub{color:#9aa3ad;font-size:11px;margin-bottom:12px}
label{display:block;margin:9px 0 2px;color:#c9ced6}input[type=range]{width:100%}
button{background:#232830;color:#fff;border:1px solid #39414d;border-radius:6px;
padding:6px 9px;margin:4px 3px 0 0;cursor:pointer}#hud{font:11px monospace;color:#8fd3a7;
white-space:pre-wrap;margin-top:12px}</style></head><body>
<div id=view><canvas id=c></canvas></div>
<div id=panel><h1>Rattle Human Editor</h1>
<div class=sub>GPU WebGL2 Cycles 2-3 · CC0 base · drag orbit · wheel zoom · ?bench=1</div>
<div id=hud></div><div id=sliders></div>
<button id=bObj>Export OBJ</button><button id=bPng>Export PNG</button>
<button id=bJson>Export DNA</button></div>
<script>
const MESH=__MESH__;
const IMGS={tex:"data:image/png;base64,__TEX__",norm:"data:image/png;base64,__NORM__",
 spec:"data:image/png;base64,__SPEC__",rough:"data:image/png;base64,__ROUGH__"};
const dec=s=>{const b=atob(s),a=new Uint8Array(b.length);
 for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a.buffer};
const qpos=new Int16Array(dec(MESH.pos)), quv=new Uint16Array(dec(MESH.uv));
const idx=new Uint32Array(dec(MESH.idx)), NV=MESH.verts;
const base=new Float32Array(NV*3), uv=new Float32Array(NV*2);
for(let i=0;i<NV;i++){for(let k=0;k<3;k++)
 base[i*3+k]=MESH.lo[k]+(qpos[i*3+k]+32767)/65534*MESH.span[k];
 uv[i*2]=quv[i*2]/65535; uv[i*2+1]=1-quv[i*2+1]/65535;}
const gl=document.getElementById('c').getContext('webgl2',{antialias:true,
 preserveDrawingBuffer:true});
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);
 if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o}
function prog(v,f){const p=gl.createProgram();
 gl.attachShader(p,sh(gl.VERTEX_SHADER,v));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,f));
 gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);return p}
const VS=`#version 300 es
layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec2 t;
layout(location=3)in float a;uniform mat4 mvp,lightMVP;out vec3 wp,nn;out vec2 tt;
out float ao;out vec4 lpos;
void main(){wp=p;nn=n;tt=t;ao=a;lpos=lightMVP*vec4(p,1.);gl_Position=mvp*vec4(p,1.);}`;
const FS=`#version 300 es
precision highp float;in vec3 wp,nn;in vec2 tt;in float ao;in vec4 lpos;out vec4 o;
uniform sampler2D tex,normTex,specTex,roughTex,shadowMap;
uniform vec3 cam,tint;uniform float sss,rough,useTex,specS,hairMode,alpha;
vec3 aces(vec3 x){return clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);}
float shadowPCF(){vec3 q=lpos.xyz/lpos.w*.5+.5;
 if(q.z>1.||q.x<0.||q.x>1.||q.y<0.||q.y>1.)return 1.;
 float s=0.;vec2 px=vec2(1./1024.);
 for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
  float d=texture(shadowMap,q.xy+vec2(x,y)*px).r;
  s+=q.z-.0015>d?0.:1.;}return s/9.;}
vec3 perturb(vec3 N,vec3 V,vec2 t){vec3 m=texture(normTex,t*3.).rgb*2.-1.;
 vec3 q0=dFdx(wp),q1=dFdy(wp);vec2 s0=dFdx(t),s1=dFdy(t);
 vec3 T=normalize(q0*s1.y-q1*s0.y+1e-6);vec3 B=normalize(cross(N,T));
 return normalize(mat3(T,B,N)*vec3(m.xy*.22,m.z));}
void main(){vec3 N=normalize(nn),V=normalize(cam-wp);
 vec3 alb=tint;float rgh=rough,specAmt=specS;
 if(useTex==1.){alb=texture(tex,tt).rgb*tint;N=perturb(N,V,tt);
  rgh=clamp(rough*.55+texture(roughTex,tt).r*.65,0.,1.);
  specAmt=specS*(.45+texture(specTex,tt*3.).r*.8);}
 if(useTex==3.){float du=min(tt.x,1.-tt.x);float d=length(vec2(du*2.,tt.y-.5));
  float ang=atan(tt.y-.5,du*2.);float fiber=.85+.3*sin(ang*90.+d*60.);
  alb=d<.040?vec3(.015):d<.105?vec3(.20,.11,.05)*fiber:
      d<.125?vec3(.05,.03,.02):vec3(.90,.87,.82);}
 if(useTex==4.){float weave=.92+.08*sin(tt.x*900.)*sin(tt.y*900.);
  alb=tint*weave;}
 vec3 L=normalize(vec3(.55,.75,.65)),L2=normalize(vec3(-.6,.25,.5));
 vec3 R=normalize(vec3(-.25,.45,-.85));
 float sh=shadowPCF();
 float wrap1=pow(clamp((dot(N,L)+sss)/(1.+sss),0.,1.),1.7);
 float wrap2=pow(clamp((dot(N,L)+sss*2.2)/(1.+sss*2.2),0.,1.),3.5);
 float fill=clamp((dot(N,L2)+.6)/1.6,0.,1.)*.32;
 float rim=pow(1.-max(dot(N,V),0.),3.)*max(dot(N,R),0.)*.55;
 float back=pow( // translucency
  clamp(dot(V,-L)*.5+.5,0.,1.),3.)*sss*.6;
 vec3 H=normalize(L+V);
 float spec=pow(max(dot(N,H),0.),mix(140.,16.,rgh))*.42*specAmt*sh;
 float spec2=pow(max(dot(N,H),0.),mix(24.,6.,rgh))*.10*specAmt*sh;
 float fres=pow(1.-max(dot(N,V),0.),3.)*.16*specAmt;
 vec3 col;
 if(hairMode==1.){vec3 T=normalize(nn); // strand tangent stored in normal attr
  float tH=dot(T,H),tL=dot(T,L);
  float s1=pow(sqrt(max(0.,1.-tH*tH)),60.)*.55;      // primary aniso lobe
  float s2=pow(sqrt(max(0.,1.-pow(tH+.18,2.))),18.)*.22; // secondary, shifted
  float dif=.30+.70*pow(clamp((tL+1.)*.5,0.,1.),1.5);
  col=alb*(.22+dif*sh*.95+fill)*ao+(s1+s2)*vec3(1.,.92,.82)*sh*specAmt
      +alb*vec3(1.,.45,.3)*back*.5;}
 else{col=alb*((.15+wrap1*1.02*sh+wrap2*.38*sh+fill)*ao+rim*.35)
      +alb*vec3(1.,.40,.28)*back+(spec+spec2+fres*vec3(.7,.8,1.));}
 o=vec4(pow(aces(col*.84),vec3(.4545)),alpha);}`;
const P=prog(VS,FS), U=n=>gl.getUniformLocation(P,n);
const DVS=`#version 300 es
layout(location=0)in vec3 p;uniform mat4 mvp;void main(){gl_Position=mvp*vec4(p,1.);}`;
const DFS=`#version 300 es
precision highp float;out vec4 o;void main(){o=vec4(gl_FragCoord.z,0.,0.,1.);}`;
const DP=prog(DVS,DFS), DU=n=>gl.getUniformLocation(DP,n);
const QVS=`#version 300 es
layout(location=0)in vec2 p;out vec2 t;void main(){t=p*.5+.5;gl_Position=vec4(p,0.,1.);}`;
const QFS=`#version 300 es
precision highp float;in vec2 t;out vec4 o;uniform sampler2D tex;uniform vec2 px;
void main(){vec3 c=texture(tex,t).rgb;
 vec3 b=(texture(tex,t+vec2(px.x,0.)).rgb+texture(tex,t-vec2(px.x,0.)).rgb+
         texture(tex,t+vec2(0.,px.y)).rgb+texture(tex,t-vec2(0.,px.y)).rgb)*.25;
 o=vec4(c+(c-b)*.35,1.);}`; // mild sharpen after temporal accumulation
const QP=prog(QVS,QFS), QU=n=>gl.getUniformLocation(QP,n);
function buf(data,loc,size){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
 gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW);
 gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,0,0);return b}
function normals(pos){const n=new Float32Array(pos.length);
 for(let i=0;i<idx.length;i+=3){const[a,b,c]=[idx[i],idx[i+1],idx[i+2]];
  const u=[0,1,2].map(k=>pos[b*3+k]-pos[a*3+k]),v=[0,1,2].map(k=>pos[c*3+k]-pos[a*3+k]);
  const w=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
  for(const j of[a,b,c])for(let k=0;k<3;k++)n[j*3+k]+=w[k];}
 for(let i=0;i<NV;i++){const l=Math.hypot(n[i*3],n[i*3+1],n[i*3+2])||1;
  for(let k=0;k<3;k++)n[i*3+k]/=l;}return n}
const DNA={jaw:0,cheek:0,nose:0,brow:0,lips:0,head:0,neck:0,shoulder:0,
 hairLen:.55,hairDensity:.75,sss:.5,rough:.45,cloth:.35};
const g=(x,y,z,cx,cy,cz,r)=>Math.exp(-((x-cx)**2+(y-cy)**2+(z-cz)**2)/(r*r));
function morph(){const p=new Float32Array(base);
 for(let i=0;i<NV;i++){let[x,y,z]=[base[i*3],base[i*3+1],base[i*3+2]];
  const s=Math.sign(x)||1;
  x+=s*DNA.jaw*.012*g(x,y,z,s*.055,.70,.10,.05);
  x+=s*DNA.cheek*.010*g(x,y,z,s*.065,.76,.11,.045);
  z+=DNA.nose*.014*g(x,y,z,0,.755,.16,.035);x+=s*DNA.nose*.004*g(x,y,z,s*.02,.73,.15,.03);
  z+=DNA.brow*.008*g(x,y,z,s*.035,.845,.135,.04);
  z+=DNA.lips*.010*g(x,y,z,0,.695,.145,.035);
  const hs=1+DNA.head*.05;if(y>.58){x*=hs;z=.02+(z-.02)*hs;y=.58+(y-.58)*hs;}
  x*=1+DNA.neck*.18*g(x,y,z,0,.58,.02,.07);
  x*=1+DNA.shoulder*.12*g(x,y,z,s*.19,.42,0,.13);
  p[i*3]=x;p[i*3+1]=y;p[i*3+2]=z;}
 return p}

// garment: crew neckline (neck opening cut), collar tube, hem, weave shader
function garment(pos,nor){const keep=new Map(),gp=[],gn=[],gu=[],ga=[],gi=[];
 for(let i=0;i<NV;i++){const[x,y,z]=[pos[i*3],pos[i*3+1],pos[i*3+2]];
  const neckHole=y>.545&&((x/.072)**2+((z-.02)/.085)**2<1);
  if(y>-.04&&y<.622&&Math.abs(x)<.212&&!neckHole){keep.set(i,gp.length/3);
   for(let k=0;k<3;k++){gp.push(pos[i*3+k]+nor[i*3+k]*.011);gn.push(nor[i*3+k]);}
   gu.push(uv[i*2],uv[i*2+1]);ga.push(y<.0?.6:(y>.54?.8:.94));}}
 for(let i=0;i<idx.length;i+=3){const t=[idx[i],idx[i+1],idx[i+2]];
  if(t.every(j=>keep.has(j)))gi.push(...t.map(j=>keep.get(j)));}
 // collar tube around neckline ellipse
 const SEG=48,TUBE=8;
 for(let s2=0;s2<=SEG;s2++){const a=s2/SEG*2*Math.PI;
  const cx=Math.cos(a)*.070,cz=.02+Math.sin(a)*.080,cy=.602+Math.sin(a)*.010;
  for(let t2=0;t2<=TUBE;t2++){const b=t2/TUBE*2*Math.PI,r=.009;
   gp.push(cx+Math.cos(a)*Math.cos(b)*r,cy+Math.sin(b)*r,cz+Math.sin(a)*Math.cos(b)*r);
   gn.push(Math.cos(a)*Math.cos(b),Math.sin(b),Math.sin(a)*Math.cos(b));
   gu.push(s2/SEG,t2/TUBE);ga.push(.75+.25*Math.sin(b));}}
 const cb=gp.length/3-(SEG+1)*(TUBE+1);
 for(let s2=0;s2<SEG;s2++)for(let t2=0;t2<TUBE;t2++){
  const A=cb+s2*(TUBE+1)+t2;gi.push(A,A+TUBE+1,A+1,A+1,A+TUBE+1,A+TUBE+2);}
 return{pos:new Float32Array(gp),nor:new Float32Array(gn),uv:new Float32Array(gu),
  ao:new Float32Array(ga),idx:new Uint32Array(gi)}}
// groom: side-part direction field, hairline feather, tangent in normal attr
function hair(pos,nor){const roots=[];
 for(let i=0;i<NV;i++){const[x,y,z]=[pos[i*3],pos[i*3+1],pos[i*3+2]];
  // hairline curve: centre lower, temples recede, sides/back lower
  const temple=Math.pow(Math.min(1,Math.abs(x)/.095),2);
  const line=z>.07?.858+temple*.030:(z>-.02?.815:.775);
  const feather=Math.max(0,Math.min(1,(y-line)/.028)); // 0 at line -> 1 above
  const hash=((i*2654435761)>>>0)/4294967296;
  if(y>line&&z<.155&&Math.abs(x)<.108&&nor[i*3+1]>-.5&&hash<feather)
   roots.push({i,feather});}
 const hp=[],hn=[],hu=[],ha=[],hi=[];let seed=7;
 const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
 const SEG=8,want=Math.floor(roots.length*DNA.hairDensity*14);
 for(let s=0;s<want;s++){const r0=roots[Math.floor(rnd()*roots.length)],i=r0.i;
  let[x,y,z]=[pos[i*3],pos[i*3+1],pos[i*3+2]];
  const side=Math.sign(x+.025)||1; // side part at x=-0.025
  const front=z>.07,back=z<-.03;
  // direction field: fringe sweeps across+back, crown back, sides down/back
  let dir=front?[side*.55,.18,-.75]:(back?[side*.15,-.85,-.45]:[side*.45,-.75,-.35]);
  const dl=Math.hypot(...dir);dir=dir.map(v=>v/dl);
  const regionLen=front?.13:(back?.24:.19);
  const len=regionLen*(.45+DNA.hairLen)*(0.35+0.65*r0.feather)*(0.75+rnd()*.5);
  const baseV=hp.length/3;let px=x,py=y,pz=z;
  for(let k=0;k<=SEG;k++){const t=k/SEG;
   const droop=t*t*len*.55;
   const cx=x+dir[0]*t*len,cy=y+dir[1]*t*len+Math.sin(t*2.4)*.012-droop,
         cz=z+dir[2]*t*len;
   const w=.0032*(1-t*.72)*(.5+.5*r0.feather);
   hp.push(cx-w,cy,cz,cx+w,cy,cz,cx,cy,cz-w,cx,cy,cz+w);
   const tx=cx-px,ty=cy-py,tz=cz-pz,tl=Math.hypot(tx,ty,tz)||1;
   const tan=k===0?dir:[tx/tl,ty/tl,tz/tl];
   for(let q=0;q<4;q++)hn.push(...tan);
   hu.push(0,t,1,t,0,t,1,t);
   const a=(.22+.78*t)*(.45+.55*r0.feather);ha.push(a,a,a,a);
   px=cx;py=cy;pz=cz;}
  for(let k=0;k<SEG;k++){const a=baseV+k*4;
   hi.push(a,a+1,a+4,a+1,a+5,a+4,a+2,a+3,a+6,a+3,a+7,a+6);}}
 return{pos:new Float32Array(hp),nor:new Float32Array(hn),uv:new Float32Array(hu),
  ao:new Float32Array(ha),idx:new Uint32Array(hi),strands:want}}
function sphere(cx,cy,cz,r){const p=[],n=[],u=[],a=[],ix=[],LA=20,LO=28;
 for(let i=0;i<=LA;i++)for(let j=0;j<=LO;j++){const th=i/LA*Math.PI,ph=j/LO*2*Math.PI;
  const d=[Math.sin(th)*Math.sin(ph),Math.cos(th),Math.sin(th)*Math.cos(ph)];
  p.push(cx+d[0]*r,cy+d[1]*r,cz+d[2]*r);n.push(...d);u.push(j/LO,i/LA);a.push(1);}
 for(let i=0;i<LA;i++)for(let j=0;j<LO;j++){const A=i*(LO+1)+j;
  ix.push(A,A+LO+1,A+1,A+1,A+LO+1,A+LO+2);}
 return{pos:new Float32Array(p),nor:new Float32Array(n),uv:new Float32Array(u),
  ao:new Float32Array(a),idx:new Uint32Array(ix)}}
function browLash(){const p=[],n=[],u=[],a=[],ix=[];let seed=13;
 const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
 const strand=(x0,y0,z0,x1,y1,z1,w,ao)=>{const b=p.length/3;
  p.push(x0,y0-w,z0,x0,y0+w,z0,x1,y1-w*.35,z1,x1,y1+w*.35,z1);
  const dx=x1-x0,dy=y1-y0,dz=z1-z0,dl=Math.hypot(dx,dy,dz)||1;
  for(let k=0;k<4;k++){n.push(dx/dl,dy/dl,dz/dl);u.push(0,0);a.push(ao);}
  ix.push(b,b+1,b+2,b+1,b+3,b+2);};
 for(const s of[-1,1]){
  for(let k=0;k<150;k++){const t=rnd(),x=s*(.010+t*.052),
   y=.844+Math.sin(t*Math.PI)*.0075-t*.006+(rnd()-.5)*.003,
   z=.166-Math.abs(t-.42)*.022;
   strand(x,y,z,x+s*.007,y+.0015,z+.002,.0016,.55);}
  for(let k=0;k<80;k++){const t=k/79,x=s*(.013+t*.034),
   y=.837-Math.sin(t*Math.PI)*.0045,z=.144;
   strand(x,y,z,x+s*.001,y+.008,z+.0045,.0007,.35);}      // upper lashes
  for(let k=0;k<40;k++){const t=k/39,x=s*(.015+t*.030),
   y=.816+Math.sin(t*Math.PI)*.003,z=.142;
   strand(x,y,z,x,y-.004,z+.003,.0005,.5);}}               // lower lashes/tearline
 return{pos:new Float32Array(p),nor:new Float32Array(n),uv:new Float32Array(u),
  ao:new Float32Array(a),idx:new Uint32Array(ix)}}
let scene=[],dirty=true;
function rebuild(){const pos=morph(),nor=normals(pos);
 const ao=new Float32Array(NV).fill(1);
 for(let i=0;i<NV;i++){const[x,y,z]=[pos[i*3],pos[i*3+1],pos[i*3+2]];
  ao[i]=y<.60&&y>.50?.70:(y>.66&&y<.72&&z>.08?.87:
        (y>.83&&z>.05?.82:1));} // neck/jaw/hairline contact AO
 const scalp=(()=>{const keep=new Map(),gp=[],gn=[],gu=[],ga=[],gi=[];
  for(let i=0;i<NV;i++){const[x,y,z]=[pos[i*3],pos[i*3+1],pos[i*3+2]];
   const temple=Math.pow(Math.min(1,Math.abs(x)/.095),2);
   const line=z>.07?.862+temple*.030:(z>-.02?.820:.780);
   if(y>line&&z<.155&&Math.abs(x)<.108){keep.set(i,gp.length/3);
    for(let k=0;k<3;k++){gp.push(pos[i*3+k]+nor[i*3+k]*.0028);gn.push(nor[i*3+k]);}
    gu.push(0,0);ga.push(.55+.45*Math.min(1,(y-line)/.03));}}
  for(let i=0;i<idx.length;i+=3){const t=[idx[i],idx[i+1],idx[i+2]];
   if(t.every(j=>keep.has(j)))gi.push(...t.map(j=>keep.get(j)));}
  return{pos:new Float32Array(gp),nor:new Float32Array(gn),
   uv:new Float32Array(gu),ao:new Float32Array(ga),idx:new Uint32Array(gi)}})();
 scene=[
  {m:{pos,nor,uv,ao,idx},tint:[.88,.76,.68],useTex:1,sss:DNA.sss,rough:DNA.rough},
  {m:garment(pos,nor),tint:[.10+DNA.cloth*.20,.13,.20],useTex:4,sss:.05,rough:.88,specS:.25},
  {m:scalp,tint:[.030,.023,.018],useTex:2,sss:.03,rough:.85,specS:.05},
  {m:hair(pos,nor),tint:[.075,.055,.042],useTex:2,sss:.06,rough:.55,specS:.9,hair:1},
  {m:sphere(.0293,.822,.121,.0135),tint:[1,1,1],useTex:3,sss:.1,rough:.08,specS:1.2},
  {m:sphere(-.0293,.822,.121,.0135),tint:[1,1,1],useTex:3,sss:.1,rough:.08,specS:1.2},
  {m:sphere(.0293,.822,.1245,.0142),tint:[.9,.95,1],useTex:2,sss:.05,rough:.03,specS:1.6,alpha:.16},
  {m:sphere(-.0293,.822,.1245,.0142),tint:[.9,.95,1],useTex:2,sss:.05,rough:.03,specS:1.6,alpha:.16},
  {m:browLash(),tint:[.06,.045,.035],useTex:2,sss:.03,rough:.6,specS:.7,hair:1}];
 for(const o of scene){o.vao=gl.createVertexArray();gl.bindVertexArray(o.vao);
  buf(o.m.pos,0,3);buf(o.m.nor,1,3);buf(o.m.uv,2,2);buf(o.m.ao,3,1);
  const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,o.m.idx,gl.STATIC_DRAW);}
 dirty=true;}
const textures={};
for(const[name,unit]of[['tex',0],['norm',1],['spec',2],['rough',3]]){
 const t=gl.createTexture();textures[name]=t;const img=new Image();
 img.onload=()=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,img);
  gl.generateMipmap(gl.TEXTURE_2D);dirty=true;};
 img.src=IMGS[name];}
// shadow map target (1024) + temporal accumulation target
const shadowTex=gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D,shadowTex);
gl.texImage2D(gl.TEXTURE_2D,0,gl.DEPTH_COMPONENT24,1024,1024,0,
 gl.DEPTH_COMPONENT,gl.UNSIGNED_INT,null);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
const shadowFBO=gl.createFramebuffer();
gl.bindFramebuffer(gl.FRAMEBUFFER,shadowFBO);
gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,shadowTex,0);
gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
const accumTex=gl.createTexture(),accumFBO=gl.createFramebuffer(),
      accumDepth=gl.createRenderbuffer();
let accumW=0,accumH=0,accum=0;
function sizeAccum(w,h){if(w===accumW&&h===accumH)return;accumW=w;accumH=h;accum=0;
 gl.bindTexture(gl.TEXTURE_2D,accumTex);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
 gl.bindFramebuffer(gl.FRAMEBUFFER,accumFBO);
 gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,accumTex,0);
 gl.bindRenderbuffer(gl.RENDERBUFFER,accumDepth);
 gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);
 gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,accumDepth);}
const quadVAO=gl.createVertexArray();gl.bindVertexArray(quadVAO);
buf(new Float32Array([-1,-1,3,-1,-1,3]),0,2);
let yaw=.18,pitch=.03,dist=.82,drag=null,lastInteract=performance.now();
const cv=document.getElementById('c');
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];lastInteract=performance.now();};
onpointerup=()=>drag=null;
onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;
 pitch=Math.max(-.6,Math.min(.6,pitch+(e.clientY-drag[1])*.006));
 drag=[e.clientX,e.clientY];lastInteract=performance.now();};
cv.onwheel=e=>{e.preventDefault();dist=Math.max(.45,Math.min(2.4,dist*(1+Math.sign(e.deltaY)*.08)));
 lastInteract=performance.now();};
const SCALES=[1,.86,.72,.625];let pressure=0,ema=8,frames=0;
const bench=new URLSearchParams(location.search).has('bench');
const shot=new URLSearchParams(location.search).has('shot');
const benchT=performance.now(),benchDts=[];
const sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>{const l=Math.hypot(...a)||1;return a.map(v=>v/l)};
function mul(A,B){const o=new Array(16).fill(0);
 for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=A[k*4+r]*B[c*4+k];
 return o}
function viewProj(eye,ctr,fov,aspect,n,fa){const f=1/Math.tan(fov/2);
 const P=[f/aspect,0,0,0,0,f,0,0,0,0,(fa+n)/(n-fa),-1,0,0,2*fa*n/(n-fa),0];
 const z=norm(sub(eye,ctr)),x=norm(cross([0,1,0],z)),y=cross(z,x);
 const V=[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,
  -dot(x,eye),-dot(y,eye),-dot(z,eye),1];
 return mul(P,V);}
function camMat(){const cy=Math.cos(yaw),sy=Math.sin(yaw),
 cp=Math.cos(pitch),sp=Math.sin(pitch);
 const eye=[sy*cp*dist,.72+sp*dist,cy*cp*dist];
 return{mvp:viewProj(eye,[0,.72,0],.84,cv.width/cv.height,.05,10),eye};}
const lightMVP=(()=>{const eye=[.65,1.15,.85],ctr=[0,.62,0];
 const z=norm(sub(eye,ctr)),x=norm(cross([0,1,0],z)),y=cross(z,x);
 const V=[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,
  -dot(x,eye),-dot(y,eye),-dot(z,eye),1];
 const r=.58,n=.1,f=3.5; // orthographic shadow camera: uniform depth, no acne
 const O=[1/r,0,0,0,0,1/r,0,0,0,0,-2/(f-n),0,0,0,-(f+n)/(f-n),1];
 return mul(O,V);})();
const HALTON=[[.5,.33],[.25,.67],[.75,.11],[.125,.44],[.625,.78],[.375,.22],[.875,.56],[.0625,.89]];
const hud=document.getElementById('hud');let last=performance.now(),drawCalls=0;
function frame(now){if(!(shot&&frames>16))requestAnimationFrame(frame);
 const dt=now-last;last=now;ema=ema*.92+Math.min(dt,100)*.08;frames++;
 if(bench&&frames>10)benchDts.push(dt);
 if(frames%30===0){if(ema>17&&pressure<3)pressure++;
  else if(ema<11&&pressure>0)pressure--;}
 const dpr=Math.min(devicePixelRatio||1,2)*SCALES[pressure];
 const w=Math.max(2,Math.floor(cv.clientWidth*dpr)),
       h=Math.max(2,Math.floor(cv.clientHeight*dpr));
 if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
 sizeAccum(w,h);
 const moving=bench||drag||dirty||now-lastInteract<160;
 if(moving)accum=0;
 drawCalls=0;
 // 1) shadow pass
 gl.bindFramebuffer(gl.FRAMEBUFFER,shadowFBO);gl.viewport(0,0,1024,1024);
 gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);
 gl.clearColor(1,1,1,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.useProgram(DP);gl.uniformMatrix4fv(DU('mvp'),false,lightMVP);
 scene.forEach((o,i)=>{if(o.alpha)return;gl.bindVertexArray(o.vao);
  let count=o.m.idx.length;
  if(i===3)count=Math.floor(count*[1,.75,.5,.3][pressure]/3)*3;
  gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,0);drawCalls++;});
 // 2) scene into accumulation target, jittered when refining
 gl.bindFramebuffer(gl.FRAMEBUFFER,accumFBO);gl.viewport(0,0,w,h);
 gl.enable(gl.DEPTH_TEST);
 if(accum===0){gl.clearColor(.043,.051,.063,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.disable(gl.BLEND);}
 else{gl.clear(gl.DEPTH_BUFFER_BIT);gl.enable(gl.BLEND);
  gl.blendColor(0,0,0,1/(accum+1));
  gl.blendFunc(gl.CONSTANT_ALPHA,gl.ONE_MINUS_CONSTANT_ALPHA);}
 const{mvp,eye}=camMat();
 if(!moving||accum>0){const j=HALTON[accum%8];
  mvp[8]+=(j[0]-.5)*2/w;mvp[9]+=(j[1]-.5)*2/h;}
 gl.useProgram(P);
 gl.uniformMatrix4fv(U('mvp'),false,mvp);
 gl.uniformMatrix4fv(U('lightMVP'),false,lightMVP);
 gl.uniform3fv(U('cam'),eye);
 [['tex',0],['norm',1],['spec',2],['rough',3]].forEach(([n,u])=>{
  gl.activeTexture(gl.TEXTURE0+u);gl.bindTexture(gl.TEXTURE_2D,textures[n]);});
 gl.activeTexture(gl.TEXTURE4);gl.bindTexture(gl.TEXTURE_2D,shadowTex);
 gl.uniform1i(U('tex'),0);gl.uniform1i(U('normTex'),1);
 gl.uniform1i(U('specTex'),2);gl.uniform1i(U('roughTex'),3);
 gl.uniform1i(U('shadowMap'),4);
 let tris=0;
 scene.forEach((o,i)=>{gl.bindVertexArray(o.vao);
  if(o.alpha&&accum===0){gl.enable(gl.BLEND);
   gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);}
  gl.uniform3fv(U('tint'),o.tint);gl.uniform1f(U('useTex'),o.useTex);
  gl.uniform1f(U('sss'),o.sss);gl.uniform1f(U('rough'),o.rough);
  gl.uniform1f(U('specS'),o.specS??.6);gl.uniform1f(U('hairMode'),o.hair?1:0);
  gl.uniform1f(U('alpha'),o.alpha??1);
  let count=o.m.idx.length;
  if(i===3)count=Math.floor(count*[1,.75,.5,.3][pressure]/3)*3;
  gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,0);
  tris+=count/3;drawCalls++;
  if(o.alpha&&accum===0){gl.disable(gl.BLEND);gl.depthMask(true);}});
 accum=moving?0:Math.min(accum+1,8);dirty=false;
 // 3) composite to screen
 gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);
 gl.disable(gl.DEPTH_TEST);gl.disable(gl.BLEND);
 gl.useProgram(QP);gl.bindVertexArray(quadVAO);
 gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,accumTex);
 gl.uniform1i(QU('tex'),0);gl.uniform2f(QU('px'),1/w,1/h);
 gl.drawArrays(gl.TRIANGLES,0,3);drawCalls++;
 const nav=performance.getEntriesByType('navigation')[0];
 const dl=nav&&nav.transferSize?nav.transferSize:
   document.documentElement.outerHTML.length;
 if(frames%5===0)hud.textContent=
  `frame ${ema.toFixed(2)} ms  ~${Math.min(240,1000/Math.max(ema,.01)).toFixed(0)} fps\n`+
  `pressure ${pressure} scale ${SCALES[pressure]} tris ${tris.toLocaleString()}\n`+
  `draw calls ${drawCalls} (budget 35)  download ${(dl/1e6).toFixed(2)} MB (gate 15)\n`+
  `temporal samples ${accum}/8  shadow 1024 PCF`;
 if(bench&&frames===250){const secs=(performance.now()-benchT)/1000;
  const sorted=[...benchDts].sort((a,b)=>a-b);
  const p95=sorted[Math.floor(sorted.length*.95)]||0;
  const avg=benchDts.reduce((s,v)=>s+v,0)/Math.max(1,benchDts.length);
  window.__bench={frames:250,secs:+secs.toFixed(2),fps:+(250/secs).toFixed(1),
   avgMs:+avg.toFixed(2),p95Ms:+p95.toFixed(2),drawCalls,tris,
   downloadMB:+(dl/1e6).toFixed(3),pressure,resolution:[w,h]};
  document.title='BENCH '+JSON.stringify(window.__bench);
  hud.textContent=document.title;}
 if(bench)yaw+=.01;}
const defs=[['jaw','Jaw',-1,1],['cheek','Cheekbones',-1,1],['nose','Nose',-1,1],
 ['brow','Brow ridge',-1,1],['lips','Lips',-1,1],['head','Head size',-1,1],
 ['neck','Neck',-1,1],['shoulder','Shoulders',-1,1],
 ['hairLen','Hair length',0,1],['hairDensity','Hair density',.1,1],
 ['sss','Skin SSS',0,1],['rough','Skin roughness',0,1],['cloth','Garment hue',0,1]];
const box=document.getElementById('sliders');
for(const[key,label,lo,hi]of defs){const l=document.createElement('label');
 l.textContent=label;const r=document.createElement('input');
 r.type='range';r.min=lo;r.max=hi;r.step=.01;r.value=DNA[key];
 r.oninput=()=>{DNA[key]=+r.value;rebuild();lastInteract=performance.now();};
 l.appendChild(r);box.appendChild(l);}
const dl2=(name,blob)=>{const a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download=name;a.click();};
document.getElementById('bObj').onclick=()=>{const pos=morph();
 let s='# Rattle Human Editor export, CC0 base\n';
 for(let i=0;i<NV;i++)s+=`v ${pos[i*3]} ${pos[i*3+1]} ${pos[i*3+2]}\n`;
 for(let i=0;i<idx.length;i+=3)s+=`f ${idx[i]+1} ${idx[i+1]+1} ${idx[i+2]+1}\n`;
 dl2('human.obj',new Blob([s],{type:'text/plain'}));};
document.getElementById('bPng').onclick=()=>cv.toBlob(b=>dl2('human.png',b));
document.getElementById('bJson').onclick=()=>
 dl2('human-dna.json',new Blob([JSON.stringify(DNA,null,2)],{type:'application/json'}));
rebuild();requestAnimationFrame(frame);
</script></body></html>
"""


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]); src = Path(sys.argv[2])
    print(json.dumps(build_editor(out, src), indent=2))
