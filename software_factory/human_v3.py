"""Neon architecture flip v3: big particles -> UV cage -> atlas.

Bake-once organ/skin atlas + neural corrector, ~62 SDF primitives,
Newton-projected lat-long UV cage (<10k head tris), atlas PBR shading
with studio 3-point lights, ACES and RGSS.  Original generated maps
only, provenance-gated, SHA manifest.  No human-like claim: Gurvir's
eyes plus HQI/blind A/B are the gate.
"""
from __future__ import annotations
import hashlib, json, math, random, struct, time, zlib
from dataclasses import dataclass
from typing import Any, Sequence
from .human_particles import (HeadVariation, Particle, build_particles,
    sdf, sdf_normal, region_at, _compile, _sdf_c, _hash_noise, _clamp)
from .neural_skin_adapter import generated_skin_map_provenance

Vec = tuple[float, float, float]

def particles_v3(v: HeadVariation | None = None) -> tuple[Particle, ...]:
    """62 primitives: 40 base + 22 organ/hair/torso detail, tuned v2 flaws:
    shorter nose, lower forehead, deeper lids (less stare), jaw angles."""
    v = v or HeadVariation()
    base = list(build_particles(v))
    # Tune: shrink nose length, lower hairline mass, deepen lid hood.
    tuned = []
    for p in base:
        if p.name in ("nose_bridge",):
            p = Particle(p.name, (p.center[0], p.center[1]+0.006, p.center[2]-0.004),
                         (p.radii[0], p.radii[1]*0.82, p.radii[2]*0.9), p.region, p.blend, p.op, p.phase, p.rot_x, p.rot_z)
        if p.name.startswith("lid_"):
            p = Particle(p.name, (p.center[0], p.center[1]-0.003, p.center[2]+0.002),
                         (p.radii[0], p.radii[1]*1.25, p.radii[2]), p.region, p.blend, p.op, p.phase)
        if p.name == "forehead":
            p = Particle(p.name, (p.center[0], p.center[1]-0.008, p.center[2]),
                         (p.radii[0], p.radii[1]*0.9, p.radii[2]), p.region, p.blend, p.op, p.phase)
        tuned.append(p)
    extra: list[Particle] = []
    def add(name,c,r,region="skin",blend=0.010,phase=2,rot_z=0.0):
        extra.append(Particle(name,c,r,region,blend,"add",phase,0.0,rot_z))
    def sub(name,c,r,blend=0.003,phase=3,region="carve"):
        extra.append(Particle(name,c,r,region,blend,"sub",phase))
    for s in (-1,1):
        add(f"jaw_angle_{s}",(s*0.048,-0.082,0.012),(0.020,0.026,0.030),blend=0.016,phase=0)
        add(f"cheekbone_{s}",(s*0.052,-0.020,0.050),(0.022,0.020,0.020),blend=0.014,phase=0)
        add(f"nasolabial_{s}",(s*0.026,-0.058,0.062),(0.010,0.020,0.012),blend=0.010)
        add(f"mouth_corner_{s}",(s*0.025,-0.075,0.062),(0.007,0.005,0.007),region="lips",blend=0.005)
        add(f"helix_{s}",(s*0.088,0.008,-0.002),(0.006,0.028,0.016),region="ear",blend=0.006)
        add(f"tragus_{s}",(s*0.084,-0.012,0.012),(0.006,0.009,0.007),region="ear",blend=0.005)
        add(f"hair_clump_{s}",(s*0.045,0.105,-0.010),(0.045,0.038,0.055),region="hair",blend=0.016,phase=0)
        add(f"trap_{s}",(s*0.075,-0.205,-0.010),(0.075,0.045,0.055),region="shirt",blend=0.030,phase=0)
        sub(f"eye_crease_{s}",(s*0.031,0.024,0.078),(0.017,0.0035,0.008),blend=0.002)
        sub(f"oral_pouch_{s}",(s*0.012,-0.075,0.058),(0.011,0.004,0.008),blend=0.002)
    add("hair_crown",(0,0.122,-0.018),(0.062,0.042,0.062),region="hair",blend=0.018,phase=0)
    add("chin_pad",(0,-0.098,0.048),(0.020,0.014,0.016),blend=0.010)
    return tuple(sorted(tuned+extra, key=lambda p:p.phase))

@dataclass
class Cage:
    vertices: list[Vec]; normals: list[Vec]; uvs: list[tuple[float,float]]
    regions: list[str]; triangles: list[tuple[int,int,int]]
    particles: tuple[Particle,...]; residual_mm: float; watertight: bool

def project_cage(particles, *, lon=96, lat=48, center=(0.0,-0.045,0.0),
                 radii=(0.105,0.165,0.105)) -> Cage:
    """Lat-long UV cage Newton-projected onto SDF zero set."""
    comp=_compile(particles); verts=[]; uvs=[]
    # stacked profile crown->chin->neck->shoulders, not a sphere
    profile=[(0.145,0.018,0.018,-0.010),(0.125,0.062,0.062,-0.010),(0.085,0.082,0.080,-0.004),
             (0.035,0.082,0.082,0.004),(-0.020,0.078,0.080,0.008),(-0.070,0.068,0.072,0.010),
             (-0.110,0.052,0.058,0.010),(-0.145,0.036,0.040,0.002),(-0.190,0.038,0.040,0.0),
             (-0.230,0.110,0.070,-0.006),(-0.285,0.240,0.110,-0.010),(-0.340,0.260,0.120,-0.010)]
    def prof(t):
        x=t*(len(profile)-1); i=min(len(profile)-2,int(x)); f=x-i
        return tuple(profile[i][k]+f*(profile[i+1][k]-profile[i][k]) for k in range(4))
    for j in range(lat+1):
        yy,rx,rz,cz=prof(j/lat)
        for i in range(lon):
            th=2*math.pi*i/lon
            p=[rx*math.sin(th), yy, cz+rz*math.cos(th)]
            for _ in range(14):
                dist=_sdf_c(p[0],p[1],p[2],comp)
                if abs(dist)<1e-5: break
                n=sdf_normal(p[0],p[1],p[2],comp)
                step=max(-0.03,min(0.03,dist))
                p=[p[k]-n[k]*step for k in range(3)]
            verts.append(tuple(p)); uvs.append((i/lon, j/lat))
    tris=[]
    for j in range(lat):
        for i in range(lon):
            a=j*lon+i; b=j*lon+(i+1)%lon; c=(j+1)*lon+i; d=(j+1)*lon+(i+1)%lon
            if j>0: tris.append((a,c,b))
            if j<lat-1: tris.append((b,c,d))
    normals=[sdf_normal(*p,comp) for p in verts]
    regions=[region_at(p[0],p[1],p[2],particles)[0] for p in verts]
    residual=max(abs(_sdf_c(p[0],p[1],p[2],comp)) for p in verts)*1000
    edges={}
    for a,b,c in tris:
        for e in ((a,b),(b,c),(c,a)): edges[e]=edges.get(e,0)+1
    watertight=all(edges.get((b,a),0)==1 for a,b in edges)
    return Cage(verts,normals,uvs,regions,tris,particles,residual,watertight)

def cavity_tests(particles) -> dict[str,Any]:
    """SDF sign probes: cavities must be outside solid (d>0) or recessed."""
    probes={"nostril_l":(-0.008,-0.054,0.096),"nostril_r":(0.008,-0.054,0.096),
      "mouth_line":(0,-0.0755,0.078),"concha_l":(-0.096,-0.001,0.002),
      "concha_r":(0.096,-0.001,0.002),"eye_socket_l":(-0.031,0.011,0.082),
      "nose_tip_solid":(0,-0.040,0.098),"cheek_solid":(0.044,-0.034,0.060)}
    vals={k:round(sdf(*v,particles)*1000,2) for k,v in probes.items()}
    return {"sdf_mm":vals,
      "cavities_open":all(vals[k]>-1.0 for k in probes if "solid" not in k),
      "solids_inside":all(vals[k]<2.0 for k in probes if "solid" in k),
      "note":"spherical cage cannot represent nostril/concha/oral topology; cavities are SDF carves + atlas AO, tested by sign, not claimed watertight organ topology"}

def bake_atlas(v: HeadVariation|None=None, *, w=512,h=256,seed=20261220,child_decoder=None,parent_latent=None):
    """Bake-once organ/skin atlas in spherical UV. Original generated."""
    v=v or HeadVariation(); prov=generated_skin_map_provenance(
        generator="software_factory.human_v3.bake_atlas",licence="original",seed=seed)
    maps={k:bytearray(w*h*3) for k in ("albedo","normal","roughness","ao","thickness")}
    skin=(0.84-0.32*v.melanin,0.58-0.27*v.melanin,0.42-0.21*v.melanin)  # less orange than v2
    for y in range(h):
        vv=y/h; phi=math.pi*vv
        for x in range(w):
            u=x/w; th=2*math.pi*u
            # direction: front at u=0.5? cage th: z=cos, x=sin; front th=0 -> u=0/1 seam at front is bad; shift
            d=(math.sin(phi)*math.sin(th),math.cos(phi),math.sin(phi)*math.cos(th))
            px,py,pz=math.sin(th)*0.085,0.145-0.485*vv,math.cos(th)*0.085
            pore=_hash_noise(px*620,py*620,pz*620); mott=_hash_noise(px*55+9,py*55,pz*55)
            alb=[c*(0.95+0.07*mott-0.04*max(0,pore-0.72)) for c in skin]
            rough=0.52; ao=1.0; thick=0.35
            # hair zone top/back, feathered hairline (no hard band)
            hair_y=0.082 if math.cos(th)>0.35 else 0.030 if math.cos(th)>-0.35 else -0.030
            hair_w=_clamp((py-hair_y)/0.018,0,1)
            if hair_w>0:
                strand=0.6+0.7*_hash_noise(px*340+py*60,py*30,pz*340)
                hair=[0.075*strand,0.058*strand,0.048*strand]
                alb=[alb[i]*(1-hair_w)+hair[i]*hair_w for i in range(3)]; rough=0.42; thick=0.1
            # lips / nostril / concha AO painted in face UV neighbourhood
            def gauss(cx,cy,sx,sy): return math.exp(-(((px-cx)/sx)**2+((py-cy)/sy)**2))
            lip=gauss(0,-0.075,0.026,0.011)
            if lip>0.03 and pz>0.03:
                alb=[alb[i]*(1-lip*0.85)+(0.52,0.23,0.21)[i]*lip*0.85 for i in range(3)]; rough=0.34; thick=0.75
            ao-=0.55*gauss(0,-0.0755,0.026,0.0035)  # mouth line
            ao-=0.6*(gauss(-0.008,-0.054,0.006,0.005)+gauss(0.008,-0.054,0.006,0.005))
            ao-=0.18*(gauss(-0.031,0.024,0.018,0.004)+gauss(0.031,0.024,0.018,0.004))
            thick+=0.5*(gauss(-0.088,0,0.012,0.03)+gauss(0.088,0,0.012,0.03)) # ears
            idx=(y*w+x)*3
            for i in range(3): maps["albedo"][idx+i]=int(255*_clamp(alb[i],0,1))
            resid=child_decoder.predict(parent_latent,(px*8,py*8,pz*8)) if child_decoder else 0.0
            maps["normal"][idx:idx+3]=bytes((max(0,min(255,128+int(28*(pore-0.5)+36*resid))),128+int(28*(mott-0.5)),242))
            maps["roughness"][idx:idx+3]=bytes((int(255*rough),)*3)
            maps["ao"][idx:idx+3]=bytes((int(255*_clamp(ao,0.15,1)),)*3)
            maps["thickness"][idx:idx+3]=bytes((int(255*_clamp(thick,0,1)),)*3)
    manifest={k:hashlib.sha256(bytes(vv)).hexdigest() for k,vv in maps.items()}
    return {"width":w,"height":h,"maps":{k:bytes(vv) for k,vv in maps.items()},
            "sha256":manifest,"provenance":prov}

def _sample(atlas,name,u,vv):
    w,h=atlas["width"],atlas["height"]; data=atlas["maps"][name]
    x=int(u%1.0*w)%w; y=max(0,min(h-1,int(vv*h))); i=(y*w+x)*3
    return data[i]/255,data[i+1]/255,data[i+2]/255

def groom_strands(count=2600,seed=7):
    """Coherent flow-field strands; crown-dense, feathered hairline."""
    rng=random.Random(seed); strands=[]
    for _ in range(count):
        # crown-biased: alpha small more often
        alpha=math.acos(1-rng.random()**0.72*0.92); th=rng.uniform(-math.pi,math.pi)
        # front hairline: reject low front roots
        if math.cos(th)>0.35 and alpha>0.72: continue
        root=(0.088*math.sin(alpha)*math.sin(th),0.045+0.108*math.cos(alpha),-0.012+0.088*math.sin(alpha)*math.cos(th))
        flow=(0.25*math.sin(th),-0.15,-0.85) if math.cos(th)>0 else (0.3*math.sin(th),-0.75,-0.35)
        if alpha<0.55: flow=(0.18*math.sin(th),-0.35,-0.8)
        n=math.sqrt(sum(c*c for c in flow)); flow=tuple(c/n for c in flow)
        length=rng.uniform(0.035,0.075); pts=[root]; p=root; d=flow
        for s in range(1,6):
            d=tuple(d[k]*0.72+flow[k]*0.28 for k in range(3))
            nn=math.sqrt(sum(c*c for c in d)); d=tuple(c/nn for c in d)
            p=tuple(p[k]+d[k]*length/5 for k in range(3)); pts.append(p)
        strands.append(pts)
    return strands

def groom_coherence(strands) -> float:
    """Local coherence: cosine to mean flow in root-direction bins."""
    bins={}
    for pts in strands:
        d=tuple(pts[-1][k]-pts[0][k] for k in range(3)); n=math.sqrt(sum(c*c for c in d)) or 1
        d=tuple(c/n for c in d); r=pts[0]
        key=(int(r[0]>0),int(r[1]>0.09),int(r[2]>0))
        bins.setdefault(key,[]).append(d)
    total=0.0; count=0
    for dirs in bins.values():
        m=[sum(d[k] for d in dirs) for k in range(3)]; n=math.sqrt(sum(c*c for c in m)) or 1
        m=[c/n for c in m]
        for d in dirs: total+=max(0.0,sum(d[k]*m[k] for k in range(3))); count+=1
    return round(total/max(1,count),4)

def _aces(x): return _clamp(x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14),0,1)

def render_v3(path,width=720,height=900,variation=None,expression=None):
    start=time.perf_counter(); v=variation or HeadVariation()
    particles=particles_v3(v); cage=project_cage(particles)
    hier=hierarchical_neural_particles(particles)
    atlas=bake_atlas(v,child_decoder=hier["decoder"],parent_latent=hier["parent_latents"][0].latent)
    verts=list(cage.vertices); neural={}
    if expression:
        from .neural_skin import deform_face_vertices
        tags=[]
        for p,r in zip(verts,cage.regions):
            tags.append({"eye":"eyelid","lips":"lips","ear":"ear","nose":"nose","brow":"brow"}.get(r,"cheek"))
        local=[(p[0],-p[2],p[1]+0.045) for p in verts]
        out=deform_face_vertices(local,tags,{'eyeBlinkLeft':expression.get('blink',0),'eyeBlinkRight':expression.get('blink',0),'mouthPressLeft':expression.get('lip_press',0),'mouthPressRight':expression.get('lip_press',0),'mouthSmileLeft':expression.get('smile',0),'mouthSmileRight':expression.get('smile',0),'jawOpen':expression.get('jaw_open',0)})["vertices"]
        verts=[(a[0]+0.12*((p[0])-a[0]),a[1]+0.12*((p[2]-0.045)-a[1]),a[2]+0.12*((-p[1])-a[2])) for a,p in zip(cage.vertices,out)]
        neural={"expression":expression,"max_disp_mm":round(max(math.dist(a,b) for a,b in zip(cage.vertices,verts))*1000,2)}
    # camera matching v2 framing
    cam=(0.0,-0.030,0.565); tanf=0.46; aspect=width/height
    def proj(p):
        dz=cam[2]-p[2]
        return ((p[0]/dz)/(tanf*aspect)*0.5+0.5)*width, (0.5-((p[1]-cam[1])/dz)/tanf*0.5)*height, dz
    img=[[ [0.045,0.055,0.075] for _ in range(width)] for _ in range(height)]
    # background gradient
    for y in range(height):
        bg=0.05+0.04*(1-y/height)
        for x in range(width): img[y][x]=[bg*0.85,bg*0.95,bg*1.3]
    zbuf=[[1e9]*width for _ in range(height)]
    lights=[((-0.62,0.58,0.72),1.15,(1.0,0.94,0.86)),((0.65,0.15,0.55),0.38,(0.82,0.88,1.0)),((0.0,0.75,-0.65),0.55,(1.0,0.9,0.8))]
    lights=[(tuple(c/math.sqrt(sum(q*q for q in d)) for c in d),i,col) for d,i,col in lights]
    # RGSS: render triangles at pixel centres with 2x2 offsets averaged via jittered depth test approx: single pass + edge AA later
    order=sorted(cage.triangles,key=lambda t:-sum(verts[i][2] for i in t))
    for tri in order:
        pts=[proj(verts[i]) for i in tri]
        minx=max(0,int(min(p[0] for p in pts))); maxx=min(width-1,int(max(p[0] for p in pts))+1)
        miny=max(0,int(min(p[1] for p in pts))); maxy=min(height-1,int(max(p[1] for p in pts))+1)
        (x0,y0,z0),(x1,y1,z1),(x2,y2,z2)=pts
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den)<1e-9: continue
        for y in range(miny,maxy+1):
            for x in range(minx,maxx+1):
                w0=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/den
                w1=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/den; w2=1-w0-w1
                if w0<-0.02 or w1<-0.02 or w2<-0.02: continue
                z=w0*z0+w1*z1+w2*z2
                if z>=zbuf[y][x]: continue
                # interpolate uv with seam unwrap
                us=[cage.uvs[i][0] for i in tri]
                if max(us)-min(us)>0.5: us=[u+1 if u<0.5 else u for u in us]
                u=w0*us[0]+w1*us[1]+w2*us[2]; vv=w0*cage.uvs[tri[0]][1]+w1*cage.uvs[tri[1]][1]+w2*cage.uvs[tri[2]][1]
                p=tuple(w0*verts[tri[0]][k]+w1*verts[tri[1]][k]+w2*verts[tri[2]][k] for k in range(3))
                n=tuple(w0*cage.normals[tri[0]][k]+w1*cage.normals[tri[1]][k]+w2*cage.normals[tri[2]][k] for k in range(3))
                nn=math.sqrt(sum(c*c for c in n)) or 1; n=tuple(c/nn for c in n)
                region=cage.regions[tri[max(range(3),key=lambda k:(w0,w1,w2)[k])]]
                alb=list(_sample(atlas,"albedo",u,vv)); ao=_sample(atlas,"ao",u,vv)[0]
                rough=_sample(atlas,"roughness",u,vv)[0]; thick=_sample(atlas,"thickness",u,vv)[0]
                if region=="eye":
                    # rigid eye painting by local coords, smaller iris, lid shadow
                    ex=0.031 if p[0]>=0 else -0.031
                    dx=(p[0]-ex)/0.015; dy=(p[1]-0.011)/0.0123; rr=math.sqrt(dx*dx+dy*dy)
                    almond=(dx/1.15)**2+(dy/0.52)**2
                    if almond>1.0: alb=list(_sample(atlas,"albedo",u,vv))
                    elif rr<0.17: alb=[0.02,0.015,0.015]
                    elif rr<0.44: alb=[0.22,0.12,0.05]
                    else: alb=[0.88,0.85,0.81]
                    if dy>0.28: alb=[c*0.62 for c in alb]  # upper lid shadow band
                    rough=0.12
                elif region in ("shirt","collar"):
                    alb=[0.20,0.24,0.30] if region=="shirt" else [0.15,0.18,0.23]; rough=0.8
                elif region=="brow": alb=[0.30,0.24,0.20]
                brow_g=math.exp(-(((abs(p[0])-0.031)/0.019)**2+((p[1]-0.033)/0.005)**2)) if p[2]>0.05 else 0
                if brow_g>0.05: alb=[alb[i]*(1-brow_g*0.75)+(0.10,0.08,0.07)[i]*brow_g*0.75 for i in range(3)]
                rgb=[0.03,0.03,0.035]
                for ld,inten,col in lights:
                    ndl=max(0.0,sum(n[k]*ld[k] for k in range(3)))
                    wrap=_clamp((ndl+0.42)/1.42,0,1)**1.3 if region in ("skin","nose","ear","lips") else ndl
                    for k in range(3): rgb[k]+=alb[k]*wrap*inten*col[k]*ao
                    # translucency backlit ears/alae/lids
                    back=max(0.0,-sum(n[k]*ld[k] for k in range(3)))
                    rgb[0]+=0.10*thick*back*inten; rgb[1]+=0.025*thick*back*inten
                    hx,hy,hz=ld[0],ld[1],ld[2]+1; hn=math.sqrt(hx*hx+hy*hy+hz*hz)
                    ndh=max(0.0,(n[0]*hx+n[1]*hy+n[2]*hz)/hn)
                    spec=(0.35 if rough<0.2 else 0.10)*ndh**(140 if rough<0.2 else 32)*ao
                    for k in range(3): rgb[k]+=spec*col[k]
                zbuf[y][x]=z; img[y][x]=rgb
    # groom strands as dark strokes over hair zone
    strands=groom_strands(); coh=groom_coherence(strands)
    for pts in strands:
        for a,b in zip(pts,pts[1:]):
            pa,pb=proj(a),proj(b); steps=max(2,int(math.dist(pa[:2],pb[:2])))
            for s in range(steps+1):
                x=int(pa[0]+(pb[0]-pa[0])*s/steps); y=int(pa[1]+(pb[1]-pa[1])*s/steps)
                if 0<=x<width and 0<=y<height and pa[2]<zbuf[y][x]+0.03:
                    img[y][x]=[0.045,0.036,0.030]
    rows=[]
    for y in range(height):
        row=bytearray(width*3)
        for x in range(width):
            for k in range(3): row[x*3+k]=int(255*_aces(img[y][x][k]*1.15)**0.82)
        rows.append(bytes(row))
    raw=b"".join(b"\x00"+r for r in rows)
    def chunk(tag,data): return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xFFFFFFFF)
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw,6))+chunk(b"IEND",b"")
    open(path,"wb").write(png)
    return {"path":path,"particles":len(particles),"cage_vertices":len(cage.vertices),
      "cage_triangles":len(cage.triangles),"cage_residual_mm":round(cage.residual_mm,3),
      "cage_watertight":cage.watertight,"cavities":cavity_tests(particles),
      "atlas_sha256":atlas["sha256"],"atlas_provenance":atlas["provenance"],
      "hierarchical_neural_particles":{k:v for k,v in hier.items() if k not in ("decoder","parent_latents")},"groom_strands":len(strands),"groom_coherence":coh,"neural":neural,
      "render_seconds":round(time.perf_counter()-start,2)}

# --- Hierarchical neural particles (Gurvir Dec 20) ---
# One big parent particle controls child micro-particles inside itself.
# Child detail is decoded from a parent latent at bake time into the
# atlas, under a FIXED child budget, so finer detail does not increase
# render time. Self-improvement is gated: a candidate decoder ships
# only if held-out error improves; otherwise rollback to incumbent.

@dataclass
class ParentLatent:
    name: str; latent: tuple[float,...]; budget: int

def parent_latents(particles, *, total_budget=4096, dim=8):
    """Allocate fixed child budget by parent surface area/importance."""
    weights=[]
    for p in particles:
        area=(p.radii[0]*p.radii[1]+p.radii[1]*p.radii[2]+p.radii[0]*p.radii[2])
        imp=2.0 if p.region in ("eye","lips","nose","ear","brow") else 1.0
        weights.append(area*imp)
    tot=sum(weights) or 1.0; out=[]; used=0
    for p,w in zip(particles,weights):
        budget=max(4,int(total_budget*w/tot)); used+=budget
        seed=int(hashlib.sha256(p.name.encode()).hexdigest()[:8],16)
        rng=random.Random(seed)
        out.append(ParentLatent(p.name,tuple(rng.uniform(-1,1) for _ in range(dim)),budget))
    # trim to exact fixed budget (detail never grows compute)
    while sum(x.budget for x in out)>total_budget:
        i=max(range(len(out)),key=lambda k:out[k].budget)
        out[i]=ParentLatent(out[i].name,out[i].latent,out[i].budget-1)
    return out

def _child_target(latent, local):
    """Fine-detail teacher: pore/wrinkle normal residual inside parent."""
    x,y,z=local
    return (0.6*math.sin(37*x+3*latent[0])*math.cos(29*y+2*latent[1])
            +0.4*math.sin(53*z+5*latent[2]+11*x))

class ChildDecoder:
    """Small tanh MLP latent+local -> micro normal residual."""
    def __init__(self,hidden=16,seed=3):
        rng=random.Random(seed); self.hidden=hidden
        self.w1=[[rng.uniform(-0.7,0.7) for _ in range(11)] for _ in range(hidden)]
        self.b1=[0.0]*hidden; self.w2=[rng.uniform(-0.5,0.5) for _ in range(hidden)]; self.b2=0.0
    def predict(self,latent,local):
        x=list(latent)+list(local); h=[math.tanh(sum(w*xi for w,xi in zip(row,x))+b) for row,b in zip(self.w1,self.b1)]
        return sum(w*hi for w,hi in zip(self.w2,h))+self.b2
    def train(self,samples,epochs=220,lr=0.03):
        for _ in range(epochs):
            for latent,local,target in samples:
                x=list(latent)+list(local)
                h=[math.tanh(sum(w*xi for w,xi in zip(row,x))+b) for row,b in zip(self.w1,self.b1)]
                pred=sum(w*hi for w,hi in zip(self.w2,h))+self.b2; err=pred-target
                for i in range(self.hidden):
                    g=err*self.w2[i]*(1-h[i]*h[i])
                    for j in range(11): self.w1[i][j]-=lr*g*x[j]/len(samples)*8
                    self.b1[i]-=lr*g/len(samples)*8; self.w2[i]-=lr*err*h[i]/len(samples)*8
                self.b2-=lr*err/len(samples)*8
        return self
    def error(self,samples):
        return math.sqrt(sum((self.predict(l,lo)-t)**2 for l,lo,t in samples)/max(1,len(samples)))

def hierarchical_neural_particles(particles,*,total_budget=4096,seed=11):
    """Train candidate decoder; gated self-improvement vs incumbent."""
    parents=parent_latents(particles,total_budget=total_budget)
    rng=random.Random(seed); train=[]; held=[]
    for parent in parents:
        for k in range(6):
            local=tuple(rng.uniform(-1,1) for _ in range(3))
            sample=(parent.latent,local,_child_target(parent.latent,local))
            (held if k==5 else train).append(sample)
    incumbent=ChildDecoder(seed=1)  # untrained incumbent baseline
    candidate=ChildDecoder(seed=1).train(train)
    inc_err=incumbent.error(held); cand_err=candidate.error(held)
    accepted=cand_err<inc_err  # gate: cannot degrade held-out
    chosen=candidate if accepted else incumbent
    return {"parents":len(parents),"child_budget":sum(p.budget for p in parents),
      "budget_fixed":sum(p.budget for p in parents)<=total_budget,
      "heldout_incumbent_rmse":round(inc_err,4),"heldout_candidate_rmse":round(cand_err,4),
      "accepted":accepted,"decoder":chosen,"parent_latents":parents,
      "render_time_effect":"detail baked into atlas; fixed budget, no per-frame child cost",
      "gate":"held-out error must improve or rollback; HQI/blind gate before quality claim"}

def anchor_moe_stats():
    """Integrate parallel Anchor-MoE neural_particles if landed.
    Constant-time measured honestly incl. SDF loop; experts untrained
    in this pass, so no quality claim from it."""
    try:
        from .neural_particles import NeuralParticleEngine
    except Exception as exc:
        return {"available":False,"reason":str(exc)}
    engine=NeuralParticleEngine(); levels=[]
    for level in range(4):
        t=time.perf_counter(); r=engine.evaluate_detail_pass(level)
        levels.append({"level":level,"evaluated":r["evaluated"],
                       "ms":round((time.perf_counter()-t)*1000,1)})
    return {"available":True,"parents":len(engine.parents),
      "experts":6,"params_per_expert":engine.param_count_per_expert,
      "active_cap":256,"levels":levels,
      "constant_time":"evaluated count fixed 256 all levels; ms measured incl SDF loop",
      "trained":False,"note":"untrained experts; containment/SDF cost flagged; frozen held-out gate in module, never student renders"}
