//! Rust runtime for the Blender-authored human (see blender_rust.py contract).
//! Loads GLB (skinning + 67 morphs + idle), applies lipsync + procedural
//! blink/gaze/breathing, generates hair cards + verlet cloth, renders with
//! wrap-diffuse SSS approximation. CPU reference renderer always available;
//! wgpu offscreen path behind `gpu` feature (same vertex math in WGSL).
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

type V3 = [f32; 3];
type M4 = [f32; 16]; // column-major

fn mat_mul(a: &M4, b: &M4) -> M4 {
    let mut o = [0f32; 16];
    for c in 0..4 { for r in 0..4 {
        o[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
    } }
    o
}
fn mat_point(m: &M4, p: V3) -> V3 {
    [m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12],
     m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13],
     m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14]]
}
fn mat_dir(m: &M4, p: V3) -> V3 {
    let v = [m[0]*p[0]+m[4]*p[1]+m[8]*p[2],
             m[1]*p[0]+m[5]*p[1]+m[9]*p[2],
             m[2]*p[0]+m[6]*p[1]+m[10]*p[2]];
    let n = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt().max(1e-9);
    [v[0]/n, v[1]/n, v[2]/n]
}
fn trs(t: V3, q: [f32;4], s: V3) -> M4 {
    let (x,y,z,w) = (q[0],q[1],q[2],q[3]);
    let r = [1.0-2.0*(y*y+z*z), 2.0*(x*y+z*w), 2.0*(x*z-y*w),
             2.0*(x*y-z*w), 1.0-2.0*(x*x+z*z), 2.0*(y*z+x*w),
             2.0*(x*z+y*w), 2.0*(y*z-x*w), 1.0-2.0*(x*x+y*y)];
    [r[0]*s[0],r[3]*s[0],r[6]*s[0],0.0, r[1]*s[1],r[4]*s[1],r[7]*s[1],0.0,
     r[2]*s[2],r[5]*s[2],r[8]*s[2],0.0, t[0],t[1],t[2],1.0]
}
fn slerp(q1: [f32;4], mut q2: [f32;4], f: f32) -> [f32;4] {
    let mut dot: f32 = q1.iter().zip(&q2).map(|(a,b)| a*b).sum();
    if dot < 0.0 { q2 = q2.map(|v| -v); dot = -dot; }
    let q = if dot > 0.9995 {
        [0,1,2,3].map(|i| q1[i] + f*(q2[i]-q1[i]))
    } else {
        let th = dot.min(1.0).acos();
        let (s1, s2) = (((1.0-f)*th).sin()/th.sin(), (f*th).sin()/th.sin());
        [0,1,2,3].map(|i| s1*q1[i] + s2*q2[i])
    };
    let n = q.iter().map(|v| v*v).sum::<f32>().sqrt().max(1e-9);
    q.map(|v| v/n)
}

// ---- procedural layer: mirror of blender_rust.procedural_weights ----------
fn procedural_weights(t: f32, lip: &HashMap<String, f32>) -> HashMap<String, f32> {
    let mut w = lip.clone();
    let phase = (t % 3.7) / 3.7;
    let blink = if phase < 0.1 { (-((phase-0.02)/0.012).powi(2)).exp() } else { 0.0 };
    for k in ["eyeBlinkLeft","eyeBlinkRight"] {
        let e = w.entry(k.into()).or_insert(0.0); *e = e.max(blink);
    }
    let k = (t / 0.9) as i32;
    let gx = (k as f32 * 12.9898).sin() * 0.6;
    let gy = (k as f32 * 78.233).cos() * 0.4;
    w.insert("eyeLookOutLeft".into(), gx.max(0.0)*0.7);
    w.insert("eyeLookInRight".into(), gx.max(0.0)*0.7);
    w.insert("eyeLookInLeft".into(), (-gx).max(0.0)*0.7);
    w.insert("eyeLookOutRight".into(), (-gx).max(0.0)*0.7);
    w.insert("eyeLookUpLeft".into(), gy.max(0.0)*0.6);
    w.insert("eyeLookUpRight".into(), gy.max(0.0)*0.6);
    w.insert("eyeLookDownLeft".into(), (-gy).max(0.0)*0.6);
    w.insert("eyeLookDownRight".into(), (-gy).max(0.0)*0.6);
    *w.entry("jawOpen".into()).or_insert(0.0) += 0.01 * (1.0 + (t*1.7).sin());
    w.retain(|_, v| *v > 1e-4);
    w
}
fn breathing_scale(t: f32) -> f32 { 1.0 + 0.012 * (t * 2.0 * std::f32::consts::PI / 4.0).sin() }

// ---- GLB -------------------------------------------------------------------
struct Glb { g: Value, bin: Vec<u8> }
impl Glb {
    fn load(path: &str) -> Glb {
        let d = std::fs::read(path).expect("read glb");
        assert_eq!(&d[0..4], b"glTF");
        let ln = u32::from_le_bytes(d[12..16].try_into().unwrap()) as usize;
        let g: Value = serde_json::from_slice(&d[20..20+ln]).unwrap();
        let off = 20 + ln;
        let bln = u32::from_le_bytes(d[off..off+4].try_into().unwrap()) as usize;
        Glb { g, bin: d[off+8..off+8+bln].to_vec() }
    }
    fn accessor(&self, idx: usize) -> Vec<Vec<f32>> {
        let a = &self.g["accessors"][idx];
        let n = match a["type"].as_str().unwrap() {
            "SCALAR"=>1,"VEC2"=>2,"VEC3"=>3,"VEC4"=>4,"MAT4"=>16,_=>1 };
        let ct = a["componentType"].as_u64().unwrap();
        let size = match ct { 5120|5121=>1, 5122|5123=>2, _=>4 };
        let count = a["count"].as_u64().unwrap() as usize;
        let mut out = vec![vec![0f32; n]; count];
        let read = |buf: &[u8], base: usize, i: usize, stride: usize| -> Vec<f32> {
            (0..n).map(|k| {
                let o = base + i*stride + k*size;
                match ct {
                    5126 => f32::from_le_bytes(buf[o..o+4].try_into().unwrap()),
                    5125 => u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as f32,
                    5123 => u16::from_le_bytes(buf[o..o+2].try_into().unwrap()) as f32,
                    5122 => i16::from_le_bytes(buf[o..o+2].try_into().unwrap()) as f32,
                    5121 => buf[o] as f32,
                    _ => buf[o] as i8 as f32,
                }
            }).collect()
        };
        if let Some(bvi) = a["bufferView"].as_u64() {
            let bv = &self.g["bufferViews"][bvi as usize];
            let stride = bv["byteStride"].as_u64().unwrap_or((size*n) as u64) as usize;
            let base = bv["byteOffset"].as_u64().unwrap_or(0) as usize
                     + a["byteOffset"].as_u64().unwrap_or(0) as usize;
            for i in 0..count { out[i] = read(&self.bin, base, i, stride); }
        }
        if let Some(sp) = a.get("sparse") {
            let ibv = &self.g["bufferViews"][sp["indices"]["bufferView"].as_u64().unwrap() as usize];
            let ict = sp["indices"]["componentType"].as_u64().unwrap();
            let isize = if ict == 5123 {2} else if ict == 5121 {1} else {4};
            let vbv = &self.g["bufferViews"][sp["values"]["bufferView"].as_u64().unwrap() as usize];
            let ibase = ibv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let vbase = vbv["byteOffset"].as_u64().unwrap_or(0) as usize;
            for k in 0..sp["count"].as_u64().unwrap() as usize {
                let o = ibase + k*isize;
                let vi = match ict {
                    5123 => u16::from_le_bytes(self.bin[o..o+2].try_into().unwrap()) as usize,
                    5121 => self.bin[o] as usize,
                    _ => u32::from_le_bytes(self.bin[o..o+4].try_into().unwrap()) as usize,
                };
                out[vi] = read(&self.bin, vbase, k, size*n);
            }
        }
        out
    }
}

struct Human {
    pos: Vec<V3>, normal: Vec<V3>, uv: Vec<[f32;2]>,
    joints: Vec<[usize;4]>, weights: Vec<[f32;4]>, indices: Vec<u32>,
    morph_names: Vec<String>, morphs: Vec<Vec<V3>>,
    glb: Glb, texture: image::RgbImage,
    channels: Vec<(usize, String, Vec<f32>, Vec<Vec<f32>>)>, // node,path,times,vals (cached)
}
impl Human {
    fn load(path: &str) -> Human {
        let glb = Glb::load(path);
        let prim = glb.g["meshes"][0]["primitives"][0].clone();
        let at = |name: &str| glb.accessor(prim["attributes"][name].as_u64().unwrap() as usize);
        let v3 = |v: Vec<Vec<f32>>| v.iter().map(|p| [p[0],p[1],p[2]]).collect::<Vec<V3>>();
        let pos = v3(at("POSITION"));
        let normal = v3(at("NORMAL"));
        let uv = at("TEXCOORD_0").iter().map(|p| [p[0],p[1]]).collect();
        let joints = at("JOINTS_0").iter()
            .map(|p| [p[0] as usize,p[1] as usize,p[2] as usize,p[3] as usize]).collect();
        let weights = at("WEIGHTS_0").iter()
            .map(|p| [p[0],p[1],p[2],p[3]]).collect();
        let indices = glb.accessor(prim["indices"].as_u64().unwrap() as usize)
            .iter().map(|p| p[0] as u32).collect();
        let morph_names: Vec<String> = glb.g["meshes"][0]["extras"]["targetNames"]
            .as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().into()).collect())
            .unwrap_or_default();
        let morphs = prim["targets"].as_array().map(|ts| ts.iter()
            .map(|t| v3(glb.accessor(t["POSITION"].as_u64().unwrap() as usize)))
            .collect()).unwrap_or_default();
        // baseColor texture
        let tex_idx = glb.g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64().unwrap_or(1) as usize;
        let img_idx = glb.g["textures"][tex_idx]["source"].as_u64().unwrap() as usize;
        let bv = &glb.g["bufferViews"][glb.g["images"][img_idx]["bufferView"].as_u64().unwrap() as usize];
        let (o, l) = (bv["byteOffset"].as_u64().unwrap_or(0) as usize,
                      bv["byteLength"].as_u64().unwrap() as usize);
        let texture = image::load_from_memory(&glb.bin[o..o+l]).unwrap()
            .resize(1024, 1024, image::imageops::FilterType::Triangle).to_rgb8();
        let channels = glb.g["animations"][0]["channels"].as_array().unwrap().iter().map(|ch| {
            let samp = &glb.g["animations"][0]["samplers"][ch["sampler"].as_u64().unwrap() as usize];
            (ch["target"]["node"].as_u64().unwrap() as usize,
             ch["target"]["path"].as_str().unwrap().to_string(),
             glb.accessor(samp["input"].as_u64().unwrap() as usize).iter().map(|p| p[0]).collect(),
             glb.accessor(samp["output"].as_u64().unwrap() as usize))
        }).collect();
        Human { pos, normal, uv, joints, weights, indices, morph_names, morphs, glb, texture, channels }
    }
    fn joint_matrices(&self, t: f32) -> Vec<M4> {
        // sample idle (channels cached at load)
        let mut over: HashMap<usize, HashMap<String, Vec<f32>>> = HashMap::new();
        for (node, path, times, vals) in &self.channels {
            let tt = t % times[times.len()-1];
            let mut i = 0;
            while i + 2 < times.len() && times[i+1] < tt { i += 1; }
            let span = times[i+1] - times[i];
            let f = if span <= 0.0 {0.0} else {((tt-times[i])/span).clamp(0.0,1.0)};
            let v: Vec<f32> = if path == "rotation" {
                slerp(vals[i][..4].try_into().unwrap(), vals[i+1][..4].try_into().unwrap(), f).to_vec()
            } else {
                vals[i].iter().zip(&vals[i+1]).map(|(a,b)| a + f*(b-a)).collect()
            };
            over.entry(*node).or_default().insert(path.clone(), v);
        }
        let nodes = self.glb.g["nodes"].as_array().unwrap();
        let mut parent: HashMap<usize, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            if let Some(cs) = n["children"].as_array() {
                for c in cs { parent.insert(c.as_u64().unwrap() as usize, i); }
            }
        }
        fn global(i: usize, nodes: &[Value], parent: &HashMap<usize,usize>,
                  over: &HashMap<usize, HashMap<String, Vec<f32>>>, t: f32,
                  cache: &mut HashMap<usize, M4>) -> M4 {
            if let Some(m) = cache.get(&i) { return *m; }
            let n = &nodes[i];
            let get = |path: &str, def: &[f32]| -> Vec<f32> {
                if let Some(v) = over.get(&i).and_then(|m| m.get(path)) { return v.clone(); }
                n[path].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap() as f32).collect())
                    .unwrap_or_else(|| def.to_vec())
            };
            let tr = get("translation", &[0.0,0.0,0.0]);
            let ro = get("rotation", &[0.0,0.0,0.0,1.0]);
            let mut sc = get("scale", &[1.0,1.0,1.0]);
            if n["name"].as_str() == Some("mixamorig:Spine2") {
                let b = breathing_scale(t); sc[0] *= b; sc[2] *= b;
            }
            let local = trs([tr[0],tr[1],tr[2]], [ro[0],ro[1],ro[2],ro[3]], [sc[0],sc[1],sc[2]]);
            let m = match parent.get(&i) {
                Some(&p) => mat_mul(&global(p, nodes, parent, over, t, cache), &local),
                None => local,
            };
            cache.insert(i, m); m
        }
        let skin = &self.glb.g["skins"][0];
        let ibm = self.glb.accessor(skin["inverseBindMatrices"].as_u64().unwrap() as usize);
        let mut cache = HashMap::new();
        skin["joints"].as_array().unwrap().iter().enumerate().map(|(j, node)| {
            let g = global(node.as_u64().unwrap() as usize, nodes, &parent, &over, t, &mut cache);
            let mut m = [0f32;16]; m.copy_from_slice(&ibm[j][..16]);
            mat_mul(&g, &m)
        }).collect()
    }
    fn deform(&self, t: f32, w: &HashMap<String, f32>) -> (Vec<V3>, Vec<V3>) {
        let mats = self.joint_matrices(t);
        let active: Vec<(f32, &Vec<V3>)> = w.iter().filter_map(|(name, weight)| {
            self.morph_names.iter().position(|n| n == name)
                .map(|i| (*weight, &self.morphs[i]))
        }).collect();
        let mut pos = Vec::with_capacity(self.pos.len());
        let mut nor = Vec::with_capacity(self.pos.len());
        for vi in 0..self.pos.len() {
            let mut p = self.pos[vi];
            for (weight, deltas) in &active {
                let d = deltas[vi];
                p = [p[0]+weight*d[0], p[1]+weight*d[1], p[2]+weight*d[2]];
            }
            let (mut acc, mut nacc) = ([0f32;3], [0f32;3]);
            for slot in 0..4 {
                let weight = self.weights[vi][slot];
                if weight == 0.0 { continue; }
                let m = &mats[self.joints[vi][slot]];
                let sp = mat_point(m, p);
                let sn = mat_dir(m, self.normal[vi]);
                for k in 0..3 { acc[k] += weight*sp[k]; nacc[k] += weight*sn[k]; }
            }
            pos.push(acc); nor.push(nacc);
        }
        (pos, nor)
    }
}

// ---- cloth: verlet cape pinned at shoulders --------------------------------
struct Cloth { p: Vec<V3>, prev: Vec<V3>, cols: usize, rows: usize }
impl Cloth {
    fn new() -> Cloth {
        let (cols, rows) = (13, 11);
        let mut p = Vec::new();
        for r in 0..rows { for c in 0..cols {
            p.push([-0.15 + 0.30*c as f32/(cols-1) as f32,
                    0.84 - 0.045*r as f32, 0.085 + 0.004*r as f32]);
        } }
        Cloth { prev: p.clone(), p, cols, rows }
    }
    fn step(&mut self, t: f32) {
        let dt = 1.0/60.0;
        for i in 0..self.p.len() {
            if i < self.cols { continue; } // pinned top row
            let cur = self.p[i];
            let vel = [cur[0]-self.prev[i][0], cur[1]-self.prev[i][1], cur[2]-self.prev[i][2]];
            self.prev[i] = cur;
            let wind = 0.35 * (t*2.1 + cur[1]*6.0).sin();
            self.p[i] = [cur[0]+vel[0]*0.98,
                         cur[1]+vel[1]*0.98 - 9.8*dt*dt,
                         cur[2]+vel[2]*0.98 + wind*dt*dt];
        }
        let rest_x = 0.30/(self.cols-1) as f32;
        for _ in 0..3 {
            for r in 0..self.rows { for c in 0..self.cols {
                let i = r*self.cols + c;
                if c+1 < self.cols { self.constrain(i, i+1, rest_x); }
                if r+1 < self.rows { self.constrain(i, i+self.cols, 0.045); }
            } }
            // capsule collision around spine (x=0,z=0,r=0.075) for y<0.85
            for i in self.cols..self.p.len() {
                let p = self.p[i];
                if p[1] < 0.85 {
                    let d = (p[0]*p[0] + p[2]*p[2]).sqrt();
                    if d < 0.075 && d > 1e-6 {
                        self.p[i][0] *= 0.075/d; self.p[i][2] *= 0.075/d;
                    }
                }
            }
        }
    }
    fn constrain(&mut self, a: usize, b: usize, rest: f32) {
        let (pa, pb) = (self.p[a], self.p[b]);
        let d = [pb[0]-pa[0], pb[1]-pa[1], pb[2]-pa[2]];
        let len = (d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt().max(1e-9);
        let diff = (len-rest)/len;
        let (wa, wb) = if a < self.cols { (0.0, 1.0) } else { (0.5, 0.5) };
        for k in 0..3 {
            self.p[a][k] += d[k]*diff*wa;
            self.p[b][k] -= d[k]*diff*wb;
        }
    }
}

// ---- CPU reference renderer: wrap SSS approx + specular + ACES -------------
struct Cam { target: V3, dist: f32, yaw: f32, pitch: f32 }
fn render(h: &Human, pos: &[V3], nor: &[V3], cloth: &Cloth,
          cam: &Cam, wpx: usize, hpx: usize) -> image::RgbImage {
    let mut img = image::RgbImage::new(wpx as u32, hpx as u32);
    let mut zbuf = vec![f32::INFINITY; wpx*hpx];
    for y in 0..hpx { for x in 0..wpx {
        let g = 28.0 + 40.0 * (1.0 - y as f32/hpx as f32);
        img.put_pixel(x as u32, y as u32, image::Rgb([g as u8, (g*1.05) as u8, (g*1.25) as u8]));
    } }
    let eye = [cam.target[0] + cam.dist*cam.yaw.sin()*cam.pitch.cos(),
               cam.target[1] + cam.dist*cam.pitch.sin(),
               cam.target[2] + cam.dist*cam.yaw.cos()*cam.pitch.cos()];
    let fwd = norm3(sub3(cam.target, eye));
    let right = norm3(cross3(fwd, [0.0,1.0,0.0]));
    let up = cross3(right, fwd);
    let focal = hpx as f32 * 1.15;
    let project = |p: V3| -> Option<(f32,f32,f32)> {
        let d = sub3(p, eye);
        let z = dot3(d, fwd);
        if z < 0.02 { return None; }
        Some((wpx as f32/2.0 + focal*dot3(d,right)/z,
              hpx as f32/2.0 - focal*dot3(d,up)/z, z))
    };
    let light = norm3([0.55, 0.75, 0.65]);
    let tri = |a: V3, b: V3, c: V3, na: V3, nb: V3, nc: V3,
                   uva: [f32;2], uvb: [f32;2], uvc: [f32;2],
                   tint: Option<[f32;3]>, img: &mut image::RgbImage, zbuf: &mut Vec<f32>| {
        let (pa, pb, pc) = match (project(a), project(b), project(c)) {
            (Some(x), Some(y), Some(z)) => (x,y,z), _ => return };
        let area = (pb.0-pa.0)*(pc.1-pa.1) - (pc.0-pa.0)*(pb.1-pa.1);
        if area.abs() < 1e-6 { return; }
        let (minx, maxx) = (pa.0.min(pb.0).min(pc.0).floor().max(0.0) as i32,
                            pa.0.max(pb.0).max(pc.0).ceil().min(wpx as f32-1.0) as i32);
        let (miny, maxy) = (pa.1.min(pb.1).min(pc.1).floor().max(0.0) as i32,
                            pa.1.max(pb.1).max(pc.1).ceil().min(hpx as f32-1.0) as i32);
        for y in miny..=maxy { for x in minx..=maxx {
            let (fx, fy) = (x as f32+0.5, y as f32+0.5);
            let w0 = ((pb.0-fx)*(pc.1-fy)-(pc.0-fx)*(pb.1-fy))/area;
            let w1 = ((pc.0-fx)*(pa.1-fy)-(pa.0-fx)*(pc.1-fy))/area;
            let w2 = 1.0-w0-w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 { continue; }
            let z = w0*pa.2 + w1*pb.2 + w2*pc.2;
            let idx = y as usize*wpx + x as usize;
            if z >= zbuf[idx] { continue; }
            let n = norm3([w0*na[0]+w1*nb[0]+w2*nc[0],
                           w0*na[1]+w1*nb[1]+w2*nc[1],
                           w0*na[2]+w1*nb[2]+w2*nc[2]]);
            let base: [f32;3] = if let Some(t) = tint { t } else {
                let u = (w0*uva[0]+w1*uvb[0]+w2*uvc[0]).rem_euclid(1.0);
                let v = (w0*uva[1]+w1*uvb[1]+w2*uvc[1]).rem_euclid(1.0);
                let px = h.texture.get_pixel(
                    (u*(h.texture.width()-1) as f32) as u32,
                    (v*(h.texture.height()-1) as f32) as u32);
                [px[0] as f32/255.0, px[1] as f32/255.0, px[2] as f32/255.0]
            };
            // wrap diffuse (SSS approx) + back-scatter tint + GGX-ish spec
            let ndl = dot3(n, light);
            let wrap = ((ndl + 0.5)/1.5).clamp(0.0, 1.0).powf(1.6);
            let view = norm3(sub3(eye, [w0*a[0]+w1*b[0]+w2*c[0],
                                        w0*a[1]+w1*b[1]+w2*c[1],
                                        w0*a[2]+w1*b[2]+w2*c[2]]));
            let hv = norm3([light[0]+view[0], light[1]+view[1], light[2]+view[2]]);
            let spec = dot3(n, hv).clamp(0.0,1.0).powf(90.0) * 0.35;
            let sss = (-ndl).clamp(0.0,1.0) * 0.18;
            let mut col = [0f32;3];
            for k in 0..3 {
                let lin = base[k].powf(2.2);
                let sss_tint = [0.55,0.16,0.10][k];
                let v = lin*(0.16 + 1.05*wrap) + sss*sss_tint*lin.max(0.05) + spec;
                col[k] = aces(v*1.15).powf(1.0/2.2);
            }
            zbuf[idx] = z;
            img.put_pixel(x as u32, y as u32, image::Rgb(
                [(col[0]*255.0) as u8, (col[1]*255.0) as u8, (col[2]*255.0) as u8]));
        } }
    };
    for t in h.indices.chunks(3) {
        let (a,b,c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        tri(pos[a],pos[b],pos[c], nor[a],nor[b],nor[c],
            h.uv[a],h.uv[b],h.uv[c], None, &mut img, &mut zbuf);
    }
    // hair cards from scalp verts (basis y>0.93), hanging ribbons
    let mut cards = 0;
    for (i, p) in h.pos.iter().enumerate() {
        if p[1] > 0.93 && i % 7 == 0 {
            let root = pos[i];
            let side = [0.006, 0.0, 0.0];
            let tip = [root[0]*1.15, root[1]-0.085, root[2]+0.02];
            let n = [0.0, 0.3, 1.0];
            tri([root[0]-side[0],root[1],root[2]], [root[0]+side[0],root[1],root[2]],
                tip, n, n, n, [0.0,0.0],[0.0,0.0],[0.0,0.0],
                Some([0.10,0.07,0.05]), &mut img, &mut zbuf);
            cards += 1;
        }
    }
    let _ = cards;
    // cloth cape
    for r in 0..cloth.rows-1 { for c in 0..cloth.cols-1 {
        let i = r*cloth.cols+c;
        let (a,b,cc,d) = (cloth.p[i], cloth.p[i+1], cloth.p[i+cloth.cols], cloth.p[i+cloth.cols+1]);
        let n = norm3(cross3(sub3(b,a), sub3(cc,a)));
        let tint = Some([0.30,0.34,0.42]);
        tri(a,b,cc, n,n,n, [0.0,0.0],[0.0,0.0],[0.0,0.0], tint, &mut img, &mut zbuf);
        tri(b,d,cc, n,n,n, [0.0,0.0],[0.0,0.0],[0.0,0.0], tint, &mut img, &mut zbuf);
    } }
    img
}
fn sub3(a: V3, b: V3) -> V3 { [a[0]-b[0],a[1]-b[1],a[2]-b[2]] }
fn dot3(a: V3, b: V3) -> f32 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
fn cross3(a: V3, b: V3) -> V3 {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }
fn norm3(a: V3) -> V3 {
    let n = dot3(a,a).sqrt().max(1e-9); [a[0]/n,a[1]/n,a[2]/n] }
fn aces(x: f32) -> f32 { (x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14)).clamp(0.0,1.0) }

// ---- wgpu GPU path: same skinning/morph math in WGSL, offscreen ------------
#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    const WGSL: &str = r#"
struct Uni { mvp: mat4x4<f32>, light: vec4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> uni: Uni;
@group(0) @binding(1) var<storage, read> joints: array<mat4x4<f32>, 65>;
struct VSOut { @builtin(position) clip: vec4<f32>, @location(0) n: vec3<f32>,
               @location(1) uv: vec2<f32>, @location(2) wp: vec3<f32> };
@vertex fn vs(@location(0) pos: vec3<f32>, @location(1) nor: vec3<f32>,
              @location(2) uv: vec2<f32>, @location(3) j: vec4<u32>,
              @location(4) w: vec4<f32>, @location(5) morph: vec3<f32>) -> VSOut {
    let p = pos + morph; // morph deltas pre-weighted on CPU per active set
    var skinned = vec3<f32>(0.0); var sn = vec3<f32>(0.0);
    for (var s = 0u; s < 4u; s++) {
        let m = joints[j[s]];
        skinned += w[s] * (m * vec4<f32>(p, 1.0)).xyz;
        sn += w[s] * (m * vec4<f32>(nor, 0.0)).xyz;
    }
    var out: VSOut;
    out.clip = uni.mvp * vec4<f32>(skinned, 1.0);
    out.n = normalize(sn); out.uv = uv; out.wp = skinned;
    return out;
}
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@fragment fn fs(in: VSOut) -> @location(0) vec4<f32> {
    let base = textureSample(tex, samp, in.uv).rgb;
    let n = normalize(in.n);
    let l = normalize(uni.light.xyz);
    let wrap = pow(clamp((dot(n,l)+0.5)/1.5, 0.0, 1.0), 1.6); // SSS approx
    let v = normalize(uni.eye.xyz - in.wp);
    let hv = normalize(l + v);
    let spec = pow(clamp(dot(n,hv),0.0,1.0), 90.0) * 0.35;
    let sss = clamp(-dot(n,l),0.0,1.0) * vec3<f32>(0.10,0.03,0.02);
    var col = pow(base, vec3<f32>(2.2)) * (0.16 + 1.05*wrap) + sss + spec;
    col = clamp(col*1.15*(2.51*col*1.15+0.03)/(col*1.15*(2.43*col*1.15+0.59)+0.14),
                vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(pow(col, vec3<f32>(1.0/2.2)), 1.0);
}"#;

    pub fn probe_and_bench(h: &Human, t: f32, w: &HashMap<String,f32>) -> serde_json::Value {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(), ..Default::default() });
            let adapter = match instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None, force_fallback_adapter: false }).await {
                Some(a) => a,
                None => return serde_json::json!({"adapter": null,
                    "note": "no GPU adapter in this VM; WGSL compiled path untested here, CPU reference used"}),
            };
            let info = adapter.get_info();
            let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("rust-human"), required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default() }, None).await.unwrap();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("human"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
            // vertex buffer: pos,nor,uv,joints,weights,morph(pre-weighted delta)
            let active: Vec<(f32,&Vec<V3>)> = w.iter().filter_map(|(n,wt)|
                h.morph_names.iter().position(|x| x==n).map(|i| (*wt,&h.morphs[i]))).collect();
            #[repr(C)] #[derive(Clone,Copy,bytemuck::Pod,bytemuck::Zeroable)]
            struct Vert { pos:[f32;3], nor:[f32;3], uv:[f32;2], j:[u32;4], w:[f32;4], morph:[f32;3] }
            let verts: Vec<Vert> = (0..h.pos.len()).map(|i| {
                let mut morph = [0f32;3];
                for (wt,d) in &active { for k in 0..3 { morph[k] += wt*d[i][k]; } }
                Vert { pos:h.pos[i], nor:h.normal[i], uv:h.uv[i],
                       j:h.joints[i].map(|x| x as u32), w:h.weights[i], morph }
            }).collect();
            use wgpu::util::DeviceExt;
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("verts"), contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("idx"), contents: bytemuck::cast_slice(&h.indices),
                usage: wgpu::BufferUsages::INDEX });
            let mats = h.joint_matrices(t);
            let jbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("joints"), contents: bytemuck::cast_slice(&mats),
                usage: wgpu::BufferUsages::STORAGE });
            // identity-ish MVP: scale to clip, camera at +Z
            let mvp: [f32;16] = [1.6,0.0,0.0,0.0, 0.0,1.6,0.0,0.0,
                                 0.0,0.0,0.5,0.0, 0.0,-0.85,0.5,1.0];
            #[repr(C)] #[derive(Clone,Copy,bytemuck::Pod,bytemuck::Zeroable)]
            struct Uni { mvp:[f32;16], light:[f32;4], eye:[f32;4] }
            let uni = Uni { mvp, light:[0.55,0.75,0.65,0.0], eye:[0.0,0.6,2.0,1.0] };
            let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uni"), contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM });
            let (tw, th) = (h.texture.width(), h.texture.height());
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("base"), size: wgpu::Extent3d{width:tw,height:th,depth_or_array_layers:1},
                mip_level_count:1, sample_count:1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[] });
            let rgba: Vec<u8> = h.texture.pixels().flat_map(|p| [p[0],p[1],p[2],255]).collect();
            queue.write_texture(wgpu::ImageCopyTexture{texture:&tex,mip_level:0,
                origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},
                &rgba, wgpu::ImageDataLayout{offset:0,bytes_per_row:Some(tw*4),rows_per_image:Some(th)},
                wgpu::Extent3d{width:tw,height:th,depth_or_array_layers:1});
            let tview = tex.create_view(&Default::default());
            let samp = device.create_sampler(&wgpu::SamplerDescriptor::default());
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None, entries: &[
                    wgpu::BindGroupLayoutEntry{binding:0,visibility:wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset:false,min_binding_size:None},count:None},
                    wgpu::BindGroupLayoutEntry{binding:1,visibility:wgpu::ShaderStages::VERTEX,
                        ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Storage{read_only:true},
                        has_dynamic_offset:false,min_binding_size:None},count:None},
                    wgpu::BindGroupLayoutEntry{binding:2,visibility:wgpu::ShaderStages::FRAGMENT,
                        ty:wgpu::BindingType::Texture{sample_type:wgpu::TextureSampleType::Float{filterable:true},
                        view_dimension:wgpu::TextureViewDimension::D2,multisampled:false},count:None},
                    wgpu::BindGroupLayoutEntry{binding:3,visibility:wgpu::ShaderStages::FRAGMENT,
                        ty:wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),count:None},
                ]});
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &layout, entries: &[
                    wgpu::BindGroupEntry{binding:0,resource:ubuf.as_entire_binding()},
                    wgpu::BindGroupEntry{binding:1,resource:jbuf.as_entire_binding()},
                    wgpu::BindGroupEntry{binding:2,resource:wgpu::BindingResource::TextureView(&tview)},
                    wgpu::BindGroupEntry{binding:3,resource:wgpu::BindingResource::Sampler(&samp)},
                ]});
            let playout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] });
            let vlayout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vert>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,
                                                      3=>Uint32x4,4=>Float32x4,5=>Float32x3] };
            let (rw, rh) = (480u32, 600u32);
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rt"), size: wgpu::Extent3d{width:rw,height:rh,depth_or_array_layers:1},
                mip_level_count:1, sample_count:1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[] });
            let depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("depth"), size: wgpu::Extent3d{width:rw,height:rh,depth_or_array_layers:1},
                mip_level_count:1, sample_count:1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("human"), layout: Some(&playout),
                vertex: wgpu::VertexState{module:&module,entry_point:"vs",
                    buffers:&[vlayout],compilation_options:Default::default()},
                fragment: Some(wgpu::FragmentState{module:&module,entry_point:"fs",
                    targets:&[Some(wgpu::ColorTargetState{format:wgpu::TextureFormat::Rgba8Unorm,
                    blend:None,write_mask:wgpu::ColorWrites::ALL})],
                    compilation_options:Default::default()}),
                primitive: wgpu::PrimitiveState{cull_mode:None,..Default::default()},
                depth_stencil: Some(wgpu::DepthStencilState{format:wgpu::TextureFormat::Depth24Plus,
                    depth_write_enabled:true,depth_compare:wgpu::CompareFunction::Less,
                    stencil:Default::default(),bias:Default::default()}),
                multisample: Default::default(), multiview: None, cache: None });
            let t0 = Instant::now();
            let frames = 60;
            for _ in 0..frames {
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.create_view(&Default::default()),
                            resolve_target: None,
                            ops: wgpu::Operations{load:wgpu::LoadOp::Clear(
                                wgpu::Color{r:0.12,g:0.13,b:0.16,a:1.0}),
                                store:wgpu::StoreOp::Store} })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth.create_view(&Default::default()),
                            depth_ops: Some(wgpu::Operations{load:wgpu::LoadOp::Clear(1.0),
                                store:wgpu::StoreOp::Store}), stencil_ops: None }),
                        timestamp_writes: None, occlusion_query_set: None });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.set_vertex_buffer(0, vbuf.slice(..));
                    pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..h.indices.len() as u32, 0, 0..1);
                }
                queue.submit([enc.finish()]);
            }
            device.poll(wgpu::Maintain::Wait);
            let secs = t0.elapsed().as_secs_f64();
            serde_json::json!({"adapter": info.name, "backend": format!("{:?}", info.backend),
                "frames": frames, "fps_submit": frames as f64/secs,
                "note": "offscreen 480x600 submit+wait; software adapter if lavapipe/swiftshader"})
        })
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: rust-human <human.glb> <lipsync.json> <out_dir> [--frames N]");
        std::process::exit(2);
    }
    let (glb_path, lip_path, out_dir) = (&args[1], &args[2], &args[3]);
    let frames: usize = args.windows(2).find(|w| w[0]=="--frames")
        .map(|w| w[1].parse().unwrap()).unwrap_or(60);
    std::fs::create_dir_all(out_dir).unwrap();
    let t_load = Instant::now();
    let h = Human::load(glb_path);
    let load_s = t_load.elapsed().as_secs_f64();
    let curve: Value = serde_json::from_str(&std::fs::read_to_string(lip_path).unwrap()).unwrap();
    let lip_frames: Vec<HashMap<String,f32>> = curve["frames"].as_array().unwrap().iter()
        .map(|f| f.as_object().unwrap().iter()
            .map(|(k,v)| (k.clone(), v.as_f64().unwrap() as f32)).collect()).collect();

    // equivalence dump at t=1.0, lipsync frame 30 (matches Python oracle)
    let w_eq = procedural_weights(1.0, &lip_frames[30 % lip_frames.len()]);
    let (pos_eq, _) = h.deform(1.0, &w_eq);
    let idx: Vec<usize> = serde_json::from_str::<Value>(
        &std::fs::read_to_string(format!("{out_dir}/equivalence-python.json"))
            .unwrap_or_else(|_| "{\"indices\":[0,100,1000]}".into()))
        .map(|v| v["indices"].as_array().unwrap().iter()
            .map(|i| i.as_u64().unwrap() as usize).collect()).unwrap_or(vec![0,100,1000]);
    let eq: serde_json::Map<String, Value> = idx.iter()
        .map(|&i| (i.to_string(), serde_json::json!(pos_eq[i]))).collect();
    std::fs::write(format!("{out_dir}/equivalence-rust.json"),
        serde_json::to_string_pretty(&serde_json::json!(
            {"t":1.0,"lipsync_frame":30,"positions":eq})).unwrap()).unwrap();

    // animation frames: full body + face closeup stills
    let mut cloth = Cloth::new();
    let t0 = Instant::now();
    let mut deform_ms = 0f64;
    for f in 0..frames {
        let t = f as f32 / 30.0;
        let w = procedural_weights(t, &lip_frames[f % lip_frames.len()]);
        let td = Instant::now();
        let (pos, nor) = h.deform(t, &w);
        deform_ms += td.elapsed().as_secs_f64()*1000.0;
        cloth.step(t); cloth.step(t);
        let yaw = std::f32::consts::PI + 0.35 * (t*0.7).sin(); // face is -Z
        let img = render(&h, &pos, &nor, &cloth,
            &Cam{target:[0.0,0.52,0.0],dist:1.55,yaw,pitch:0.06}, 480, 600);
        img.save(format!("{out_dir}/rust-frame-{f:03}.png")).unwrap();
        if f == frames/2 {
            let face = render(&h, &pos, &nor, &cloth,
                &Cam{target:[0.0,0.895,0.0],dist:0.42,yaw:std::f32::consts::PI+0.12,pitch:0.03}, 480, 600);
            face.save(format!("{out_dir}/rust-face.png")).unwrap();
            img.save(format!("{out_dir}/rust-full.png")).unwrap();
        }
    }
    let render_s = t0.elapsed().as_secs_f64();

    #[cfg(feature = "gpu")]
    let gpu = gpu::probe_and_bench(&h, 1.0, &w_eq);
    #[cfg(not(feature = "gpu"))]
    let gpu = serde_json::json!({"adapter": null, "note": "gpu feature off"});

    let receipt = serde_json::json!({
        "verts": h.pos.len(), "tris": h.indices.len()/3,
        "morphs": h.morph_names.len(), "joints": 65,
        "load_s": load_s, "frames": frames,
        "cpu_deform_ms_per_frame": deform_ms/frames as f64,
        "cpu_render_fps_480x600": frames as f64/render_s,
        "gpu": gpu,
        "hair_cards": "scalp-vert ribbons", "cloth": "verlet cape 13x11",
        "sss": "wrap diffuse + back-scatter tint (approx, not transmission)",
    });
    std::fs::write(format!("{out_dir}/rust-receipt.json"),
        serde_json::to_string_pretty(&receipt).unwrap()).unwrap();
    println!("RUST_HUMAN {}", receipt);
}
