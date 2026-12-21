// Clean-room Rust mirror: collider projection + bounded neural correction.
pub fn project_sphere(p:[f32;3],c:[f32;3],r:f32)->[f32;3]{let d=[p[0]-c[0],p[1]-c[1],p[2]-c[2]];let n=(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt().max(1e-9);if n>=r{p}else{[c[0]+d[0]/n*r,c[1]+d[1]/n*r,c[2]+d[2]/n*r]}}
pub fn clamp_corr(v:f32)->f32{v.clamp(-0.002,0.002)}
#[cfg(test)]mod tests{use super::*;#[test]fn no_pen(){let q=project_sphere([0.0,0.0,0.0],[0.0,0.0,0.0],0.2);assert!((q[0]*q[0]+q[1]*q[1]+q[2]*q[2]).sqrt()>=0.199);}}
