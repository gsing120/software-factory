# rust-human — Blender authoring, Rust runtime

Blender (GPL, external tool only) authors/teaches: sculpt, hair, cloth,
rig, 52 ARKit + 15 viseme shape keys, Cycles teacher renders. It exports
one GLB under the contract in `software_factory/blender_rust.py`
(Y-up, +Z front, named morphs, 65 mixamorig joints, idle animation,
embedded PBR textures). This crate is the shipped runtime: no Blender,
no Python.

Runtime: GLB loader (incl. sparse morph accessors), idle sampling,
skinning + morph deformation, lipsync weights + procedural blink / gaze
saccades / breathing, scalp hair cards, verlet cloth cape, wrap-diffuse
SSS approximation + specular + ACES. CPU reference renderer always;
wgpu offscreen GPU path (same math in WGSL) behind default `gpu` feature.

```sh
cargo build --release
./target/release/rust-human <human-blender-rust.glb> <lipsync-curve.json> <out_dir> --frames 60
```

Equivalence: Python oracle (`blender_rust.deform_vertices`) and Rust dump
identical sample vertices at t=1.0; test asserts max deviation < 2e-4.

Licences: wgpu/serde/image/pollster/bytemuck MIT/Apache-2.0. Character:
paid-plan Tripo output + CC0 MakeHuman helper data; SMPL/FLAME/MetaHuman/
Reallusion rejected. Quality gate: Gurvir's eyes; Tripo face is painted,
no oral cavity in source — architecture proof, not photoreal claim.
