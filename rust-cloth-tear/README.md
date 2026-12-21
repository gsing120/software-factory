# rust-cloth-tear

Clean-room Verlet/XPBD cloth tearing + knit-run unravelling core for the
Rattle factory/human garments. Mirror of
`software_factory/cloth_tear.py` (same equations and thresholds).

- Grid points + structural/yarn/shear/bend sticks, gravity, pins,
  sticky-finger grab/pull with smooth ramp.
- XPBD compliance + Lagrange multiplier force estimates
  (Macklin, Mueller, Chentanez 2016, doi:10.1145/2994258.2994272).
- Tearing: yield damage accumulation, overstrain break, stress
  concentration lowering thresholds near tear tips (propagation).
- Knit laddering: dropped stitch frees loops down the wale, gated by a
  tension threshold, arresting as freed yarn relaxes tension
  (Faulconnier et al., arXiv:2604.20580).
- Strain transparency: per-vertex alpha from area strain, skin/underlayer
  blend factor for shaders.
- Zero dependencies, MIT. No third-party code or assets; the social-media
  reel that inspired the feature set contributed no code, models, or
  textures. Demo garments are a hoodie panel and sleeve tube.

Run: `cargo test --release && cargo run --release` (bench).
Interactive WebGL demo + animation receipts live in the photoreal-human
goal hidden files under `cloth-tear/`.
