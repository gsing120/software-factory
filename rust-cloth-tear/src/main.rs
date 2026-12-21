use rust_cloth_tear::{Material, TearCloth, Vec3};
use std::time::Instant;

fn main() {
    for (nx, ny) in [(16, 18), (24, 28), (36, 40), (48, 54)] {
        let mut c = TearCloth::hoodie_panel(nx, ny, Material::default());
        c.seed_knit_run((nx / 2) as i32, 4);
        let p = c.nearest(Vec3(0.2, 0.8, 0.16));
        let t0 = Instant::now();
        c.pull(p, Vec3(0.45, 0.55, 0.35), 60, 0);
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / 60.0;
        println!(
            "{{\"grid\":\"{}x{}\",\"points\":{},\"sticks\":{},\"ms_per_step\":{:.3},\"torn\":{},\"freed_loops\":{},\"unravelled_yarn_m\":{:.4}}}",
            nx, ny, c.points.len(), c.sticks.len(), ms, c.torn,
            c.freed_loops.len(), c.unravelled_yarn_m
        );
    }
}
