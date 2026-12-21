//! Clean-room Verlet/XPBD cloth tearing + knit-run unravelling.
//! Mirror of `software_factory/cloth_tear.py` (same equations, same
//! thresholds): Jakobsen Verlet constraints, XPBD compliance/lambda
//! (Macklin et al. 2016), strain/damage tearing, laddering gated by a
//! tension threshold with arrest on relaxation (Faulconnier et al.).
//! No third-party code or assets.

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3(pub f64, pub f64, pub f64);
impl Vec3 {
    fn add(self, o: Vec3) -> Vec3 { Vec3(self.0 + o.0, self.1 + o.1, self.2 + o.2) }
    fn sub(self, o: Vec3) -> Vec3 { Vec3(self.0 - o.0, self.1 - o.1, self.2 - o.2) }
    fn scale(self, s: f64) -> Vec3 { Vec3(self.0 * s, self.1 * s, self.2 * s) }
    fn norm(self) -> f64 { (self.0 * self.0 + self.1 * self.1 + self.2 * self.2).sqrt() }
}

#[derive(Clone, Debug)]
pub struct Material {
    pub tear_strain: f64,
    pub yield_strain: f64,
    pub damage_rate: f64,
    pub compliance: f64,
    pub shear_compliance: f64,
    pub bend_compliance: f64,
    pub stress_concentration: f64,
    pub base_alpha: f64,
    pub min_alpha: f64,
    pub knit_threshold: f64,
    pub knit_friction: f64,
}
impl Default for Material {
    fn default() -> Self {
        Self { tear_strain: 0.85, yield_strain: 0.35, damage_rate: 2.5,
               compliance: 2e-6, shear_compliance: 8e-6, bend_compliance: 6e-5,
               stress_concentration: 0.55, base_alpha: 0.96, min_alpha: 0.35,
               knit_threshold: 0.30, knit_friction: 0.45 }
    }
}

#[derive(Clone, Debug)]
pub struct Point {
    pub pos: Vec3, pub prev: Vec3, pub inv_mass: f64,
    pub pinned: bool, pub pin: Vec3, pub grab: Option<Vec3>,
    pub col: i32, pub row: i32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Structural, Yarn, Shear, Bend }

#[derive(Clone, Debug)]
pub struct Stick {
    pub a: usize, pub b: usize, pub rest: f64, pub compliance: f64,
    pub kind: Kind, pub alive: bool, pub damage: f64, pub strain: f64,
    pub force: f64,
}

pub struct TearCloth {
    pub points: Vec<Point>,
    pub sticks: Vec<Stick>,
    pub material: Material,
    pub gravity: Vec3,
    pub damping: f64,
    pub substeps: usize,
    pub time: f64,
    pub torn: usize,
    pub freed_loops: Vec<(i32, i32)>,
    pub unravelled_yarn_m: f64,
    run_heads: Vec<(i32, i32)>,
    dead_neighbours: Vec<usize>,
    neighbours: Vec<Vec<usize>>,
}

impl TearCloth {
    pub fn hoodie_panel(nx: usize, ny: usize, material: Material) -> Self {
        let (width, height) = (0.62f64, 0.78f64);
        let mut points = Vec::with_capacity(nx * ny);
        for r in 0..ny {
            for c in 0..nx {
                let x = -width / 2.0 + width * c as f64 / (nx - 1) as f64;
                let y = 1.45 - height * r as f64 / (ny - 1) as f64;
                let z = 0.16 + 0.02 * (std::f64::consts::PI * c as f64 / (nx - 1) as f64).sin();
                let pos = Vec3(x, y, z);
                points.push(Point { pos, prev: pos, inv_mass: 6.0, pinned: r == 0,
                                    pin: pos, grab: None, col: c as i32, row: r as i32 });
            }
        }
        let idx = |c: usize, r: usize| r * nx + c;
        let mut sticks = Vec::new();
        let add = |sticks: &mut Vec<Stick>, a: usize, b: usize, kind: Kind, comp: f64| {
            let rest = points[a].pos.sub(points[b].pos).norm();
            if rest > 0.0 {
                sticks.push(Stick { a, b, rest, compliance: comp, kind,
                                    alive: true, damage: 0.0, strain: 0.0, force: 0.0 });
            }
        };
        for r in 0..ny { for c in 0..nx - 1 {
            add(&mut sticks, idx(c, r), idx(c + 1, r), Kind::Structural, material.compliance);
        } }
        for r in 0..ny - 1 { for c in 0..nx {
            add(&mut sticks, idx(c, r), idx(c, r + 1), Kind::Yarn, material.compliance);
        } }
        for r in 0..ny - 1 { for c in 0..nx - 1 {
            add(&mut sticks, idx(c, r), idx(c + 1, r + 1), Kind::Shear, material.shear_compliance);
            add(&mut sticks, idx(c + 1, r), idx(c, r + 1), Kind::Shear, material.shear_compliance);
        } }
        for r in 0..ny { for c in 0..nx.saturating_sub(2) {
            add(&mut sticks, idx(c, r), idx(c + 2, r), Kind::Bend, material.bend_compliance);
        } }
        for r in 0..ny.saturating_sub(2) { for c in 0..nx {
            add(&mut sticks, idx(c, r), idx(c, r + 2), Kind::Bend, material.bend_compliance);
        } }
        let mut by_point: Vec<Vec<usize>> = vec![Vec::new(); points.len()];
        for (i, s) in sticks.iter().enumerate() {
            by_point[s.a].push(i); by_point[s.b].push(i);
        }
        let neighbours: Vec<Vec<usize>> = sticks.iter().enumerate().map(|(i, s)| {
            let mut v: Vec<usize> = by_point[s.a].iter().chain(&by_point[s.b])
                .copied().filter(|&j| j != i).collect();
            v.sort_unstable(); v.dedup(); v
        }).collect();
        let n = sticks.len();
        Self { points, sticks, material, gravity: Vec3(0.0, -9.81, 0.0),
               damping: 0.985, substeps: 4, time: 0.0, torn: 0,
               freed_loops: Vec::new(), unravelled_yarn_m: 0.0,
               run_heads: Vec::new(), dead_neighbours: vec![0; n], neighbours }
    }

    fn kill(&mut self, i: usize) {
        if !self.sticks[i].alive { return; }
        self.sticks[i].alive = false;
        self.torn += 1;
        for j in self.neighbours[i].clone() { self.dead_neighbours[j] += 1; }
    }

    pub fn seed_knit_run(&mut self, col: i32, row: i32) -> bool {
        if !self.points.iter().any(|p| p.col == col && p.row == row) { return false; }
        self.free_loop(col, row);
        self.run_heads.push((col, row + 1));
        true
    }

    fn free_loop(&mut self, col: i32, row: i32) {
        if self.freed_loops.contains(&(col, row)) { return; }
        self.freed_loops.push((col, row));
        let idx = self.points.iter().position(|p| p.col == col && p.row == row);
        if let Some(idx) = idx {
            let doomed: Vec<usize> = self.sticks.iter().enumerate()
                .filter(|(_, s)| s.alive && matches!(s.kind, Kind::Structural | Kind::Yarn)
                    && (s.a == idx || s.b == idx)
                    && { let o = &self.points[if s.a == idx { s.b } else { s.a }];
                         o.col == col && o.row == row + 1 })
                .map(|(i, _)| i).collect();
            for i in doomed {
                self.unravelled_yarn_m += self.sticks[i].rest;
                self.kill(i);
            }
        }
    }

    fn column_tension(&self, col: i32) -> f64 {
        let (mut sum, mut n) = (0.0, 0usize);
        for s in &self.sticks {
            if s.alive && self.points[s.a].col == col && self.points[s.b].col == col
                && self.points[s.a].row != self.points[s.b].row {
                sum += s.strain.max(0.0); n += 1;
            }
        }
        if n == 0 { 0.0 } else { sum / n as f64 }
    }

    fn propagate_runs(&mut self) {
        let heads = std::mem::take(&mut self.run_heads);
        for (col, row) in heads {
            if !self.points.iter().any(|p| p.col == col && p.row == row) { continue; }
            let relax = self.material.knit_friction * 0.02 * self.freed_loops.len() as f64;
            let tension = self.column_tension(col) + 0.45 - relax;
            if tension > self.material.knit_threshold {
                self.free_loop(col, row);
                self.run_heads.push((col, row + 1));
            } else {
                self.run_heads.push((col, row)); // arrested, stays armed
            }
        }
    }

    pub fn nearest(&self, t: Vec3) -> usize {
        self.points.iter().enumerate()
            .min_by(|a, b| a.1.pos.sub(t).norm().partial_cmp(&b.1.pos.sub(t).norm()).unwrap())
            .map(|(i, _)| i).unwrap_or(0)
    }

    pub fn pull(&mut self, point: usize, target: Vec3, steps: usize, hold: usize) {
        let start = self.points[point].pos;
        for i in 0..steps {
            let t = (i + 1) as f64 / steps as f64;
            let e = t * t * (3.0 - 2.0 * t);
            self.points[point].grab = Some(Vec3(
                start.0 + (target.0 - start.0) * e,
                start.1 + (target.1 - start.1) * e,
                start.2 + (target.2 - start.2) * e));
            self.step(1.0 / 60.0);
        }
        for _ in 0..hold { self.step(1.0 / 60.0); }
    }

    pub fn step(&mut self, dt: f64) {
        let h = dt / self.substeps as f64;
        let hh = h * h;
        for _ in 0..self.substeps {
            self.time += h;
            for p in &mut self.points {
                if p.pinned { p.pos = p.pin; p.prev = p.pin; continue; }
                if let Some(g) = p.grab { p.prev = p.pos; p.pos = g; continue; }
                let vel = p.pos.sub(p.prev).scale(self.damping);
                p.prev = p.pos;
                p.pos = p.pos.add(vel).add(self.gravity.scale(hh));
            }
            let mut lambdas = vec![0.0f64; self.sticks.len()];
            for i in 0..self.sticks.len() {
                if !self.sticks[i].alive { continue; }
                let (a, b) = (self.sticks[i].a, self.sticks[i].b);
                let wa = if self.points[a].pinned || self.points[a].grab.is_some() {
                    0.0 } else { self.points[a].inv_mass };
                let wb = if self.points[b].pinned || self.points[b].grab.is_some() {
                    0.0 } else { self.points[b].inv_mass };
                if wa + wb == 0.0 { continue; }
                let delta = self.points[a].pos.sub(self.points[b].pos);
                let dist = delta.norm();
                if dist == 0.0 { continue; }
                let rest = self.sticks[i].rest;
                self.sticks[i].strain = dist / rest - 1.0;
                let alpha_tilde = self.sticks[i].compliance / hh;
                let d_lambda = (-(dist - rest) - alpha_tilde * lambdas[i])
                    / (wa + wb + alpha_tilde);
                lambdas[i] += d_lambda;
                self.sticks[i].force = lambdas[i].abs() / hh;
                let k = d_lambda / dist;
                self.points[a].pos = self.points[a].pos.add(delta.scale(k * wa));
                self.points[b].pos = self.points[b].pos.sub(delta.scale(k * wb));
            }
            let m = self.material.clone();
            for i in 0..self.sticks.len() {
                let s = &self.sticks[i];
                if !s.alive || s.kind == Kind::Bend || s.strain <= m.yield_strain { continue; }
                let strain = s.strain;
                self.sticks[i].damage = (self.sticks[i].damage
                    + m.damage_rate * h * (strain - m.yield_strain) / m.yield_strain).min(1.0);
                let cut = m.stress_concentration
                    * (self.dead_neighbours[i] as f64 / 4.0).min(1.0);
                let threshold = m.tear_strain * (1.0 - 0.6 * cut)
                    * (1.0 - 0.5 * self.sticks[i].damage);
                if strain > threshold || self.sticks[i].damage >= 1.0 { self.kill(i); }
            }
        }
        self.propagate_runs();
    }

    /// Per-vertex opacity: stretch thins fabric (area-strain model).
    pub fn vertex_alpha(&self) -> Vec<f64> {
        let mut acc = vec![0.0; self.points.len()];
        let mut cnt = vec![0usize; self.points.len()];
        for s in &self.sticks {
            if s.alive && s.kind == Kind::Structural {
                for p in [s.a, s.b] { acc[p] += s.strain.max(0.0); cnt[p] += 1; }
            }
        }
        (0..self.points.len()).map(|i| {
            let strain = if cnt[i] > 0 { acc[i] / cnt[i] as f64 } else { 0.0 };
            let area = (1.0 + strain) * (1.0 + strain);
            (self.material.base_alpha / area)
                .clamp(self.material.min_alpha, self.material.base_alpha)
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gravity_does_not_tear() {
        let mut c = TearCloth::hoodie_panel(14, 16, Material::default());
        for _ in 0..90 { c.step(1.0 / 60.0); }
        assert_eq!(c.torn, 0);
    }
    #[test]
    fn pull_tears_and_run_unravels() {
        let mut c = TearCloth::hoodie_panel(18, 20, Material::default());
        assert!(c.seed_knit_run(9, 3));
        let p = c.nearest(Vec3(0.2, 0.85, 0.16));
        c.pull(p, Vec3(0.55, 0.5, 0.42), 70, 20);
        assert!(c.torn > 0, "expected tearing");
        assert!(c.freed_loops.len() > 5, "run should propagate: {}", c.freed_loops.len());
        assert!(c.unravelled_yarn_m > 0.0);
        assert!(c.vertex_alpha().iter().cloned().fold(1.0, f64::min) < 0.96);
    }
    #[test]
    fn run_arrests_at_high_threshold() {
        let mut m = Material::default();
        m.knit_threshold = 5.0;
        let mut c = TearCloth::hoodie_panel(12, 16, m);
        c.seed_knit_run(6, 3);
        for _ in 0..40 { c.step(1.0 / 60.0); }
        assert_eq!(c.freed_loops.len(), 1);
    }
}
