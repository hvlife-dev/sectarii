use bevy::{prelude::*, tasks::ComputeTaskPool};

pub const PHERO_DIM: usize = 256;

#[derive(Resource)]
pub struct PheromoneGrid {
    pub cells: Vec<[f32; 3]>,
    scratch: Vec<[f32; 3]>,
    tick_div: u8,
}

impl Default for PheromoneGrid {
    fn default() -> Self {
        let len = PHERO_DIM * PHERO_DIM;
        Self {
            cells: vec![[0.0; 3]; len],
            scratch: vec![[0.0; 3]; len],
            tick_div: 0,
        }
    }
}

impl PheromoneGrid {
    pub fn clear(&mut self) {
        self.cells.fill([0.0; 3]);
        self.scratch.fill([0.0; 3]);
        self.tick_div = 0;
    }

    #[inline]
    pub fn species_default_hue(species: usize) -> f32 {
        ((species as f32) * 0.381_966).rem_euclid(1.0)
    }

    #[inline]
    pub fn channel_rgb(hue: f32) -> [f32; 3] {
        let h = hue.rem_euclid(1.0) * 3.0;
        let (r, g, b) = if h < 1.0 {
            (1.0 - h, h, 0.0)
        } else if h < 2.0 {
            let t = h - 1.0;
            (0.0, 1.0 - t, t)
        } else {
            let t = h - 2.0;
            (t, 0.0, 1.0 - t)
        };
        [r, g, b]
    }

    #[inline]
    pub fn deposit(&mut self, pos: Vec2, half: f32, rgb: [f32; 3], amount: f32) {
        let span = (half * 2.0).max(1.0);
        let u = ((pos.x + half) / span).rem_euclid(1.0) * (PHERO_DIM as f32);
        let v = ((pos.y + half) / span).rem_euclid(1.0) * (PHERO_DIM as f32);
        let x = (u as usize) & (PHERO_DIM - 1);
        let y = (v as usize) & (PHERO_DIM - 1);
        let c = &mut self.cells[y * PHERO_DIM + x];
        c[0] = (c[0] + rgb[0] * amount).min(4.0);
        c[1] = (c[1] + rgb[1] * amount).min(4.0);
        c[2] = (c[2] + rgb[2] * amount).min(4.0);
    }

    #[inline]
    pub fn sample_bilinear(&self, pos: Vec2, half: f32) -> [f32; 3] {
        let span = (half * 2.0).max(1.0);
        let u = ((pos.x + half) / span).rem_euclid(1.0) * (PHERO_DIM as f32);
        let v = ((pos.y + half) / span).rem_euclid(1.0) * (PHERO_DIM as f32);
        let x0 = (u as usize) & (PHERO_DIM - 1);
        let y0 = (v as usize) & (PHERO_DIM - 1);
        let x1 = (x0 + 1) & (PHERO_DIM - 1);
        let y1 = (y0 + 1) & (PHERO_DIM - 1);
        let fx = u.fract();
        let fy = v.fract();
        let row0 = y0 * PHERO_DIM;
        let row1 = y1 * PHERO_DIM;
        let a = self.cells[row0 + x0];
        let b = self.cells[row0 + x1];
        let c = self.cells[row1 + x0];
        let d = self.cells[row1 + x1];
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let t0 = a[i] + (b[i] - a[i]) * fx;
            let t1 = c[i] + (d[i] - c[i]) * fx;
            out[i] = t0 + (t1 - t0) * fy;
        }
        out
    }

    /// Returns `(own_gradient, foreign_gradient)` in `[-1.0, 1.0]`, positive when stronger on LEFT
    /// (matching CCW `+angle -> +steer` convention).
    #[inline]
    pub fn sense_antennas(
        &self,
        pos: Vec2,
        fwd: Vec2,
        half: f32,
        own_rgb: [f32; 3],
    ) -> (f32, f32) {
        let left_dir = Vec2::new(-fwd.y, fwd.x);
        let l_pos = pos + fwd * 38.0 + left_dir * 24.0;
        let r_pos = pos + fwd * 38.0 - left_dir * 24.0;
        let l = self.sample_bilinear(l_pos, half);
        let r = self.sample_bilinear(r_pos, half);
        let own_l = l[0] * own_rgb[0] + l[1] * own_rgb[1] + l[2] * own_rgb[2];
        let own_r = r[0] * own_rgb[0] + r[1] * own_rgb[1] + r[2] * own_rgb[2];
        let for_l = ((l[0] + l[1] + l[2]) - own_l).max(0.0);
        let for_r = ((r[0] + r[1] + r[2]) - own_r).max(0.0);
        (
            ((own_l - own_r) * 2.8).clamp(-1.0, 1.0),
            ((for_l - for_r) * 2.8).clamp(-1.0, 1.0),
        )
    }
}

pub fn diffuse_pheromones_system(mut grid: ResMut<PheromoneGrid>) {
    grid.tick_div += 1;
    if grid.tick_div < 3 {
        return;
    }
    grid.tick_div = 0;

    let PheromoneGrid {
        cells, scratch, ..
    } = &mut *grid;
    let mask = PHERO_DIM - 1;
    let src: &[[f32; 3]] = cells.as_slice();
    let band_rows = 32usize;
    ComputeTaskPool::get().scope(|s| {
        for (band_idx, dst_band) in scratch.chunks_mut(band_rows * PHERO_DIM).enumerate() {
            let y0 = band_idx * band_rows;
            s.spawn(async move {
                let rows = dst_band.len() / PHERO_DIM;
                for dy in 0..rows {
                    let y = y0 + dy;
                    let ym = (y.wrapping_sub(1)) & mask;
                    let yp = (y + 1) & mask;
                    let row = y * PHERO_DIM;
                    let row_m = ym * PHERO_DIM;
                    let row_p = yp * PHERO_DIM;
                    let dst_row = &mut dst_band[dy * PHERO_DIM..(dy + 1) * PHERO_DIM];
                    for x in 0..PHERO_DIM {
                        let xm = (x.wrapping_sub(1)) & mask;
                        let xp = (x + 1) & mask;
                        let ctr = src[row + x];
                        let n = src[row_p + x];
                        let sv = src[row_m + x];
                        let e = src[row + xp];
                        let w = src[row + xm];
                        let mut out = [0.0f32; 3];
                        for ch in 0..3 {
                            let v = (ctr[ch] * 0.68 + (n[ch] + sv[ch] + e[ch] + w[ch]) * 0.08)
                                * 0.965;
                            out[ch] = if v < 1e-4 { 0.0 } else { v.min(4.0) };
                        }
                        dst_row[x] = out;
                    }
                }
            });
        }
    });
    std::mem::swap(cells, scratch);
}

pub fn draw_pheromone_plumes(
    gizmos: &mut Gizmos,
    grid: &PheromoneGrid,
    half: f32,
    cam_pos: Vec2,
    cam_scale: f32,
) {
    let span = half * 2.0;
    let cell_w = span / (PHERO_DIM as f32);
    let view_ext = Vec2::new(1050.0, 620.0) * cam_scale.max(0.25);
    let stride = (cam_scale as usize).clamp(1, 4);
    let base_r = cell_w * 0.56 * (stride as f32).sqrt();
    let mut drawn = 0usize;

    let mut y = 0usize;
    while y < PHERO_DIM {
        let wy = -half + (y as f32 + 0.5) * cell_w;
        let dy = crate::world::torus_delta(cam_pos, Vec2::new(cam_pos.x, wy), half).y;
        if dy.abs() <= view_ext.y + cell_w * 2.0 {
            let row = y * PHERO_DIM;
            let mut x = 0usize;
            while x < PHERO_DIM {
                let c = grid.cells[row + x];
                let tot = c[0] + c[1] + c[2];
                if tot > 0.22 {
                    let wx = -half + (x as f32 + 0.5) * cell_w;
                    let delta = crate::world::torus_delta(cam_pos, Vec2::new(wx, wy), half);
                    if delta.x.abs() <= view_ext.x + cell_w * 2.0 {
                        let inv = 1.0 / tot;
                        let alpha = (tot * 0.20).clamp(0.05, 0.36);
                        gizmos.circle_2d(
                            cam_pos + delta,
                            base_r,
                            Color::srgba(
                                (c[0] * inv).clamp(0.0, 1.0),
                                (c[1] * inv).clamp(0.0, 1.0),
                                (c[2] * inv).clamp(0.0, 1.0),
                                alpha,
                            ),
                        );
                        drawn += 1;
                        if drawn >= 260 {
                            return;
                        }
                    }
                }
                x += stride;
            }
        }
        y += stride;
    }
}
