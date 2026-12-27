use avian2d::prelude::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use noise::{Fbm, MultiFractal, NoiseFn, Perlin};
use rand::prelude::*;

use crate::{AppState, GameLayer, Handlers, SimParams, WorldEntity};

pub struct WorldPlugin;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorldEnvReady;

#[inline]
pub fn wrap_coord(v: f32, half: f32) -> f32 {
    let span = half * 2.0;
    if !v.is_finite() || span <= 0.0 {
        return 0.0;
    }
    (v + half).rem_euclid(span) - half
}

#[inline]
pub fn wrap_pos(p: Vec2, half: f32) -> Vec2 {
    Vec2::new(wrap_coord(p.x, half), wrap_coord(p.y, half))
}

#[inline]
pub fn torus_delta(from: Vec2, to: Vec2, half: f32) -> Vec2 {
    let mut d = to - from;
    let span = half * 2.0;
    if d.x > half {
        d.x -= span;
    } else if d.x < -half {
        d.x += span;
    }
    if d.y > half {
        d.y -= span;
    } else if d.y < -half {
        d.y += span;
    }
    d
}

#[inline]
pub fn torus_dist_sq(a: Vec2, b: Vec2, half: f32) -> f32 {
    torus_delta(a, b, half).length_squared()
}

impl Plugin for WorldPlugin {
    fn build(&self, app: &mut App) {
        let params = app
            .world()
            .get_resource::<SimParams>()
            .cloned()
            .unwrap_or_default();
        app.insert_resource(WorldMap::new(
            params.world_seed,
            params.world_half_size,
            params.island_separation,
        ))
        .add_systems(Startup, init_shared_meshes)
        .add_systems(
            OnEnter(AppState::Running),
            (setup_world_environment, ApplyDeferred)
                .chain()
                .in_set(WorldEnvReady),
        )
        .add_systems(
            Update,
            refresh_backdrop_system.run_if(in_state(AppState::Running)),
        );
    }
}

#[derive(Component)]
pub struct Obstacle {
    pub radius: f32,
}

#[derive(Component)]
pub struct BackdropTile {
    pub ix: i32,
    pub iy: i32,
}

const LUT_DIM: usize = 256;

#[derive(Resource)]
pub struct WorldMap {
    pub seed: u32,
    pub half_size: f32,
    pub island_separation: f32,
    pub backdrop_dirty: bool,
    last_patchiness: f32,
    fertility_fbm: Fbm<Perlin>,
    mineral_fbm: Fbm<Perlin>,
    fertility_lut: Vec<f32>,
    mineral_lut: Vec<f32>,
}

impl WorldMap {
    pub fn new(seed: u32, half_size: f32, island_separation: f32) -> Self {
        let mut map = Self {
            seed,
            half_size: half_size.max(500.0),
            island_separation: island_separation.clamp(0.0, 0.85),
            backdrop_dirty: false,
            last_patchiness: 1.2,
            fertility_fbm: Fbm::<Perlin>::new(seed).set_octaves(3),
            mineral_fbm: Fbm::<Perlin>::new(seed.wrapping_add(1337)).set_octaves(2),
            fertility_lut: vec![0.5; LUT_DIM * LUT_DIM],
            mineral_lut: vec![0.0; LUT_DIM * LUT_DIM],
        };
        for y in 0..LUT_DIM {
            map.rebuild_row(y);
        }
        map
    }

    pub fn set_island_separation(&mut self, sep: f32) {
        let clamped = sep.clamp(0.0, 0.85);
        if (clamped - self.island_separation).abs() > 1e-3 {
            self.island_separation = clamped;
            for y in 0..LUT_DIM {
                self.rebuild_row(y);
            }
            self.backdrop_dirty = true;
        }
    }

    #[inline]
    fn torus_point_4d(&self, pos: Vec2, scale: f64) -> [f64; 4] {
        let span = (self.half_size.max(500.0) as f64) * 2.0;
        let tau = std::f64::consts::TAU;
        let r = scale * span / tau;
        let tx = (pos.x as f64 / span) * tau;
        let ty = (pos.y as f64 / span) * tau;
        [r * tx.cos(), r * tx.sin(), r * ty.cos(), r * ty.sin()]
    }

    #[inline]
    fn compute_raw_fertility(&self, pos: Vec2) -> f32 {
        let macro_raw = self
            .fertility_fbm
            .get(self.torus_point_4d(pos, 0.00028)) as f32;
        let detail_raw = self
            .fertility_fbm
            .get(self.torus_point_4d(pos, 0.00062)) as f32;
        let macro_v = (macro_raw * 0.78 + 0.5).clamp(0.0, 1.0);
        let detail_v = (detail_raw * 0.72 + 0.5).clamp(0.0, 1.0);
        let land = 0.62 * macro_v + 0.38 * detail_v;
        if self.island_separation <= 0.01 {
            return land;
        }
        let sea_level = 0.16 + 0.54 * self.island_separation;
        if land <= sea_level {
            0.0
        } else {
            ((land - sea_level) / (1.0 - sea_level).max(0.05))
                .clamp(0.0, 1.0)
                .powf(0.82)
        }
    }

    #[inline]
    fn compute_raw_mineral(&self, pos: Vec2) -> f32 {
        let raw = self.mineral_fbm.get(self.torus_point_4d(pos, 0.00072)) as f32;
        let ridge = (1.0 - raw.abs() * 1.60).clamp(0.0, 1.0);
        if self.island_separation <= 0.01 {
            return ridge;
        }
        let floor = 0.34 * self.island_separation;
        if ridge <= floor {
            0.0
        } else {
            ((ridge - floor) / (1.0 - floor).max(0.05)).clamp(0.0, 1.0)
        }
    }

    fn rebuild_row(&mut self, y: usize) {
        let span = self.half_size * 2.0;
        let step = span / (LUT_DIM as f32);
        let wy = -self.half_size + (y as f32) * step;
        let row_off = y * LUT_DIM;
        for x in 0..LUT_DIM {
            let wx = -self.half_size + (x as f32) * step;
            let p = Vec2::new(wx, wy);
            self.fertility_lut[row_off + x] = self.compute_raw_fertility(p);
            self.mineral_lut[row_off + x] = self.compute_raw_mineral(p);
        }
    }

    #[inline]
    fn sample_lut(&self, lut: &[f32], pos: Vec2) -> f32 {
        let span = self.half_size * 2.0;
        let u = ((pos.x + self.half_size) / span).rem_euclid(1.0) * (LUT_DIM as f32);
        let v = ((pos.y + self.half_size) / span).rem_euclid(1.0) * (LUT_DIM as f32);
        let x0 = (u as usize) & (LUT_DIM - 1);
        let y0 = (v as usize) & (LUT_DIM - 1);
        let x1 = (x0 + 1) & (LUT_DIM - 1);
        let y1 = (y0 + 1) & (LUT_DIM - 1);
        let fx = u.fract();
        let fy = v.fract();
        let row0 = y0 * LUT_DIM;
        let row1 = y1 * LUT_DIM;
        let c0 = lut[row0 + x0] + (lut[row0 + x1] - lut[row0 + x0]) * fx;
        let c1 = lut[row1 + x0] + (lut[row1 + x1] - lut[row1 + x0]) * fx;
        c0 + (c1 - c0) * fy
    }

    /// Returns fertility in `[0.0, 1.0]` at world position `pos` (periodic on the torus).
    #[inline]
    pub fn fertility_at(&self, pos: Vec2, patchiness: f32) -> f32 {
        let norm = self.sample_lut(&self.fertility_lut, pos);
        // Apply patchiness contrast curve around 0.5
        ((norm - 0.5) * patchiness + 0.5).clamp(0.0, 1.0)
    }

    /// Returns mineral ridge density in `[0.0, 1.0]` at world position `pos` (periodic on the torus).
    #[inline]
    pub fn mineral_at(&self, pos: Vec2) -> f32 {
        self.sample_lut(&self.mineral_lut, pos)
    }

    pub fn biome_label(&self, pos: Vec2, patchiness: f32) -> &'static str {
        let f = self.fertility_at(pos, patchiness);
        let m = self.mineral_at(pos);
        if f < 0.05 && m < 0.12 {
            "Abyssal Void"
        } else if m > 0.62 {
            "Mineral Atoll"
        } else if f > 0.62 {
            "Lush Island"
        } else if f > 0.22 {
            "Island Coast"
        } else {
            "Shallow Shelf"
        }
    }
}

/// Shared builder for flat 2D vertex-colored meshes.
pub fn build_colored_2d_mesh(
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
) -> Mesh {
    let n = positions.len();
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.5, 0.5]; n]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; n]);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Shared builder for concentric two-ring radial 2D meshes (food halos, walls, eggs).
pub fn build_dual_ring_mesh(
    segments: usize,
    phase: f32,
    center: ([f32; 2], [f32; 4]),
    inner: (f32, f32, [f32; 4]),
    outer: (f32, f32, [f32; 4]),
    taper_y: Option<(f32, f32, f32, f32)>,
) -> Mesh {
    let mut positions = Vec::with_capacity(1 + segments * 2);
    let mut colors = Vec::with_capacity(1 + segments * 2);
    let mut indices = Vec::with_capacity(segments * 9);

    positions.push([center.0[0], center.0[1], 0.0]);
    colors.push(center.1);

    let push_ring = |positions: &mut Vec<[f32; 3]>,
                     colors: &mut Vec<[f32; 4]>,
                     rx: f32,
                     ry: f32,
                     col: [f32; 4],
                     taper: Option<(f32, f32)>| {
        for i in 0..segments {
            let a = (i as f32 / segments as f32) * std::f32::consts::TAU + phase;
            let (s, c) = a.sin_cos();
            let tf = match taper {
                Some((pos_t, neg_t)) => {
                    if s > 0.0 {
                        1.0 - pos_t * s
                    } else {
                        1.0 + neg_t * (-s)
                    }
                }
                None => 1.0,
            };
            positions.push([c * rx * tf, s * ry, 0.0]);
            colors.push(col);
        }
    };

    push_ring(
        &mut positions,
        &mut colors,
        inner.0,
        inner.1,
        inner.2,
        taper_y.map(|(ip, ineg, _, _)| (ip, ineg)),
    );
    push_ring(
        &mut positions,
        &mut colors,
        outer.0,
        outer.1,
        outer.2,
        taper_y.map(|(_, _, op, oneg)| (op, oneg)),
    );

    for i in 0..segments {
        let next = (i + 1) % segments;
        let i0 = 1 + i as u32;
        let i1 = 1 + next as u32;
        let o0 = 1 + segments as u32 + i as u32;
        let o1 = 1 + segments as u32 + next as u32;
        indices.extend_from_slice(&[0, i0, i1, i0, o0, o1, i0, o1, i1]);
    }
    build_colored_2d_mesh(positions, colors, indices)
}

/// Builds an organic 9-vertex chevron/manta organism mesh pointing along `+Y`
/// with vertex color shading (bright head, shaded wingtips & tail).
pub fn build_sectarian_mesh() -> Mesh {
    let positions = vec![
        [0.0, 0.5, 0.0],    // 0: spine center
        [0.0, 8.2, 0.0],    // 1: nose
        [4.2, 1.8, 0.0],    // 2: right shoulder
        [6.2, -5.2, 0.0],   // 3: right fin tip
        [2.0, -3.2, 0.0],   // 4: right inner notch
        [0.0, -8.5, 0.0],   // 5: tail tip
        [-2.0, -3.2, 0.0],  // 6: left inner notch
        [-6.2, -5.2, 0.0],  // 7: left fin tip
        [-4.2, 1.8, 0.0],   // 8: left shoulder
    ];
    let colors = vec![
        [0.92, 0.94, 0.96, 1.0],
        [1.00, 1.00, 1.00, 1.0],
        [0.86, 0.88, 0.92, 1.0],
        [0.54, 0.56, 0.64, 1.0],
        [0.72, 0.75, 0.80, 1.0],
        [0.45, 0.48, 0.56, 1.0],
        [0.72, 0.75, 0.80, 1.0],
        [0.54, 0.56, 0.64, 1.0],
        [0.86, 0.88, 0.92, 1.0],
    ];
    let indices = vec![
        0, 1, 2, //
        0, 2, 3, //
        0, 3, 4, //
        0, 4, 5, //
        0, 5, 6, //
        0, 6, 7, //
        0, 7, 8, //
        0, 8, 1, //
    ];
    build_colored_2d_mesh(positions, colors, indices)
}

/// Builds a single 2D mesh combining a bright solid core (radius 3.2) and a soft
/// outer halo ring (radius 7.4) faded via vertex alpha, eliminating child glow entities.
pub fn build_food_mesh() -> Mesh {
    build_dual_ring_mesh(
        12,
        0.0,
        ([0.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        (3.2, 3.2, [1.0, 1.0, 1.0, 0.96]),
        (7.4, 7.4, [1.0, 1.0, 1.0, 0.0]),
        None,
    )
}

fn generate_backdrop_image(world_map: &WorldMap, half_size: f32, patchiness: f32) -> Image {
    let size = 1024u32;
    let mut data = vec![0u8; (size * size * 4) as usize];
    let inv = 1.0 / (size as f32);

    for py in 0..size {
        let ny = (py as f32 + 0.5) * inv * 2.0 - 1.0;
        let wy = -ny * half_size;
        for px in 0..size {
            let nx = (px as f32 + 0.5) * inv * 2.0 - 1.0;
            let wx = nx * half_size;
            let pos = Vec2::new(wx, wy);

            let fert = world_map.fertility_at(pos, patchiness);
            let minr = world_map.mineral_at(pos);

            // Deep Abyssal Void vs emerald-teal Fertility Islands & golden Mineral Atolls
            let shelf = if fert > 0.02 || minr > 0.05 { 1.0 } else { 0.0 };
            let mut r = 9.0 + shelf * 5.0 + fert * 10.0 + minr.powi(2) * 42.0;
            let mut g = 13.0 + shelf * 7.0 + fert * 42.0 + minr.powi(2) * 24.0;
            let mut b = 20.0 + shelf * 8.0 + fert * 26.0 + minr.powi(2) * 9.0;

            // Subtle 600-unit coordinate grid
            let gx = (wx.abs() % 600.0).min(600.0 - (wx.abs() % 600.0));
            let gy = (wy.abs() % 600.0).min(600.0 - (wy.abs() % 600.0));
            let grid_step = (half_size * 2.0) * inv;
            if gx < grid_step * 0.9 || gy < grid_step * 0.9 {
                r += 5.0;
                g += 7.0;
                b += 9.0;
            }

            // Delicate cyan/slate seam line marking the toroidal wrap boundary
            let edge_dist = (half_size - wx.abs()).min(half_size - wy.abs());
            if edge_dist < grid_step * 1.3 {
                r += 8.0;
                g += 20.0;
                b += 28.0;
            }

            let idx = ((py * size + px) * 4) as usize;
            data[idx] = r.clamp(0.0, 255.0) as u8;
            data[idx + 1] = g.clamp(0.0, 255.0) as u8;
            data[idx + 2] = b.clamp(0.0, 255.0) as u8;
            data[idx + 3] = 255;
        }
    }

    Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

fn init_shared_meshes(
    mut commands: Commands,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    mut handlers: ResMut<Handlers>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    handlers.mesh_sectarian = Some(meshes.add(build_sectarian_mesh()));
    handlers.mesh_food = Some(meshes.add(build_food_mesh()));
    handlers.mesh_wall = Some(meshes.add(crate::faction::build_wall_mesh()));
    handlers.mesh_farm = Some(meshes.add(crate::faction::build_farm_mesh()));
    handlers.mesh_hive = Some(meshes.add(crate::faction::build_hive_mesh()));
    handlers.mesh_egg = Some(meshes.add(crate::faction::build_egg_mesh()));

    handlers.mat_flora = Some(materials.add(Color::srgba(0.28, 0.92, 0.56, 0.98)));
    handlers.mat_nectar = Some(materials.add(Color::srgba(1.0, 0.82, 0.24, 0.98)));
    handlers.mat_carrion = Some(materials.add(Color::srgba(0.95, 0.28, 0.34, 0.98)));

    let img = generate_backdrop_image(&world_map, params.world_half_size, params.noise_patchiness);
    let handle = images.add(img);
    let span = params.world_half_size * 2.0;
    for iy in -1..=1 {
        for ix in -1..=1 {
            commands.spawn((
                BackdropTile { ix, iy },
                Sprite {
                    image: handle.clone(),
                    custom_size: Some(Vec2::splat(span)),
                    ..default()
                },
                Transform::from_xyz(ix as f32 * span, iy as f32 * span, -20.0),
            ));
        }
    }
}

fn refresh_backdrop_system(
    time: Res<Time<Real>>,
    params: Res<SimParams>,
    mut world_map: ResMut<WorldMap>,
    mut images: ResMut<Assets<Image>>,
    mut backdrop_q: Query<&mut Sprite, With<BackdropTile>>,
    mut cooldown: Local<f32>,
) {
    *cooldown = (*cooldown - time.delta_secs()).max(0.0);
    if (params.noise_patchiness - world_map.last_patchiness).abs() > 0.02 {
        world_map.backdrop_dirty = true;
    }
    if !world_map.backdrop_dirty || *cooldown > 0.0 {
        return;
    }
    world_map.backdrop_dirty = false;
    world_map.last_patchiness = params.noise_patchiness;
    *cooldown = 0.25;
    let img = generate_backdrop_image(&world_map, world_map.half_size, params.noise_patchiness);
    let handle = images.add(img);
    for mut sprite in &mut backdrop_q {
        sprite.image = handle.clone();
    }
}

fn setup_world_environment(
    mut commands: Commands,
    params: Res<SimParams>,
    mut world_map: ResMut<WorldMap>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut backdrop_q: Query<(&BackdropTile, &mut Sprite, &mut Transform)>,
) {
    let half = params.world_half_size;
    let span = half * 2.0;
    *world_map = WorldMap::new(params.world_seed, half, params.island_separation);
    world_map.last_patchiness = params.noise_patchiness;

    let img = generate_backdrop_image(&world_map, half, params.noise_patchiness);
    let handle = images.add(img);
    for (tile, mut sprite, mut tf) in &mut backdrop_q {
        sprite.image = handle.clone();
        sprite.custom_size = Some(Vec2::splat(span));
        tf.translation.x = tile.ix as f32 * span;
        tf.translation.y = tile.iy as f32 * span;
    }

    // Spawn basalt obstacle reefs across the periodic torus
    let mut rng = rand::rngs::SmallRng::seed_from_u64(params.world_seed as u64 ^ 0x9E37_79B9);
    let reef_core_mat = materials.add(Color::srgb(0.14, 0.16, 0.21));
    let reef_rim_mat = materials.add(Color::srgba(0.24, 0.29, 0.37, 0.65));

    let mut placed: Vec<(Vec2, f32)> = Vec::with_capacity(params.obstacle_count);

    for _ in 0..params.obstacle_count * 4 {
        if placed.len() >= params.obstacle_count {
            break;
        }
        let pos = Vec2::new(rng.random_range(-half..half), rng.random_range(-half..half));
        let radius = rng.random_range(65.0..175.0);
        // Avoid overlapping other reefs (checking across toroidal wrap seams)
        let too_close = placed
            .iter()
            .any(|(p, r)| torus_dist_sq(*p, pos, half) < (r + radius + 180.0).powi(2));
        if too_close {
            continue;
        }
        placed.push((pos, radius));

        let rim_mesh = meshes.add(Circle::new(radius + 8.0));
        let core_mesh = meshes.add(Circle::new(radius));
        commands
            .spawn((
                WorldEntity,
                Obstacle { radius },
                Mesh2d(rim_mesh),
                MeshMaterial2d(reef_rim_mat.clone()),
                Transform::from_xyz(pos.x, pos.y, -2.0),
                RigidBody::Static,
                Collider::circle(radius),
                CollisionLayers::new(
                    [GameLayer::Default, GameLayer::Obstacles],
                    [GameLayer::Sectarii],
                ),
            ))
            .with_children(|parent| {
                parent.spawn((
                    Mesh2d(core_mesh),
                    MeshMaterial2d(reef_core_mat.clone()),
                    Transform::from_xyz(0.0, 0.0, 0.5),
                ));
            });
    }
}
