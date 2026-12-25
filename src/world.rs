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

impl Plugin for WorldPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(WorldMap::new(42))
            .add_systems(Startup, init_shared_meshes)
            .add_systems(
                OnEnter(AppState::Running),
                (setup_world_environment, ApplyDeferred)
                    .chain()
                    .in_set(WorldEnvReady),
            );
    }
}

#[derive(Component)]
pub struct Obstacle {
    pub radius: f32,
}

#[derive(Component)]
pub struct BackdropSprite;

#[derive(Resource)]
pub struct WorldMap {
    pub seed: u32,
    pub season_phase: f32,
    fertility_fbm: Fbm<Perlin>,
    mineral_fbm: Fbm<Perlin>,
}

impl WorldMap {
    pub fn new(seed: u32) -> Self {
        Self {
            seed,
            season_phase: 0.0,
            fertility_fbm: Fbm::<Perlin>::new(seed).set_octaves(3),
            mineral_fbm: Fbm::<Perlin>::new(seed.wrapping_add(1337)).set_octaves(2),
        }
    }

    /// Returns fertility in `[0.0, 1.0]` at world position `pos`.
    pub fn fertility_at(&self, pos: Vec2, patchiness: f32) -> f32 {
        let scale = 0.00052;
        let raw = self.fertility_fbm.get([
            (pos.x * scale) as f64,
            (pos.y * scale) as f64,
            self.season_phase as f64,
        ]) as f32;
        let norm = (raw * 0.65 + 0.5).clamp(0.0, 1.0);
        // Apply patchiness contrast curve around 0.5
        ((norm - 0.5) * patchiness + 0.5).clamp(0.0, 1.0)
    }

    /// Seasonal biochemical polarity in `[-1.0, 1.0]`.
    /// When `>= 0`, emerald `Flora` is nutritious and violet `SporeB` is bitter/toxic.
    /// When `< 0`, violet `SporeB` is nutritious and emerald `Flora` is bitter/toxic.
    #[inline]
    pub fn spore_polarity(&self) -> f32 {
        (self.season_phase * 14.0).sin()
    }

    /// Returns mineral ridge density in `[0.0, 1.0]` at world position `pos`.
    pub fn mineral_at(&self, pos: Vec2) -> f32 {
        let scale = 0.00078;
        let raw = self.mineral_fbm.get([
            (pos.x * scale) as f64,
            (pos.y * scale) as f64,
            (self.season_phase * 0.35) as f64,
        ]) as f32;
        // Ridged transformation highlights thin mineral veins
        (1.0 - raw.abs() * 1.45).clamp(0.0, 1.0)
    }

    pub fn biome_label(&self, pos: Vec2, patchiness: f32) -> &'static str {
        let f = self.fertility_at(pos, patchiness);
        let m = self.mineral_at(pos);
        if m > 0.68 {
            "Mineral Ridge"
        } else if f > 0.68 {
            "Lush Grove"
        } else if f > 0.42 {
            "Fertile Meadow"
        } else {
            "Abyssal Plain"
        }
    }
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
    let uvs = vec![[0.5, 0.5]; 9];
    let normals = vec![[0.0, 0.0, 1.0]; 9];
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

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds a single 2D mesh combining a bright solid core (radius 3.2) and a soft
/// outer halo ring (radius 7.4) faded via vertex alpha, eliminating child glow entities.
pub fn build_food_mesh() -> Mesh {
    const SEGMENTS: usize = 12;
    let mut positions = Vec::with_capacity(1 + SEGMENTS * 2);
    let mut colors = Vec::with_capacity(1 + SEGMENTS * 2);
    let mut uvs = Vec::with_capacity(1 + SEGMENTS * 2);
    let mut normals = Vec::with_capacity(1 + SEGMENTS * 2);
    let mut indices = Vec::with_capacity(SEGMENTS * 9);

    positions.push([0.0, 0.0, 0.0]);
    colors.push([1.0, 1.0, 1.0, 1.0]);
    uvs.push([0.5, 0.5]);
    normals.push([0.0, 0.0, 1.0]);

    for i in 0..SEGMENTS {
        let a = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        positions.push([c * 3.2, s * 3.2, 0.0]);
        colors.push([1.0, 1.0, 1.0, 0.96]);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }
    for i in 0..SEGMENTS {
        let a = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        positions.push([c * 7.4, s * 7.4, 0.0]);
        colors.push([1.0, 1.0, 1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }

    for i in 0..SEGMENTS {
        let next = (i + 1) % SEGMENTS;
        let i0 = 1 + i as u32;
        let i1 = 1 + next as u32;
        let o0 = 1 + SEGMENTS as u32 + i as u32;
        let o1 = 1 + SEGMENTS as u32 + next as u32;
        indices.extend_from_slice(&[0, i0, i1]);
        indices.extend_from_slice(&[i0, o0, o1]);
        indices.extend_from_slice(&[i0, o1, i1]);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn generate_backdrop_image(world_map: &WorldMap, half_size: f32, patchiness: f32) -> Image {
    let size = 768u32;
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

            // Base abyssal slate + fertile teal groves + mineral warm ridges
            let mut r = 13.0 + fert * 8.0 + minr.powi(2) * 32.0;
            let mut g = 17.0 + fert * 32.0 + minr.powi(2) * 16.0;
            let mut b = 24.0 + fert * 20.0 + minr.powi(2) * 8.0;

            // Subtle 600-unit coordinate grid
            let gx = (wx.abs() % 600.0).min(600.0 - (wx.abs() % 600.0));
            let gy = (wy.abs() % 600.0).min(600.0 - (wy.abs() % 600.0));
            let grid_step = (half_size * 2.0) * inv;
            if gx < grid_step * 0.9 || gy < grid_step * 0.9 {
                r += 5.0;
                g += 7.0;
                b += 9.0;
            }

            // Outer arena border glow
            let edge_dist = (half_size - wx.abs()).min(half_size - wy.abs());
            if edge_dist < 80.0 {
                let border_t = (1.0 - edge_dist / 80.0).clamp(0.0, 1.0);
                r += border_t * 36.0;
                g += border_t * 22.0;
                b += border_t * 26.0;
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

    handlers.mat_flora = Some(materials.add(Color::srgba(0.28, 0.92, 0.56, 0.98)));
    handlers.mat_spore_b = Some(materials.add(Color::srgba(0.78, 0.42, 0.96, 0.98)));
    handlers.mat_nectar = Some(materials.add(Color::srgba(1.0, 0.82, 0.24, 0.98)));
    handlers.mat_carrion = Some(materials.add(Color::srgba(0.95, 0.28, 0.34, 0.98)));

    let img = generate_backdrop_image(&world_map, params.world_half_size, params.noise_patchiness);
    let handle = images.add(img);
    commands.spawn((
        BackdropSprite,
        Sprite {
            image: handle,
            custom_size: Some(Vec2::splat(params.world_half_size * 2.0)),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, -20.0),
    ));
}

fn setup_world_environment(
    mut commands: Commands,
    params: Res<SimParams>,
    mut world_map: ResMut<WorldMap>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut backdrop_q: Query<(&mut Sprite, &mut Transform), With<BackdropSprite>>,
) {
    *world_map = WorldMap::new(params.world_seed);

    let img = generate_backdrop_image(&world_map, params.world_half_size, params.noise_patchiness);
    let handle = images.add(img);
    if let Ok((mut sprite, _)) = backdrop_q.single_mut() {
        sprite.image = handle;
        sprite.custom_size = Some(Vec2::splat(params.world_half_size * 2.0));
    }

    // Spawn basalt obstacle reefs in lower-fertility zones
    let mut rng = rand::rngs::SmallRng::seed_from_u64(params.world_seed as u64 ^ 0x9E37_79B9);
    let reef_core_mat = materials.add(Color::srgb(0.14, 0.16, 0.21));
    let reef_rim_mat = materials.add(Color::srgba(0.24, 0.29, 0.37, 0.65));

    let bound = params.world_half_size - 400.0;
    let mut placed: Vec<(Vec2, f32)> = Vec::with_capacity(params.obstacle_count);

    for _ in 0..params.obstacle_count * 4 {
        if placed.len() >= params.obstacle_count {
            break;
        }
        let pos = Vec2::new(rng.random_range(-bound..bound), rng.random_range(-bound..bound));
        let radius = rng.random_range(65.0..175.0);
        // Avoid overlapping other reefs or crowding the lush groves
        let too_close = placed
            .iter()
            .any(|(p, r)| p.distance(pos) < (r + radius + 180.0));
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
