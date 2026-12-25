use std::f32::consts::TAU;

use avian2d::prelude::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use rand::RngExt;
use serde::{Deserialize, Serialize};

use crate::{
    GameLayer, Handlers, Hp, Satiety, SimParams, Stamina, WorldEntity, WorldStats,
    food::{Food, FoodKind, spawn_food},
    sectarii::{Brain, Neat, Sectarian, SpatialGrid, Species},
    world::{Obstacle, WorldMap},
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeaponKind {
    MandibleLunge,
    VenomStrike,
    ShockPulse,
}

impl WeaponKind {
    pub fn label(self) -> &'static str {
        match self {
            WeaponKind::MandibleLunge => "Mandible Lunge",
            WeaponKind::VenomStrike => "Venom Strike",
            WeaponKind::ShockPulse => "Shock Pulse",
        }
    }
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
pub enum StructureKind {
    Wall,
    Farm,
    Hive,
}

impl StructureKind {
    pub fn label(self) -> &'static str {
        match self {
            StructureKind::Wall => "Bio-Wall",
            StructureKind::Farm => "Mycelium Farm",
            StructureKind::Hive => "Pheromone Hive",
        }
    }
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Traits {
    pub physique: f32,
    pub weapon: f32,
    pub craft: f32,
    pub social: f32,
    pub sense: f32,
}

impl Default for Traits {
    fn default() -> Self {
        Self {
            physique: 0.5,
            weapon: 0.5,
            craft: 0.5,
            social: 0.5,
            sense: 0.5,
        }
    }
}

impl Traits {
    pub fn normalize_budget(&mut self) {
        self.physique = self.physique.clamp(0.05, 0.95);
        self.social = self.social.clamp(0.05, 0.95);
        self.sense = self.sense.clamp(0.05, 0.95);
        self.weapon = self.weapon.clamp(0.0, 1.0);
        self.craft = self.craft.clamp(0.0, 1.0);

        let sum = self.physique + self.social + self.sense;
        if sum > 1.85 {
            let scale = 1.85 / sum;
            self.physique *= scale;
            self.social *= scale;
            self.sense *= scale;
        }
    }

    pub fn for_founder_species(species: usize, rng: &mut impl RngExt) -> Self {
        let (p, w, c, so, se) = match species % 6 {
            0 => (0.82, 0.16, 0.16, 0.52, 0.35), // Armored / Lunge / Wall
            1 => (0.40, 0.50, 0.50, 0.80, 0.52), // Balanced / Venom / Farm
            2 => (0.35, 0.84, 0.84, 0.84, 0.55), // Pack / Shock / Hive
            3 => (0.26, 0.50, 0.18, 0.36, 0.85), // Swift / Venom / Wall
            4 => (0.68, 0.84, 0.84, 0.45, 0.62), // Armored / Shock / Hive
            _ => (0.22, 0.16, 0.50, 0.65, 0.82), // Swift / Lunge / Farm
        };
        let mut t = Self {
            physique: p + rng.random_range(-0.06..0.06),
            weapon: w + rng.random_range(-0.06..0.06),
            craft: c + rng.random_range(-0.06..0.06),
            social: so + rng.random_range(-0.06..0.06),
            sense: se + rng.random_range(-0.06..0.06),
        };
        t.normalize_budget();
        t
    }

    pub fn crossover_mutate(
        a: &Self,
        b: Option<&Self>,
        speciated: bool,
        rng: &mut impl RngExt,
    ) -> Self {
        let mut t = match b {
            Some(mb) => Self {
                physique: 0.5 * (a.physique + mb.physique),
                weapon: 0.5 * (a.weapon + mb.weapon),
                craft: 0.5 * (a.craft + mb.craft),
                social: 0.5 * (a.social + mb.social),
                sense: 0.5 * (a.sense + mb.sense),
            },
            None => *a,
        };
        t.physique += rng.random_range(-0.05..0.05);
        t.weapon += rng.random_range(-0.05..0.05);
        t.craft += rng.random_range(-0.05..0.05);
        t.social += rng.random_range(-0.05..0.05);
        t.sense += rng.random_range(-0.05..0.05);

        if speciated {
            for _ in 0..2 {
                let delta = rng.random_range(-0.22..0.22);
                match rng.random_range(0..5) {
                    0 => t.physique += delta,
                    1 => t.weapon += delta,
                    2 => t.craft += delta,
                    3 => t.social += delta,
                    _ => t.sense += delta,
                }
            }
        }
        t.normalize_budget();
        t
    }

    #[inline]
    pub fn weapon_kind(&self) -> WeaponKind {
        if self.weapon < 0.34 {
            WeaponKind::MandibleLunge
        } else if self.weapon < 0.67 {
            WeaponKind::VenomStrike
        } else {
            WeaponKind::ShockPulse
        }
    }

    #[inline]
    pub fn structure_kind(&self) -> StructureKind {
        if self.craft < 0.34 {
            StructureKind::Wall
        } else if self.craft < 0.67 {
            StructureKind::Farm
        } else {
            StructureKind::Hive
        }
    }

    #[inline]
    pub fn sight_multiplier(&self) -> f32 {
        0.78 + 0.34 * self.sense
    }

    #[inline]
    pub fn thrust_multiplier(&self) -> f32 {
        1.18 - 0.28 * self.physique
    }

    #[inline]
    pub fn armor_multiplier(&self, kin_nearby: u16) -> f32 {
        (1.0 - 0.28 * self.physique - 0.05 * (kin_nearby.min(3) as f32) * self.social)
            .clamp(0.45, 1.0)
    }

    #[inline]
    pub fn metabolic_multiplier(&self) -> f32 {
        0.92 + 0.16 * self.sense
    }

    #[inline]
    pub fn flora_digest_efficiency(&self) -> f32 {
        0.62 + 0.52 * self.social + 0.22 * (1.0 - self.physique)
    }

    #[inline]
    pub fn nectar_efficiency(&self) -> f32 {
        0.80 + 0.65 * self.physique
    }

    #[inline]
    pub fn meat_efficiency(&self) -> f32 {
        0.75 + 0.85 * self.physique + 0.35 * (1.0 - self.social)
    }

    #[inline]
    pub fn toxin_multiplier(&self) -> f32 {
        (1.0 - 0.55 * self.sense).clamp(0.45, 1.0)
    }

    #[inline]
    pub fn distance(&self, other: &Self) -> f32 {
        let dp = (self.physique - other.physique).abs();
        let dw = (self.weapon - other.weapon).abs();
        let dc = (self.craft - other.craft).abs();
        let dso = (self.social - other.social).abs();
        let dse = (self.sense - other.sense).abs();
        (dp + dw + dc + dso + dse) / 5.0
    }

    pub fn doctrine_label(&self) -> &'static str {
        let sk = self.structure_kind();
        let wk = self.weapon_kind();
        if self.physique > 0.64 && sk == StructureKind::Wall {
            "Armored Mason"
        } else if self.social > 0.55 && sk == StructureKind::Farm {
            "Mycelium Farmer"
        } else if self.social > 0.55 && sk == StructureKind::Hive {
            "Hive-Mind"
        } else if self.physique > 0.64 {
            match wk {
                WeaponKind::MandibleLunge => "Armored Lancer",
                WeaponKind::VenomStrike => "Armored Venomancer",
                WeaponKind::ShockPulse => "Armored Shock-Raider",
            }
        } else if self.physique < 0.34 {
            match wk {
                WeaponKind::MandibleLunge => "Swift Lancer",
                WeaponKind::VenomStrike => "Swift Venomancer",
                WeaponKind::ShockPulse => "Swift Shock-Raider",
            }
        } else if self.social > 0.68 {
            match wk {
                WeaponKind::MandibleLunge => "Communal Lancer",
                WeaponKind::VenomStrike => "Communal Venomancer",
                WeaponKind::ShockPulse => "Communal Shock-Raider",
            }
        } else if self.sense > 0.68 {
            match wk {
                WeaponKind::MandibleLunge => "Keen Lancer",
                WeaponKind::VenomStrike => "Keen Venomancer",
                WeaponKind::ShockPulse => "Keen Shock-Raider",
            }
        } else {
            match wk {
                WeaponKind::MandibleLunge => "Balanced Lancer",
                WeaponKind::VenomStrike => "Balanced Venomancer",
                WeaponKind::ShockPulse => "Balanced Shock-Raider",
            }
        }
    }
}

#[derive(Component, Clone, Default)]
pub struct AbilityState {
    pub ability_cd: f32,
    pub build_cd: f32,
    pub repro_cd: f32,
    pub structures_built: u16,
    pub abilities_used: u16,
    pub venom_timer: f32,
    pub venom_dps: f32,
}

#[derive(Component, Clone)]
pub struct Structure {
    pub kind: StructureKind,
    pub species: usize,
    pub owner_key: usize,
    pub acc: f32,
}

pub struct EffectPulse {
    pub pos: Vec2,
    pub radius: f32,
    pub max_radius: f32,
    pub color: Color,
    pub ttl: f32,
    pub max_ttl: f32,
}

#[derive(Resource, Default)]
pub struct VisualEffects(pub Vec<EffectPulse>);

impl VisualEffects {
    pub fn push(&mut self, pos: Vec2, max_radius: f32, color: Color, ttl: f32) {
        if self.0.len() >= 96 {
            self.0.remove(0);
        }
        self.0.push(EffectPulse {
            pos,
            radius: 6.0,
            max_radius,
            color,
            ttl,
            max_ttl: ttl,
        });
    }
}

pub fn build_wall_mesh() -> Mesh {
    const SIDES: usize = 8;
    let mut positions = Vec::with_capacity(1 + SIDES * 2);
    let mut colors = Vec::with_capacity(1 + SIDES * 2);
    let mut uvs = Vec::with_capacity(1 + SIDES * 2);
    let mut normals = Vec::with_capacity(1 + SIDES * 2);
    let mut indices = Vec::with_capacity(SIDES * 9);

    positions.push([0.0, 0.0, 0.0]);
    colors.push([0.96, 0.96, 0.98, 1.0]);
    uvs.push([0.5, 0.5]);
    normals.push([0.0, 0.0, 1.0]);

    for i in 0..SIDES {
        let a = (i as f32 / SIDES as f32) * TAU + (TAU / 16.0);
        let (s, c) = a.sin_cos();
        positions.push([c * 8.2, s * 8.2, 0.0]);
        colors.push([0.84, 0.86, 0.92, 0.98]);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }
    for i in 0..SIDES {
        let a = (i as f32 / SIDES as f32) * TAU + (TAU / 16.0);
        let (s, c) = a.sin_cos();
        positions.push([c * 13.5, s * 13.5, 0.0]);
        colors.push([0.44, 0.48, 0.56, 0.92]);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }
    for i in 0..SIDES {
        let next = (i + 1) % SIDES;
        let i0 = 1 + i as u32;
        let i1 = 1 + next as u32;
        let o0 = 1 + SIDES as u32 + i as u32;
        let o1 = 1 + SIDES as u32 + next as u32;
        indices.extend_from_slice(&[0, i0, i1, i0, o0, o1, i0, o1, i1]);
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

pub fn build_farm_mesh() -> Mesh {
    const SEGMENTS: usize = 12;
    let mut positions = Vec::with_capacity(1 + SEGMENTS);
    let mut colors = Vec::with_capacity(1 + SEGMENTS);
    let mut uvs = Vec::with_capacity(1 + SEGMENTS);
    let mut normals = Vec::with_capacity(1 + SEGMENTS);
    let mut indices = Vec::with_capacity(SEGMENTS * 3);

    positions.push([0.0, 0.0, 0.0]);
    colors.push([0.75, 0.96, 0.80, 0.65]);
    uvs.push([0.5, 0.5]);
    normals.push([0.0, 0.0, 1.0]);

    for i in 0..SEGMENTS {
        let a = (i as f32 / SEGMENTS as f32) * TAU;
        let (s, c) = a.sin_cos();
        let rad = if i % 2 == 0 { 18.0 } else { 11.2 };
        let col = if i % 2 == 0 {
            [0.95, 1.0, 0.96, 0.86]
        } else {
            [0.52, 0.84, 0.62, 0.50]
        };
        positions.push([c * rad, s * rad, 0.0]);
        colors.push(col);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }
    for i in 0..SEGMENTS {
        let next = (i + 1) % SEGMENTS;
        indices.extend_from_slice(&[0, 1 + i as u32, 1 + next as u32]);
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

pub fn build_hive_mesh() -> Mesh {
    const POINTS: usize = 8;
    let mut positions = Vec::with_capacity(1 + POINTS);
    let mut colors = Vec::with_capacity(1 + POINTS);
    let mut uvs = Vec::with_capacity(1 + POINTS);
    let mut normals = Vec::with_capacity(1 + POINTS);
    let mut indices = Vec::with_capacity(POINTS * 3);

    positions.push([0.0, 0.0, 0.0]);
    colors.push([1.0, 1.0, 1.0, 0.98]);
    uvs.push([0.5, 0.5]);
    normals.push([0.0, 0.0, 1.0]);

    for i in 0..POINTS {
        let a = (i as f32 / POINTS as f32) * TAU;
        let (s, c) = a.sin_cos();
        let rad = if i % 2 == 0 { 20.0 } else { 9.0 };
        let col = if i % 2 == 0 {
            [0.92, 0.96, 1.0, 0.85]
        } else {
            [0.65, 0.80, 0.95, 0.45]
        };
        positions.push([c * rad, s * rad, 0.0]);
        colors.push(col);
        uvs.push([0.5, 0.5]);
        normals.push([0.0, 0.0, 1.0]);
    }
    for i in 0..POINTS {
        let next = (i + 1) % POINTS;
        indices.extend_from_slice(&[0, 1 + i as u32, 1 + next as u32]);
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

pub fn spawn_structure(
    commands: &mut Commands,
    handlers: &Handlers,
    kind: StructureKind,
    species: usize,
    owner_key: usize,
    pos: Vec2,
) {
    let mesh = match kind {
        StructureKind::Wall => handlers.mesh_wall.clone().unwrap(),
        StructureKind::Farm => handlers.mesh_farm.clone().unwrap(),
        StructureKind::Hive => handlers.mesh_hive.clone().unwrap(),
    };
    let mat = handlers
        .mat_struct_sectarii
        .get(&species)
        .or_else(|| handlers.material_sectarii.get(&species))
        .unwrap()
        .clone();
    let hp = match kind {
        StructureKind::Wall => 2.6,
        StructureKind::Farm => 1.6,
        StructureKind::Hive => 1.8,
    };

    let mut ec = commands.spawn((
        WorldEntity,
        Structure {
            kind,
            species,
            owner_key,
            acc: 0.0,
        },
        kind,
        Hp(hp),
        Mesh2d(mesh),
        MeshMaterial2d(mat),
        Transform::from_xyz(pos.x, pos.y, -1.5),
    ));
    if kind == StructureKind::Wall {
        ec.insert((
            RigidBody::Static,
            Collider::circle(13.5),
            CollisionLayers::new(
                [GameLayer::Default, GameLayer::Obstacles],
                [GameLayer::Sectarii],
            ),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ability_and_build_system(
    mut commands: Commands,
    time: Res<Time>,
    params: Res<SimParams>,
    grid: Res<SpatialGrid>,
    handlers: Res<Handlers>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut effects: ResMut<VisualEffects>,
    obstacles: Query<(&Transform, &Obstacle), (Without<Sectarian>, Without<Structure>, Without<Food>)>,
    mut sectarii: Query<
        (
            &Transform,
            &mut Hp,
            &mut Satiety,
            &mut Stamina,
            &mut LinearVelocity,
            &mut Brain,
            &Species,
            &Traits,
            &mut AbilityState,
        ),
        (With<Sectarian>, Without<Food>, Without<Structure>),
    >,
) {
    if grid.dims == 0 {
        return;
    }
    let dt = time.delta_secs() * params.sim_speed;
    if dt <= 0.0 {
        return;
    }
    let atk = params.attack_power;
    let bound = (params.world_half_size - 120.0).max(200.0);
    let obs: Vec<(Vec2, f32)> = obstacles
        .iter()
        .map(|(t, o)| (t.translation.truncate(), o.radius))
        .collect();
    let mut cur_structs = grid.structs.len();
    let mut new_struct_positions: Vec<Vec2> = Vec::new();

    for si in 0..grid.sects.len() {
        let (parent_e, ppos, psp) = grid.sects[si];
        let mut trigger_ability: Option<(WeaponKind, Vec2, Vec2, f32)> = None;
        let mut trigger_build: Option<(StructureKind, Vec2, usize)> = None;

        if let Ok((
            tf,
            _,
            mut satiety,
            mut stamina,
            mut lv,
            mut brain,
            sp,
            traits,
            mut abil,
        )) = sectarii.get_mut(parent_e)
        {
            abil.ability_cd = (abil.ability_cd - dt).max(0.0);
            abil.build_cd = (abil.build_cd - dt).max(0.0);
            abil.repro_cd = (abil.repro_cd - dt).max(0.0);
            let fwd = tf.local_y().truncate().normalize_or_zero();

            let ability_out = brain.last_outputs[3];
            let build_out = brain.last_outputs[4];

            if ability_out > 0.45 && abil.ability_cd <= 0.0 && stamina.0 > 0.28 && atk > 0.0 {
                let wk = traits.weapon_kind();
                abil.ability_cd = 2.8;
                stamina.0 = (stamina.0 - 0.22).max(0.0);
                abil.abilities_used = abil.abilities_used.saturating_add(1);
                stats.ability_uses += 1;
                if wk == WeaponKind::MandibleLunge {
                    lv.0 += fwd * 18.0;
                }
                trigger_ability = Some((wk, tf.translation.truncate(), fwd, traits.physique));
            }

            if params.structures_enabled
                && build_out > 0.55
                && abil.build_cd <= 0.0
                && satiety.0 > 1.16
                && stamina.0 > 0.55
                && cur_structs < params.max_structures
            {
                let sk = traits.structure_kind();
                let raw_pos = if sk == StructureKind::Wall {
                    ppos - fwd * 22.0
                } else {
                    ppos + fwd * 14.0
                };
                let bpos = Vec2::new(raw_pos.x.clamp(-bound, bound), raw_pos.y.clamp(-bound, bound));

                let mut blocked = new_struct_positions
                    .iter()
                    .any(|p| p.distance_squared(bpos) < 38.0 * 38.0)
                    || obs
                        .iter()
                        .any(|&(op, orad)| op.distance(bpos) < orad + 22.0);

                if !blocked {
                    let check_r = 40.0f32;
                    let cx_min = grid.cell_1d(bpos.x - check_r) as usize;
                    let cx_max = grid.cell_1d(bpos.x + check_r) as usize;
                    let cy_min = grid.cell_1d(bpos.y - check_r) as usize;
                    let cy_max = grid.cell_1d(bpos.y + check_r) as usize;

                    'scan: for cy in cy_min..=cy_max {
                        let row = cy * grid.dims;
                        for cx in cx_min..=cx_max {
                            let cell = row + cx;
                            let mut st_idx = grid.struct_head[cell];
                            while st_idx != u32::MAX {
                                let (_, spos, _, _) = grid.structs[st_idx as usize];
                                st_idx = grid.struct_next[st_idx as usize];
                                if spos.distance_squared(bpos) < 38.0 * 38.0 {
                                    blocked = true;
                                    break 'scan;
                                }
                            }
                            if sk == StructureKind::Wall {
                                let mut s_idx = grid.sect_head[cell];
                                while s_idx != u32::MAX {
                                    let (_, opos, _) = grid.sects[s_idx as usize];
                                    s_idx = grid.sect_next[s_idx as usize];
                                    if opos.distance_squared(bpos) < 20.0 * 20.0 {
                                        blocked = true;
                                        break 'scan;
                                    }
                                }
                            }
                        }
                    }
                }

                if !blocked {
                    stamina.0 = (stamina.0 - 0.50).max(0.0);
                    satiety.0 -= if sk == StructureKind::Wall { 0.14 } else { 0.18 };
                    abil.build_cd = 9.0;
                    abil.structures_built = abil.structures_built.saturating_add(1);
                    stats.structures_built += 1;
                    brain.coop_bonus += 0.30;
                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                        a.fitness += 0.35;
                    }
                    cur_structs += 1;
                    new_struct_positions.push(bpos);
                    trigger_build = Some((sk, bpos, sp.0));
                }
            }
        }

        if let Some((sk, bpos, species)) = trigger_build {
            let owner_key = sectarii
                .get(parent_e)
                .map(|r| r.5.key)
                .unwrap_or(0);
            spawn_structure(&mut commands, &handlers, sk, species, owner_key, bpos);
            let rgb = handlers
                .color_sectarii
                .get(&species)
                .copied()
                .unwrap_or([120, 220, 180]);
            effects.push(
                bpos,
                32.0,
                Color::srgb_u8(rgb[0], rgb[1], rgb[2]),
                0.35,
            );
        }

        if let Some((wk, apos, fwd, atk_physique)) = trigger_ability {
            let range = match wk {
                WeaponKind::MandibleLunge => 30.0f32,
                WeaponKind::VenomStrike => 38.0f32,
                WeaponKind::ShockPulse => 64.0f32,
            };
            let range_sq = range * range;
            let cx_min = grid.cell_1d(apos.x - range) as usize;
            let cx_max = grid.cell_1d(apos.x + range) as usize;
            let cy_min = grid.cell_1d(apos.y - range) as usize;
            let cy_max = grid.cell_1d(apos.y + range) as usize;

            let mut targets: Vec<(Entity, f32, Vec2)> = Vec::new();
            for cy in cy_min..=cy_max {
                let row = cy * grid.dims;
                for cx in cx_min..=cx_max {
                    let cell = row + cx;
                    let mut s_idx = grid.sect_head[cell];
                    while s_idx != u32::MAX {
                        let (other_e, opos, osp) = grid.sects[s_idx as usize];
                        s_idx = grid.sect_next[s_idx as usize];
                        if other_e == parent_e || osp == psp {
                            continue;
                        }
                        let delta = opos - apos;
                        let d_sq = delta.length_squared();
                        if d_sq <= range_sq && d_sq > 0.0001 {
                            let dir = delta / d_sq.sqrt();
                            let min_dot = if wk == WeaponKind::ShockPulse { 0.25 } else { 0.1 };
                            if fwd.dot(dir) > min_dot {
                                targets.push((other_e, d_sq, dir));
                            }
                        }
                    }
                }
            }
            targets.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            match wk {
                WeaponKind::MandibleLunge => {
                    effects.push(apos + fwd * 14.0, 24.0, Color::srgb(1.0, 0.56, 0.18), 0.26);
                    if let Some((re, _, _)) = targets.first().copied()
                        && let Ok([mut attacker, mut rival]) =
                            sectarii.get_many_mut([parent_e, re])
                    {
                        let raw = (0.34 + 0.18 * atk_physique) * atk;
                        let dmg = raw.min(rival.1.0.max(0.0));
                        if dmg > 0.0 {
                            let was_alive = rival.1.0 > 0.0;
                            rival.1.0 -= dmg;
                            if was_alive && rival.1.0 <= 0.0 {
                                attacker.5.kills += 1;
                                stats.predation_kills += 1;
                            }
                            let meat_eff = attacker.7.meat_efficiency();
                            attacker.2.0 = (attacker.2.0 + dmg * 0.42 * meat_eff).min(2.0);
                            attacker.1.0 = (attacker.1.0 + dmg * 0.22 * meat_eff).min(2.0);
                            attacker.5.damage_dealt += dmg;
                            attacker.5.fitness.1 += dmg * 0.50;
                            attacker.5.coop_bonus += dmg * 0.25;
                            if let Some(a) = neat.0.agents.get_mut(&attacker.5.key) {
                                a.fitness += dmg * 0.50;
                            }
                        }
                    }
                }
                WeaponKind::VenomStrike => {
                    effects.push(apos + fwd * 18.0, 30.0, Color::srgb(0.32, 0.95, 0.36), 0.32);
                    if let Some((re, _, _)) = targets.first().copied()
                        && let Ok([mut attacker, mut rival]) =
                            sectarii.get_many_mut([parent_e, re])
                    {
                        let dmg = (0.16 * atk).min(rival.1.0.max(0.0));
                        if dmg > 0.0 {
                            let was_alive = rival.1.0 > 0.0;
                            rival.1.0 -= dmg;
                            if was_alive && rival.1.0 <= 0.0 {
                                attacker.5.kills += 1;
                                stats.predation_kills += 1;
                            }
                            attacker.5.damage_dealt += dmg;
                            attacker.5.fitness.1 += dmg * 0.50;
                            attacker.5.coop_bonus += dmg * 0.25;
                            if let Some(a) = neat.0.agents.get_mut(&attacker.5.key) {
                                a.fitness += dmg * 0.50;
                            }
                        }
                        if rival.1.0 > 0.0 {
                            rival.8.venom_timer = 3.5;
                            rival.8.venom_dps = 0.085 * atk;
                        }
                    }
                }
                WeaponKind::ShockPulse => {
                    effects.push(apos, 64.0, Color::srgb(0.45, 0.78, 1.0), 0.34);
                    for (re, _, dir) in targets.into_iter().take(3) {
                        if let Ok([mut attacker, mut rival]) =
                            sectarii.get_many_mut([parent_e, re])
                        {
                            rival.4.0 += dir * 22.0;
                            let dmg = (0.24 * atk).min(rival.1.0.max(0.0));
                            if dmg > 0.0 {
                                let was_alive = rival.1.0 > 0.0;
                                rival.1.0 -= dmg;
                                if was_alive && rival.1.0 <= 0.0 {
                                    attacker.5.kills += 1;
                                    stats.predation_kills += 1;
                                }
                                attacker.5.damage_dealt += dmg;
                                attacker.5.fitness.1 += dmg * 0.50;
                                attacker.5.coop_bonus += dmg * 0.25;
                                if let Some(a) = neat.0.agents.get_mut(&attacker.5.key) {
                                    a.fitness += dmg * 0.50;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn structure_tick_system(
    mut commands: Commands,
    time: Res<Time>,
    params: Res<SimParams>,
    grid: Res<SpatialGrid>,
    world_map: Res<WorldMap>,
    handlers: Res<Handlers>,
    mut neat: ResMut<Neat>,
    foods_q: Query<&Food, (With<Food>, Without<Structure>, Without<Sectarian>)>,
    mut structs: Query<
        (Entity, &mut Hp, &mut Transform, &mut Structure),
        (With<Structure>, Without<Sectarian>, Without<Food>),
    >,
    mut sectarii: Query<
        (&mut Hp, &mut Satiety, &mut Stamina),
        (With<Sectarian>, Without<Structure>, Without<Food>),
    >,
) {
    let dt = time.delta_secs() * params.sim_speed;
    if dt <= 0.0 {
        return;
    }

    let mut cur_food = foods_q.iter().len();
    let bound = (params.world_half_size - 80.0).max(200.0);
    let mut rng = rand::rng();

    for (e, mut hp, mut tr, mut st) in &mut structs {
        let (decay, max_hp) = match st.kind {
            StructureKind::Wall => (0.006, 2.6),
            StructureKind::Farm => (0.012, 1.6),
            StructureKind::Hive => (0.010, 1.8),
        };
        hp.0 -= dt * decay;
        if hp.0 <= 0.0 {
            commands.entity(e).despawn();
            continue;
        }
        hp.0 = hp.0.min(max_hp);
        if st.kind != StructureKind::Wall {
            let s = (0.75 + 0.25 * (hp.0 / max_hp)).clamp(0.55, 1.25);
            if (s - tr.scale.x).abs() >= 0.03 {
                tr.scale = Vec3::splat(s);
            }
        }

        let pos = tr.translation.truncate();
        match st.kind {
            StructureKind::Wall => {}
            StructureKind::Farm => {
                let fert = world_map.fertility_at(pos, params.noise_patchiness);
                let sat =
                    (1.0 - cur_food as f32 / params.max_food.max(1) as f32).clamp(0.25, 1.0);
                st.acc += dt * (0.030 + 0.036 * fert) * sat;
                if st.acc >= 1.0 {
                    st.acc -= 1.0;
                    if cur_food < params.max_food {
                        let angle = rng.random_range(0.0..TAU);
                        let rad = rng.random_range(10.0..26.0);
                        let fpos = Vec2::new(
                            (pos.x + angle.cos() * rad).clamp(-bound, bound),
                            (pos.y + angle.sin() * rad).clamp(-bound, bound),
                        );
                        let (kind, fhp) = if rng.random_bool(0.25) {
                            (FoodKind::Nectar, rng.random_range(1.20..1.60))
                        } else if rng.random_bool(0.5) {
                            (FoodKind::Flora, rng.random_range(0.70..1.05))
                        } else {
                            (FoodKind::SporeB, rng.random_range(0.70..1.05))
                        };
                        spawn_food(&mut commands, &handlers, fpos, fhp, kind);
                        cur_food += 1;
                        if let Some(a) = neat.0.agents.get_mut(&st.owner_key) {
                            a.fitness += 0.30;
                        }
                    }
                }
            }
            StructureKind::Hive => {
                if grid.dims == 0 {
                    continue;
                }
                let r = 115.0f32;
                let r2 = r * r;
                let cx_min = grid.cell_1d(pos.x - r) as usize;
                let cx_max = grid.cell_1d(pos.x + r) as usize;
                let cy_min = grid.cell_1d(pos.y - r) as usize;
                let cy_max = grid.cell_1d(pos.y + r) as usize;
                let mut healed_any = false;

                for cy in cy_min..=cy_max {
                    let row = cy * grid.dims;
                    for cx in cx_min..=cx_max {
                        let cell = row + cx;
                        let mut s_idx = grid.sect_head[cell];
                        while s_idx != u32::MAX {
                            let (se, spos, ssp) = grid.sects[s_idx as usize];
                            s_idx = grid.sect_next[s_idx as usize];
                            if ssp == st.species
                                && spos.distance_squared(pos) <= r2
                                && let Ok((mut shp, mut ssat, mut sst)) = sectarii.get_mut(se)
                            {
                                shp.0 = (shp.0 + 0.11 * dt).min(2.0);
                                sst.0 = (sst.0 + 0.26 * dt).min(2.0);
                                // Clan Granary: well-fed members trickle reserves in; hungry members draw out
                                let granary_thresh = (params.reproduction_threshold + 0.06).min(1.90);
                                if ssat.0 > granary_thresh && st.acc < 2.5 {
                                    let dep = (0.04 * dt)
                                        .min(ssat.0 - (granary_thresh - 0.08))
                                        .min(2.5 - st.acc);
                                    if dep > 0.0 {
                                        ssat.0 -= dep;
                                        st.acc += dep;
                                    }
                                } else if ssat.0 < 0.85 && st.acc > 0.0 {
                                    let draw = (0.14 * dt).min(st.acc).min(1.05 - ssat.0);
                                    if draw > 0.0 {
                                        st.acc -= draw;
                                        ssat.0 = (ssat.0 + draw).min(2.0);
                                    }
                                }
                                healed_any = true;
                            }
                        }
                    }
                }
                if healed_any && let Some(a) = neat.0.agents.get_mut(&st.owner_key) {
                    a.fitness += 0.08 * dt;
                }
            }
        }
    }
}

pub fn venom_tick_system(
    time: Res<Time>,
    params: Res<SimParams>,
    mut sectarii: Query<
        (&mut AbilityState, &mut Hp, &mut Stamina, &mut LinearVelocity),
        (With<Sectarian>, Without<Food>, Without<Structure>),
    >,
) {
    let dt = time.delta_secs() * params.sim_speed;
    if dt <= 0.0 {
        return;
    }
    let slow = (1.0 - 1.8 * dt).clamp(0.75, 1.0);
    sectarii
        .par_iter_mut()
        .for_each(|(mut abil, mut hp, mut stamina, mut lv)| {
            if abil.venom_timer > 0.0 {
                abil.venom_timer = (abil.venom_timer - dt).max(0.0);
                hp.0 -= abil.venom_dps * dt;
                stamina.0 = (stamina.0 - abil.venom_dps * 0.8 * dt).max(0.0);
                lv.0 *= slow;
            }
        });
}

pub fn draw_effects_gizmos(
    mut gizmos: Gizmos,
    time: Res<Time<Real>>,
    params: Res<SimParams>,
    mut effects: ResMut<VisualEffects>,
    sectarii: Query<(&Transform, &AbilityState), With<Sectarian>>,
) {
    let dt = if params.paused || params.sim_speed <= 0.001 {
        0.0
    } else {
        time.delta_secs().min(0.05) * params.sim_speed * 0.5
    };

    effects.0.retain_mut(|p| {
        p.ttl -= dt;
        let t = (1.0 - (p.ttl / p.max_ttl).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        p.radius = 6.0 + (p.max_radius - 6.0) * t;
        let alpha = (1.0 - t) * 0.85;
        gizmos.circle_2d(p.pos, p.radius, p.color.with_alpha(alpha));
        p.ttl > 0.0
    });

    for (tf, abil) in &sectarii {
        if abil.venom_timer > 0.0 {
            gizmos.circle_2d(
                tf.translation.truncate(),
                10.5,
                Color::srgba(0.32, 0.95, 0.36, 0.78),
            );
        }
    }
}
