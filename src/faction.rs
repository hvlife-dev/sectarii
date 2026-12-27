use std::f32::consts::TAU;

use avian2d::prelude::*;
use bevy::prelude::*;
use rand::RngExt;
use serde::{Deserialize, Serialize};

use crate::{
    GameLayer, Handlers, Hp, Satiety, SimParams, Stamina, WorldEntity, WorldStats,
    food::{Food, FoodKind, spawn_food},
    pheromone::PheromoneGrid,
    sectarii::{Body, Brain, Egg, Neat, Sectarian, SpatialGrid, Species},
    world::{
        Obstacle, WorldMap, build_colored_2d_mesh, build_dual_ring_mesh, torus_delta,
        torus_dist_sq, wrap_pos,
    },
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

    #[inline]
    pub fn max_hp(self) -> f32 {
        match self {
            StructureKind::Wall => 2.6,
            StructureKind::Farm => 1.6,
            StructureKind::Hive => 1.8,
        }
    }

    #[inline]
    pub fn decay_rate(self, mineral: f32) -> f32 {
        match self {
            StructureKind::Wall => 0.0055 - 0.0020 * mineral,
            StructureKind::Farm => 0.012,
            StructureKind::Hive => 0.010,
        }
    }
}

fn default_diet() -> f32 {
    0.22
}

fn default_adult_size() -> f32 {
    1.0
}

fn default_phero_channel() -> f32 {
    0.33
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Traits {
    pub physique: f32,
    pub weapon: f32,
    pub craft: f32,
    pub social: f32,
    pub sense: f32,
    #[serde(default)]
    pub w_stomach: f32,
    #[serde(default)]
    pub w_muscle: f32,
    #[serde(default)]
    pub w_armor: f32,
    #[serde(default)]
    pub w_throat: f32,
    #[serde(default)]
    pub w_womb: f32,
    #[serde(default)]
    pub w_fat: f32,
    #[serde(default = "default_diet")]
    pub diet: f32,
    #[serde(default = "default_adult_size")]
    pub adult_size: f32,
    #[serde(default = "default_phero_channel")]
    pub phero_channel: f32,
}

impl Default for Traits {
    fn default() -> Self {
        let mut t = Self {
            physique: 0.5,
            weapon: 0.5,
            craft: 0.5,
            social: 0.5,
            sense: 0.5,
            w_stomach: 0.22,
            w_muscle: 0.18,
            w_armor: 0.16,
            w_throat: 0.16,
            w_womb: 0.14,
            w_fat: 0.14,
            diet: default_diet(),
            adult_size: default_adult_size(),
            phero_channel: default_phero_channel(),
        };
        t.normalize_budget();
        t
    }
}

impl Traits {
    pub fn normalize_budget(&mut self) {
        self.physique = self.physique.clamp(0.05, 0.95);
        self.social = self.social.clamp(0.05, 0.95);
        self.sense = self.sense.clamp(0.05, 0.95);
        self.weapon = self.weapon.clamp(0.0, 1.0);
        self.craft = self.craft.clamp(0.0, 1.0);

        let organ_sum = self.w_stomach
            + self.w_muscle
            + self.w_armor
            + self.w_throat
            + self.w_womb
            + self.w_fat;
        if organ_sum <= 0.01 {
            // Legacy save auto-hydration from pre-WAGG stats
            self.w_armor = (0.08 + 0.28 * self.physique).max(0.03);
            self.w_throat =
                (0.08 + 0.22 * self.physique + 0.10 * (1.0 - self.social)).max(0.03);
            self.w_muscle = (0.12 + 0.22 * (1.0 - self.physique)).max(0.03);
            self.w_stomach = (0.14 + 0.20 * self.social).max(0.03);
            self.w_womb = (0.10 + 0.18 * self.social).max(0.03);
            self.w_fat = (0.10 + 0.16 * self.sense).max(0.03);
        }

        self.w_stomach = self.w_stomach.clamp(0.03, 0.72);
        self.w_muscle = self.w_muscle.clamp(0.03, 0.72);
        self.w_armor = self.w_armor.clamp(0.03, 0.72);
        self.w_throat = self.w_throat.clamp(0.03, 0.72);
        self.w_womb = self.w_womb.clamp(0.03, 0.72);
        self.w_fat = self.w_fat.clamp(0.03, 0.72);
        let norm = self.w_stomach
            + self.w_muscle
            + self.w_armor
            + self.w_throat
            + self.w_womb
            + self.w_fat;
        let inv = 1.0 / norm.max(1e-5);
        self.w_stomach *= inv;
        self.w_muscle *= inv;
        self.w_armor *= inv;
        self.w_throat *= inv;
        self.w_womb *= inv;
        self.w_fat *= inv;

        self.diet = self.diet.clamp(0.0, 1.0);
        self.adult_size = self.adult_size.clamp(0.60, 1.65);
        self.phero_channel = self.phero_channel.rem_euclid(1.0);

        self.physique = (0.35 * self.physique
            + 0.65 * ((self.w_armor + self.w_throat + 0.5 * self.w_fat) * 1.45).clamp(0.05, 0.95))
            .clamp(0.05, 0.95);
        let sum = self.physique + self.social + self.sense;
        if sum > 1.85 {
            let scale = 1.85 / sum;
            self.physique *= scale;
            self.social *= scale;
            self.sense *= scale;
        }
    }

    pub fn for_founder_species(species: usize, rng: &mut impl RngExt) -> Self {
        let (p, w, c, so, se, organs, diet, adult_size) = match species % 6 {
            // Armored Grazer / Mason / Wall
            0 => (
                0.78,
                0.16,
                0.16,
                0.52,
                0.35,
                [0.24, 0.12, 0.24, 0.12, 0.12, 0.16],
                0.12,
                1.18,
            ),
            // Social Herbivore / Farmer
            1 => (
                0.40,
                0.50,
                0.50,
                0.80,
                0.52,
                [0.28, 0.16, 0.08, 0.10, 0.22, 0.16],
                0.08,
                0.96,
            ),
            // Hive-Mind Omnivore
            2 => (
                0.35,
                0.84,
                0.84,
                0.84,
                0.55,
                [0.24, 0.16, 0.10, 0.14, 0.20, 0.16],
                0.32,
                1.00,
            ),
            // Swift Apex Carnivore / Hunter
            3 => (
                0.28,
                0.50,
                0.18,
                0.32,
                0.82,
                [0.18, 0.26, 0.08, 0.28, 0.10, 0.10],
                0.86,
                1.10,
            ),
            // Heavy Juggernaut / Scavenger-Omnivore
            4 => (
                0.68,
                0.84,
                0.84,
                0.45,
                0.62,
                [0.22, 0.12, 0.26, 0.18, 0.10, 0.12],
                0.52,
                1.24,
            ),
            // Fat-Storing Island Nomad Grazer
            _ => (
                0.22,
                0.16,
                0.50,
                0.65,
                0.82,
                [0.22, 0.20, 0.06, 0.08, 0.14, 0.30],
                0.14,
                0.88,
            ),
        };
        let phero_channel = PheromoneGrid::species_default_hue(species);
        let mut t = Self {
            physique: p + rng.random_range(-0.05..0.05),
            weapon: w + rng.random_range(-0.05..0.05),
            craft: c + rng.random_range(-0.05..0.05),
            social: so + rng.random_range(-0.05..0.05),
            sense: se + rng.random_range(-0.05..0.05),
            w_stomach: organs[0] + rng.random_range(-0.02..0.02),
            w_muscle: organs[1] + rng.random_range(-0.02..0.02),
            w_armor: organs[2] + rng.random_range(-0.02..0.02),
            w_throat: organs[3] + rng.random_range(-0.02..0.02),
            w_womb: organs[4] + rng.random_range(-0.02..0.02),
            w_fat: organs[5] + rng.random_range(-0.02..0.02),
            diet: diet + rng.random_range(-0.06..0.06),
            adult_size: adult_size + rng.random_range(-0.08..0.08),
            phero_channel,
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
                w_stomach: 0.5 * (a.w_stomach + mb.w_stomach),
                w_muscle: 0.5 * (a.w_muscle + mb.w_muscle),
                w_armor: 0.5 * (a.w_armor + mb.w_armor),
                w_throat: 0.5 * (a.w_throat + mb.w_throat),
                w_womb: 0.5 * (a.w_womb + mb.w_womb),
                w_fat: 0.5 * (a.w_fat + mb.w_fat),
                diet: 0.5 * (a.diet + mb.diet),
                adult_size: 0.5 * (a.adult_size + mb.adult_size),
                phero_channel: 0.5 * (a.phero_channel + mb.phero_channel),
            },
            None => *a,
        };
        t.physique += rng.random_range(-0.05..0.05);
        t.weapon += rng.random_range(-0.05..0.05);
        t.craft += rng.random_range(-0.05..0.05);
        t.social += rng.random_range(-0.05..0.05);
        t.sense += rng.random_range(-0.05..0.05);

        t.w_stomach += rng.random_range(-0.025..0.025);
        t.w_muscle += rng.random_range(-0.025..0.025);
        t.w_armor += rng.random_range(-0.025..0.025);
        t.w_throat += rng.random_range(-0.025..0.025);
        t.w_womb += rng.random_range(-0.025..0.025);
        t.w_fat += rng.random_range(-0.025..0.025);
        t.diet += rng.random_range(-0.04..0.04);
        t.adult_size += rng.random_range(-0.04..0.04);
        t.phero_channel += rng.random_range(-0.02..0.02);

        if speciated {
            for _ in 0..2 {
                let delta = rng.random_range(-0.18..0.18);
                match rng.random_range(0..9) {
                    0 => t.physique += delta,
                    1 => t.weapon += delta,
                    2 => t.craft += delta,
                    3 => t.social += delta,
                    4 => t.sense += delta,
                    5 => t.diet += delta * 1.4,
                    6 => t.adult_size += delta * 0.9,
                    7 => t.w_fat += delta * 0.5,
                    _ => t.w_throat += delta * 0.5,
                }
            }
            t.phero_channel += rng.random_range(-0.25..0.25);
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
    pub fn effective_scale(&self, maturity: f32) -> f32 {
        let m = maturity.clamp(0.20, 1.0);
        (0.45 + 0.55 * m) * self.adult_size
    }

    #[inline]
    pub fn body_mass(&self, maturity: f32, fat: f32) -> f32 {
        let s = self.effective_scale(maturity);
        (s * s) * (0.75 + 0.90 * self.w_armor + 0.45 * self.w_muscle) + fat * 0.40
    }

    #[inline]
    pub fn max_hp(&self, maturity: f32) -> f32 {
        let m = maturity.clamp(0.20, 1.0);
        (1.0 + 0.90 * self.w_armor + 0.45 * self.adult_size) * (0.55 + 0.45 * m)
    }

    #[inline]
    pub fn max_stomach(&self, maturity: f32) -> f32 {
        let s = self.effective_scale(maturity);
        (0.35 + 2.85 * self.w_stomach) * s
    }

    #[inline]
    pub fn digest_rate(&self, maturity: f32) -> f32 {
        let s = self.effective_scale(maturity);
        (0.10 + 0.68 * self.w_stomach) * (0.65 + 0.35 * s)
    }

    #[inline]
    pub fn max_fat(&self, maturity: f32) -> f32 {
        let s = self.effective_scale(maturity);
        (0.22 + 3.40 * self.w_fat) * s * s
    }

    #[inline]
    pub fn bite_rate_mul(&self) -> f32 {
        0.55 + 3.20 * self.w_throat
    }

    #[inline]
    pub fn grab_strength(&self, maturity: f32) -> f32 {
        let s = self.effective_scale(maturity);
        (0.45 + 3.40 * self.w_throat + 1.10 * self.w_muscle) * s
    }

    #[inline]
    pub fn hatch_maturity(&self) -> f32 {
        (0.24 + 0.62 * self.w_womb).clamp(0.22, 0.55)
    }

    #[inline]
    pub fn egg_incubation_secs(&self) -> f32 {
        (4.5 + 14.0 * self.w_womb).clamp(4.0, 13.5)
    }

    #[inline]
    pub fn repro_cooldown_secs(&self) -> f32 {
        (12.0 - 6.0 * self.w_womb).clamp(5.5, 12.0)
    }

    #[inline]
    pub fn plant_digest_efficiency(&self) -> f32 {
        1.24 * (1.0 - self.diet).powf(1.30) + 0.12
    }

    #[inline]
    pub fn meat_digest_efficiency(&self) -> f32 {
        2.25 * self.diet.powf(1.10) + 0.24
    }

    #[inline]
    pub fn diet_label(&self) -> &'static str {
        if self.diet < 0.34 {
            "Herbivore"
        } else if self.diet < 0.67 {
            "Omnivore"
        } else {
            "Carnivore"
        }
    }

    #[inline]
    pub fn sight_multiplier(&self) -> f32 {
        0.78 + 0.34 * self.sense
    }

    #[inline]
    pub fn thrust_multiplier(&self) -> f32 {
        ((0.46 + 2.35 * self.w_muscle) / (0.76 + 0.82 * self.w_armor + 0.38 * self.w_fat))
            .clamp(0.42, 1.70)
    }

    #[inline]
    pub fn armor_multiplier(&self, kin_nearby: u16) -> f32 {
        (1.0 - 0.55 * self.w_armor - 0.05 * (kin_nearby.min(3) as f32) * self.social)
            .clamp(0.32, 1.0)
    }

    #[inline]
    pub fn metabolic_multiplier(&self) -> f32 {
        0.86 + 0.14 * self.sense + 0.10 * self.social + 0.18 * self.w_muscle
    }

    #[inline]
    pub fn nectar_efficiency(&self) -> f32 {
        0.68 + 0.82 * self.physique
    }

    #[inline]
    pub fn meat_efficiency(&self) -> f32 {
        (0.65 * self.meat_digest_efficiency() + 0.35 * (0.65 + 0.95 * self.w_throat)).clamp(0.20, 2.0)
    }

    #[inline]
    pub fn distance(&self, other: &Self) -> f32 {
        let dp = (self.physique - other.physique).abs();
        let dw = (self.weapon - other.weapon).abs();
        let dc = (self.craft - other.craft).abs();
        let dso = (self.social - other.social).abs();
        let dse = (self.sense - other.sense).abs();
        let dd = (self.diet - other.diet).abs();
        let ds = (self.adult_size - other.adult_size).abs();
        let dwagg = (self.w_stomach - other.w_stomach).abs()
            + (self.w_muscle - other.w_muscle).abs()
            + (self.w_armor - other.w_armor).abs()
            + (self.w_throat - other.w_throat).abs()
            + (self.w_womb - other.w_womb).abs()
            + (self.w_fat - other.w_fat).abs();
        (dp + dw + dc + dso + dse + dd * 1.4 + ds * 0.7 + dwagg) / 8.5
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
    pub bite_slow_timer: f32,
}

#[derive(Component, Clone)]
pub struct Structure {
    pub kind: StructureKind,
    pub species: usize,
    pub owner_key: usize,
    pub acc: f32,
    pub phero_hue: f32,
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
    build_dual_ring_mesh(
        8,
        TAU / 16.0,
        ([0.0, 0.0], [0.96, 0.96, 0.98, 1.0]),
        (8.2, 8.2, [0.84, 0.86, 0.92, 0.98]),
        (13.5, 13.5, [0.44, 0.48, 0.56, 0.92]),
        None,
    )
}

fn build_star_mesh(
    points: usize,
    center_col: [f32; 4],
    outer: (f32, [f32; 4]),
    inner: (f32, [f32; 4]),
) -> Mesh {
    let mut positions = Vec::with_capacity(1 + points);
    let mut colors = Vec::with_capacity(1 + points);
    let mut indices = Vec::with_capacity(points * 3);
    positions.push([0.0, 0.0, 0.0]);
    colors.push(center_col);
    for i in 0..points {
        let a = (i as f32 / points as f32) * TAU;
        let (s, c) = a.sin_cos();
        let (rad, col) = if i % 2 == 0 { outer } else { inner };
        positions.push([c * rad, s * rad, 0.0]);
        colors.push(col);
    }
    for i in 0..points {
        let next = (i + 1) % points;
        indices.extend_from_slice(&[0, 1 + i as u32, 1 + next as u32]);
    }
    build_colored_2d_mesh(positions, colors, indices)
}

pub fn build_farm_mesh() -> Mesh {
    build_star_mesh(
        12,
        [0.75, 0.96, 0.80, 0.65],
        (18.0, [0.95, 1.0, 0.96, 0.86]),
        (11.2, [0.52, 0.84, 0.62, 0.50]),
    )
}

pub fn build_hive_mesh() -> Mesh {
    build_star_mesh(
        8,
        [1.0, 1.0, 1.0, 0.98],
        (20.0, [0.92, 0.96, 1.0, 0.85]),
        (9.0, [0.65, 0.80, 0.95, 0.45]),
    )
}

pub fn build_egg_mesh() -> Mesh {
    build_dual_ring_mesh(
        12,
        0.0,
        ([0.0, -0.4], [1.0, 0.97, 0.88, 1.0]),
        (3.4, 4.6, [0.99, 0.95, 0.82, 0.96]),
        (5.4, 7.2, [0.88, 0.92, 0.98, 0.72]),
        Some((0.16, 0.08, 0.18, 0.06)),
    )
}

pub fn spawn_structure(
    commands: &mut Commands,
    handlers: &Handlers,
    kind: StructureKind,
    species: usize,
    owner_key: usize,
    phero_hue: f32,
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

    let mut ec = commands.spawn((
        WorldEntity,
        Structure {
            kind,
            species,
            owner_key,
            acc: 0.0,
            phero_hue,
        },
        Hp(kind.max_hp()),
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
fn apply_ability_hit(
    attacker_hp_was: bool,
    rival_hp: &mut f32,
    raw_dmg: f32,
    victim_pos: Vec2,
    half: f32,
    attacker_brain: &mut Brain,
    attacker_key: usize,
    stats: &mut WorldStats,
    neat: &mut Neat,
    phero: &mut PheromoneGrid,
) -> f32 {
    let dmg = raw_dmg.min(rival_hp.max(0.0));
    if dmg <= 0.0 {
        return 0.0;
    }
    *rival_hp -= dmg;
    if attacker_hp_was && *rival_hp <= 0.0 {
        attacker_brain.kills += 1;
        stats.predation_kills += 1;
    }
    phero.deposit(victim_pos, half, [1.0, 0.1, 0.1], dmg * 1.4);
    attacker_brain.damage_dealt += dmg;
    attacker_brain.coop_bonus += dmg * 0.25;
    if let Some(a) = neat.0.agents.get_mut(&attacker_key) {
        a.fitness += dmg * 0.50;
    }
    dmg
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
    mut phero: ResMut<PheromoneGrid>,
    obstacles: Query<
        (&Transform, &Obstacle),
        (Without<Sectarian>, Without<Structure>, Without<Food>, Without<Egg>),
    >,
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
            &mut Body,
        ),
        (With<Sectarian>, Without<Food>, Without<Structure>, Without<Egg>),
    >,
) {
    if grid.dims == 0 {
        return;
    }
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    let atk = params.attack_power;
    let half = params.world_half_size;
    let obs: Vec<(Vec2, f32)> = obstacles
        .iter()
        .map(|(t, o)| (t.translation.truncate(), o.radius))
        .collect();
    let mut cur_structs = grid.structs.items.len();
    let mut new_struct_positions: Vec<Vec2> = Vec::new();

    for si in 0..grid.sects.items.len() {
        let (parent_e, ppos, psp) = grid.sects.items[si];
        let mut trigger_ability: Option<(WeaponKind, Vec2, Vec2, f32, f32)> = None;
        let mut trigger_build: Option<(StructureKind, Vec2, usize, f32)> = None;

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
            _,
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
                trigger_ability = Some((
                    wk,
                    tf.translation.truncate(),
                    fwd,
                    traits.physique,
                    traits.diet,
                ));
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
                let bpos = wrap_pos(raw_pos, half);

                let mut blocked = new_struct_positions
                    .iter()
                    .any(|p| torus_dist_sq(*p, bpos, half) < 38.0 * 38.0)
                    || obs
                        .iter()
                        .any(|&(op, orad)| torus_dist_sq(op, bpos, half) < (orad + 22.0).powi(2));

                if !blocked {
                    let check_r = 40.0f32;
                    grid.for_each_cell_in_radius(bpos, check_r, |cell| {
                        if blocked {
                            return;
                        }
                        for &(_, spos, _, _) in grid.structs.cell_iter(cell) {
                            if torus_dist_sq(spos, bpos, half) < 38.0 * 38.0 {
                                blocked = true;
                                return;
                            }
                        }
                        if sk == StructureKind::Wall {
                            for &(_, opos, _) in grid.sects.cell_iter(cell) {
                                if torus_dist_sq(opos, bpos, half) < 20.0 * 20.0 {
                                    blocked = true;
                                    return;
                                }
                            }
                        }
                    });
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
                    trigger_build = Some((sk, bpos, sp.0, traits.phero_channel));
                }
            }
        }

        if let Some((sk, bpos, species, phero_hue)) = trigger_build {
            let owner_key = sectarii
                .get(parent_e)
                .map(|r| r.5.key)
                .unwrap_or(0);
            spawn_structure(
                &mut commands,
                &handlers,
                sk,
                species,
                owner_key,
                phero_hue,
                bpos,
            );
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

        if let Some((wk, apos, fwd, atk_physique, atk_diet)) = trigger_ability {
            let diet_mul = 0.78 + 0.55 * atk_diet;
            let range = match wk {
                WeaponKind::MandibleLunge => 30.0f32,
                WeaponKind::VenomStrike => 38.0f32,
                WeaponKind::ShockPulse => 64.0f32,
            };
            let range_sq = range * range;
            let mut targets: Vec<(Entity, f32, Vec2)> = Vec::new();
            grid.for_each_cell_in_radius(apos, range, |cell| {
                for &(other_e, opos, osp) in grid.sects.cell_iter(cell) {
                    if other_e == parent_e || osp == psp {
                        continue;
                    }
                    let delta = torus_delta(apos, opos, half);
                    let d_sq = delta.length_squared();
                    if d_sq <= range_sq && d_sq > 0.0001 {
                        let dir = delta / d_sq.sqrt();
                        let min_dot = if wk == WeaponKind::ShockPulse { 0.25 } else { 0.1 };
                        if fwd.dot(dir) > min_dot {
                            targets.push((other_e, d_sq, dir));
                        }
                    }
                }
            });
            targets.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            match wk {
                WeaponKind::MandibleLunge => {
                    effects.push(apos + fwd * 14.0, 24.0, Color::srgb(1.0, 0.56, 0.18), 0.26);
                    if let Some((re, _, _)) = targets.first().copied()
                        && let Ok([mut attacker, mut rival]) =
                            sectarii.get_many_mut([parent_e, re])
                    {
                        let raw = (0.34 + 0.18 * atk_physique) * diet_mul * atk;
                        let was_alive = rival.1.0 > 0.0;
                        let victim_pos = rival.0.translation.truncate();
                        let atk_key = attacker.5.key;
                        let dmg = apply_ability_hit(
                            was_alive,
                            &mut rival.1.0,
                            raw,
                            victim_pos,
                            half,
                            &mut attacker.5,
                            atk_key,
                            &mut stats,
                            &mut neat,
                            &mut phero,
                        );
                        if dmg > 0.0 {
                            let max_st = attacker.7.max_stomach(attacker.9.maturity);
                            attacker.9.ingest(dmg * 0.80, 1.0, max_st);
                            attacker.9.grabbed = Some(re);
                            rival.8.bite_slow_timer = 0.45;
                        }
                    }
                }
                WeaponKind::VenomStrike => {
                    effects.push(apos + fwd * 18.0, 30.0, Color::srgb(0.32, 0.95, 0.36), 0.32);
                    if let Some((re, _, _)) = targets.first().copied()
                        && let Ok([mut attacker, mut rival]) =
                            sectarii.get_many_mut([parent_e, re])
                    {
                        let was_alive = rival.1.0 > 0.0;
                        let victim_pos = rival.0.translation.truncate();
                        let atk_key = attacker.5.key;
                        apply_ability_hit(
                            was_alive,
                            &mut rival.1.0,
                            0.16 * diet_mul * atk,
                            victim_pos,
                            half,
                            &mut attacker.5,
                            atk_key,
                            &mut stats,
                            &mut neat,
                            &mut phero,
                        );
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
                            let was_alive = rival.1.0 > 0.0;
                            let victim_pos = rival.0.translation.truncate();
                            let atk_key = attacker.5.key;
                            apply_ability_hit(
                                was_alive,
                                &mut rival.1.0,
                                0.24 * diet_mul * atk,
                                victim_pos,
                                half,
                                &mut attacker.5,
                                atk_key,
                                &mut stats,
                                &mut neat,
                                &mut phero,
                            );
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
    mut phero: ResMut<PheromoneGrid>,
    foods_q: Query<&Food, (With<Food>, Without<Structure>, Without<Sectarian>, Without<Egg>)>,
    mut structs: Query<
        (Entity, &mut Hp, &mut Transform, &mut Structure),
        (With<Structure>, Without<Sectarian>, Without<Food>, Without<Egg>),
    >,
    mut sectarii: Query<
        (&mut Hp, &mut Satiety, &mut Stamina, &Traits, &Body),
        (With<Sectarian>, Without<Structure>, Without<Food>, Without<Egg>),
    >,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }

    let mut cur_food = foods_q.iter().len();
    let half = params.world_half_size;
    let mut rng = rand::rng();

    for (e, mut hp, mut tr, mut st) in &mut structs {
        let pos = tr.translation.truncate();
        let mineral = if st.kind == StructureKind::Wall {
            world_map.mineral_at(pos)
        } else {
            0.0
        };
        let decay = st.kind.decay_rate(mineral);
        let max_hp = st.kind.max_hp();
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

        match st.kind {
            StructureKind::Wall => {
                if mineral > 0.42 {
                    let sat =
                        (1.0 - cur_food as f32 / params.max_food.max(1) as f32).clamp(0.25, 1.0);
                    st.acc += dt * (0.010 + 0.042 * mineral * mineral) * sat;
                    if st.acc >= 1.0 {
                        st.acc -= 1.0;
                        if cur_food < params.max_food {
                            let angle = rng.random_range(0.0..TAU);
                            let rad = rng.random_range(16.0..32.0);
                            let fpos =
                                wrap_pos(pos + Vec2::new(angle.cos(), angle.sin()) * rad, half);
                            spawn_food(
                                &mut commands,
                                &handlers,
                                fpos,
                                rng.random_range(1.30..1.75),
                                FoodKind::Nectar,
                            );
                            cur_food += 1;
                            if let Some(a) = neat.0.agents.get_mut(&st.owner_key) {
                                a.fitness += 0.28;
                            }
                        }
                    }
                }
                if grid.dims > 0 {
                    let r = 78.0f32;
                    let r2 = r * r;
                    grid.for_each_cell_in_radius(pos, r, |cell| {
                        for &(se, spos, ssp) in grid.sects.cell_iter(cell) {
                            if ssp == st.species
                                && torus_dist_sq(spos, pos, half) <= r2
                                && let Ok((_, _, mut sst, _, _)) = sectarii.get_mut(se)
                            {
                                sst.0 = (sst.0 + 0.14 * dt).min(2.0);
                            }
                        }
                    });
                }
            }
            StructureKind::Farm => {
                let fert = world_map.fertility_at(pos, params.noise_patchiness);
                let sat =
                    (1.0 - cur_food as f32 / params.max_food.max(1) as f32).clamp(0.25, 1.0);
                st.acc += dt * (0.040 + 0.046 * fert) * sat;
                if st.acc >= 1.0 {
                    st.acc -= 1.0;
                    if cur_food < params.max_food {
                        let angle = rng.random_range(0.0..TAU);
                        let rad = rng.random_range(10.0..26.0);
                        let fpos = wrap_pos(pos + Vec2::new(angle.cos(), angle.sin()) * rad, half);
                        let (kind, fhp) = if rng.random_bool(0.28) {
                            (FoodKind::Nectar, rng.random_range(1.20..1.60))
                        } else {
                            (FoodKind::Flora, rng.random_range(0.75..1.10))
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
                phero.deposit(
                    pos,
                    half,
                    PheromoneGrid::channel_rgb(st.phero_hue),
                    0.28 * dt,
                );
                if grid.dims == 0 {
                    continue;
                }
                let r = 115.0f32;
                let r2 = r * r;
                let mut kin_near: Vec<Entity> = Vec::new();
                grid.for_each_cell_in_radius(pos, r, |cell| {
                    for &(se, spos, ssp) in grid.sects.cell_iter(cell) {
                        if ssp == st.species && torus_dist_sq(spos, pos, half) <= r2 {
                            kin_near.push(se);
                        }
                    }
                });
                if !kin_near.is_empty() {
                    let aura_scale = 4.0 / (4.0 + kin_near.len() as f32);
                    let granary_thresh = (params.reproduction_threshold + 0.06).min(1.90);
                    for se in kin_near {
                        if let Ok((mut shp, mut ssat, mut sst, str_traits, str_body)) =
                            sectarii.get_mut(se)
                        {
                            // Clan Granary: well-fed members deposit surplus; hungry members withdraw at 92% efficiency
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
                                    ssat.0 = (ssat.0 + draw * 0.92).min(2.0);
                                }
                            }
                            // Thermodynamics: tissue regeneration requires reserves and scales down with crowding
                            if ssat.0 > 0.18 {
                                let max_hp = str_traits.max_hp(str_body.maturity);
                                shp.0 = (shp.0 + 0.09 * aura_scale * dt).min(max_hp);
                                sst.0 = (sst.0 + 0.24 * aura_scale * dt).min(2.0);
                            }
                        }
                    }
                    if let Some(a) = neat.0.agents.get_mut(&st.owner_key) {
                        a.fitness += 0.08 * dt;
                    }
                }
            }
        }
    }
}

pub fn venom_tick_system(
    time: Res<Time>,
    mut sectarii: Query<
        (&mut AbilityState, &mut Hp, &mut Stamina, &mut LinearVelocity),
        (With<Sectarian>, Without<Food>, Without<Structure>),
    >,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    let slow = (1.0 - 1.8 * dt).clamp(0.75, 1.0);
    let bite_slow = (1.0 - 3.2 * dt).clamp(0.72, 1.0);
    sectarii
        .par_iter_mut()
        .for_each(|(mut abil, mut hp, mut stamina, mut lv)| {
            if abil.venom_timer > 0.0 {
                abil.venom_timer = (abil.venom_timer - dt).max(0.0);
                hp.0 -= abil.venom_dps * dt;
                stamina.0 = (stamina.0 - abil.venom_dps * 0.8 * dt).max(0.0);
                lv.0 *= slow;
            }
            if abil.bite_slow_timer > 0.0 {
                abil.bite_slow_timer = (abil.bite_slow_timer - dt).max(0.0);
                lv.0 *= bite_slow;
            }
        });
}

pub fn tick_visual_effects_system(time: Res<Time>, mut effects: ResMut<VisualEffects>) {
    let dt = time.delta_secs() * 0.5;
    if dt <= 0.0 {
        return;
    }
    effects.0.retain_mut(|p| {
        p.ttl -= dt;
        let t = (1.0 - (p.ttl / p.max_ttl).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        p.radius = 6.0 + (p.max_radius - 6.0) * t;
        p.ttl > 0.0
    });
}

pub fn draw_effects_gizmos(
    mut gizmos: Gizmos,
    effects: Res<VisualEffects>,
    sectarii: Query<(&Transform, &AbilityState), With<Sectarian>>,
) {
    for p in &effects.0 {
        let alpha = (p.ttl / p.max_ttl).clamp(0.0, 1.0) * 0.85;
        gizmos.circle_2d(p.pos, p.radius, p.color.with_alpha(alpha));
    }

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
