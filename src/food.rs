use bevy::prelude::*;
use rand::{Rng, RngExt};

use crate::{
    AppState, Handlers, Hp, SimParams, WorldEntity, sim_active,
    world::{Obstacle, WorldEnvReady, WorldMap, torus_dist_sq, wrap_pos},
};

pub struct FoodPlugin;

#[derive(Resource, Default)]
struct FoodRegrowAcc(f32);

impl Plugin for FoodPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FoodRegrowAcc>()
            .add_systems(OnEnter(AppState::Running), setup_food.after(WorldEnvReady))
            .add_systems(
                FixedUpdate,
                (regrow_system, carrion_decay_system)
                    .before(crate::sectarii::SectariiSimSet)
                    .run_if(in_state(AppState::Running))
                    .run_if(sim_active),
            );
    }
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
pub enum FoodKind {
    Flora,
    Nectar,
    Carrion,
}

impl FoodKind {
    /// Sensory trophic cue fed to NN input 10 (`-1.0` = Flora, `0.0` = Nectar, `+0.75` = rival Egg, `+1.0` = Carrion).
    #[inline]
    pub fn morph_cue(self) -> f32 {
        match self {
            FoodKind::Flora => -1.0,
            FoodKind::Nectar => 0.0,
            FoodKind::Carrion => 1.0,
        }
    }

    #[inline]
    pub fn max_hp(self) -> f32 {
        match self {
            FoodKind::Flora => 1.2,
            FoodKind::Nectar => 2.0,
            FoodKind::Carrion => 1.6,
        }
    }

    #[inline]
    pub fn visual_scale(hp: f32) -> f32 {
        (0.65 + 0.55 * hp).clamp(0.5, 1.6)
    }
}

#[derive(Component, Clone)]
pub struct Food;

fn pick_noise_position(
    rng: &mut impl Rng,
    world_map: &WorldMap,
    half_size: f32,
    patchiness: f32,
    kind: FoodKind,
    obstacles: &[(Vec2, f32)],
) -> Vec2 {
    let mut best_pos = Vec2::new(
        rng.random_range(-half_size..half_size),
        rng.random_range(-half_size..half_size),
    );
    let mut best_score = -1.0f32;

    for _ in 0..12 {
        let cand = Vec2::new(
            rng.random_range(-half_size..half_size),
            rng.random_range(-half_size..half_size),
        );
        if obstacles
            .iter()
            .any(|&(op, orad)| torus_dist_sq(cand, op, half_size) < (orad + 18.0).powi(2))
        {
            continue;
        }
        let jitter = rng.random_range(0.0..0.07);
        let score = match kind {
            FoodKind::Flora => {
                let f = world_map.fertility_at(cand, patchiness);
                if f < 0.06 { f * 0.1 } else { f + jitter }
            }
            FoodKind::Nectar => {
                let m = world_map.mineral_at(cand);
                if m < 0.12 {
                    m * 0.1
                } else {
                    m.powi(2) * 1.2 + jitter * 0.5
                }
            }
            FoodKind::Carrion => 1.0,
        };
        if score > best_score {
            best_score = score;
            best_pos = cand;
        }
    }
    best_pos
}

fn setup_food(
    mut commands: Commands,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    handlers: Res<Handlers>,
    obstacles: Query<(&Transform, &Obstacle)>,
) {
    let obs: Vec<(Vec2, f32)> = obstacles
        .iter()
        .map(|(t, o)| (t.translation.truncate(), o.radius))
        .collect();
    let mut rng = rand::rng();
    let initial = (params.max_food * 3 / 4).max(100);

    for i in 0..initial {
        let kind = if i % 5 == 0 {
            FoodKind::Nectar
        } else {
            FoodKind::Flora
        };
        let pos = pick_noise_position(
            &mut rng,
            &world_map,
            params.world_half_size,
            params.noise_patchiness,
            kind,
            &obs,
        );
        let hp = match kind {
            FoodKind::Flora => rng.random_range(0.65..1.05),
            FoodKind::Nectar => rng.random_range(1.25..1.75),
            FoodKind::Carrion => 1.1,
        };
        spawn_food(&mut commands, &handlers, pos, hp, kind);
    }
}

fn regrow_system(
    mut commands: Commands,
    time: Res<Time>,
    params: Res<SimParams>,
    mut acc: ResMut<FoodRegrowAcc>,
    world_map: Res<WorldMap>,
    handlers: Res<Handlers>,
    entities: Query<&Food>,
    obstacles: Query<(&Transform, &Obstacle)>,
) {
    let current = entities.iter().len();
    if current >= params.max_food {
        acc.0 = 0.0;
        return;
    }

    let dt = time.delta_secs();
    acc.0 += dt * (params.food_spawn_per_tick as f32) * 2.15;
    let want = acc.0.floor() as usize;
    if want == 0 {
        return;
    }
    acc.0 -= want as f32;

    let obs: Vec<(Vec2, f32)> = obstacles
        .iter()
        .map(|(t, o)| (t.translation.truncate(), o.radius))
        .collect();
    let count = want.min(params.max_food - current).min(32);
    let mut rng = rand::rng();

    for _ in 0..count {
        let kind = if rng.random_bool(0.22) {
            FoodKind::Nectar
        } else {
            FoodKind::Flora
        };
        let pos = pick_noise_position(
            &mut rng,
            &world_map,
            params.world_half_size,
            params.noise_patchiness,
            kind,
            &obs,
        );
        let hp = match kind {
            FoodKind::Flora => rng.random_range(0.65..1.05),
            FoodKind::Nectar => rng.random_range(1.25..1.75),
            FoodKind::Carrion => 1.1,
        };
        spawn_food(&mut commands, &handlers, pos, hp, kind);
    }
}

fn carrion_decay_system(
    time: Res<Time>,
    mut foods: Query<
        (&mut Hp, &FoodKind),
        (
            With<Food>,
            Without<crate::faction::Structure>,
            Without<crate::sectarii::Sectarian>,
        ),
    >,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    foods.par_iter_mut().for_each(|(mut hp, kind)| {
        if *kind == FoodKind::Carrion {
            hp.0 -= dt * 0.015;
        }
    });
}

pub fn spawn_carrion(
    commands: &mut Commands,
    handlers: &Handlers,
    pos: Vec2,
    biomass_energy: f32,
    world_half_size: f32,
) {
    let mut rng = rand::rng();
    if biomass_energy > 1.30 {
        let chunk = (biomass_energy * 0.5).clamp(0.22, 1.55);
        for _ in 0..2 {
            let offset = Vec2::new(rng.random_range(-16.0..16.0), rng.random_range(-16.0..16.0));
            spawn_food(
                commands,
                handlers,
                wrap_pos(pos + offset, world_half_size),
                chunk,
                FoodKind::Carrion,
            );
        }
    } else {
        let offset = Vec2::new(rng.random_range(-14.0..14.0), rng.random_range(-14.0..14.0));
        let hp = biomass_energy.clamp(0.20, 1.55);
        spawn_food(
            commands,
            handlers,
            wrap_pos(pos + offset, world_half_size),
            hp,
            FoodKind::Carrion,
        );
    }
}

pub fn spawn_food(
    commands: &mut Commands,
    handlers: &Handlers,
    pos: Vec2,
    hp: f32,
    kind: FoodKind,
) {
    let mat = match kind {
        FoodKind::Flora => handlers.mat_flora.clone().unwrap(),
        FoodKind::Nectar => handlers.mat_nectar.clone().unwrap(),
        FoodKind::Carrion => handlers.mat_carrion.clone().unwrap(),
    };

    let s = FoodKind::visual_scale(hp);
    commands.spawn((
        WorldEntity,
        Food,
        kind,
        Hp(hp),
        Mesh2d(handlers.mesh_food.clone().unwrap()),
        MeshMaterial2d(mat),
        Transform::from_xyz(pos.x, pos.y, -1.0).with_scale(Vec3::splat(s)),
    ));
}
