use bevy::prelude::*;
use rand::{Rng, RngExt};

use crate::{
    AppState, Handlers, Hp, SimParams, WorldEntity, sim_active,
    world::{Obstacle, WorldEnvReady, WorldMap},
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
    SporeB,
    Nectar,
    Carrion,
}

impl FoodKind {
    /// Sensory morph cue fed to NN input 10 (`-1.0` = Emerald Flora, `+1.0` = Violet SporeB, `0.0` = safe Nectar/Carrion).
    #[inline]
    pub fn morph_cue(self) -> f32 {
        match self {
            FoodKind::Flora => -1.0,
            FoodKind::SporeB => 1.0,
            FoodKind::Nectar | FoodKind::Carrion => 0.0,
        }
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
    let bound = half_size - 80.0;
    let mut best_pos = Vec2::new(
        rng.random_range(-bound..bound),
        rng.random_range(-bound..bound),
    );
    let mut best_score = -1.0f32;

    for _ in 0..4 {
        let cand = Vec2::new(
            rng.random_range(-bound..bound),
            rng.random_range(-bound..bound),
        );
        if obstacles.iter().any(|&(op, orad)| cand.distance(op) < orad + 18.0) {
            continue;
        }
        let jitter = rng.random_range(0.0..0.32);
        let score = match kind {
            FoodKind::Flora | FoodKind::SporeB => world_map.fertility_at(cand, patchiness) + jitter,
            FoodKind::Nectar => world_map.mineral_at(cand).powi(2) + jitter * 0.5,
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
        let kind = if i % 7 == 0 {
            FoodKind::Nectar
        } else if i % 2 == 0 {
            FoodKind::Flora
        } else {
            FoodKind::SporeB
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
            FoodKind::Flora | FoodKind::SporeB => rng.random_range(0.65..1.05),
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

    let dt = time.delta_secs() * params.sim_speed;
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
        let kind = if rng.random_bool(0.16) {
            FoodKind::Nectar
        } else if rng.random_bool(0.5) {
            FoodKind::Flora
        } else {
            FoodKind::SporeB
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
            FoodKind::Flora | FoodKind::SporeB => rng.random_range(0.65..1.05),
            FoodKind::Nectar => rng.random_range(1.25..1.75),
            FoodKind::Carrion => 1.1,
        };
        spawn_food(&mut commands, &handlers, pos, hp, kind);
    }
}

fn carrion_decay_system(
    time: Res<Time>,
    params: Res<SimParams>,
    mut foods: Query<
        (&mut Hp, &FoodKind),
        (
            With<Food>,
            Without<crate::faction::Structure>,
            Without<crate::sectarii::Sectarian>,
        ),
    >,
) {
    let dt = time.delta_secs() * params.sim_speed;
    if dt <= 0.0 {
        return;
    }
    foods.par_iter_mut().for_each(|(mut hp, kind)| {
        if *kind == FoodKind::Carrion {
            hp.0 -= dt * 0.035;
        }
    });
}

pub fn spawn_carrion(
    commands: &mut Commands,
    handlers: &Handlers,
    pos: Vec2,
    victim_satiety: f32,
) {
    let mut rng = rand::rng();
    let offset = Vec2::new(rng.random_range(-14.0..14.0), rng.random_range(-14.0..14.0));
    let hp = (0.18 + victim_satiety.clamp(0.0, 2.0) * 0.35).clamp(0.18, 0.60);
    spawn_food(commands, handlers, pos + offset, hp, FoodKind::Carrion);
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
        FoodKind::SporeB => handlers.mat_spore_b.clone().unwrap(),
        FoodKind::Nectar => handlers.mat_nectar.clone().unwrap(),
        FoodKind::Carrion => handlers.mat_carrion.clone().unwrap(),
    };

    let s = (0.65 + 0.55 * hp).clamp(0.5, 1.6);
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
