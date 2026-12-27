use std::collections::HashMap;

use avian2d::prelude::*;
use bevy::{prelude::*, window::WindowResolution};
use bevy_egui::{EguiPlugin, EguiStartupSet};
use serde::{Deserialize, Serialize};

mod camera;
use camera::{CameraController, CameraPlugin, MainCamera};
mod faction;
mod food;
use food::{Food, FoodKind, FoodPlugin, spawn_carrion};
mod pheromone;
use pheromone::PheromoneGrid;
mod save;
use save::{LaunchConfig, SaveVault};
mod sectarii;
use sectarii::{Age, Brain, Neat, Sectarian, SectariiPlugin};
mod ui;
use ui::UiPlugin;
mod world;
use world::{WorldMap, WorldPlugin};

#[derive(States, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppState {
    #[default]
    StartMenu,
    Running,
}

#[derive(PhysicsLayer, Clone, Copy, Debug, Default)]
pub enum GameLayer {
    #[default]
    Default,
    Sectarii,
    Obstacles,
}

/// Marker component for all world entities so returning to StartMenu or loading cleans them cleanly.
#[derive(Component)]
pub struct WorldEntity;

fn default_max_population() -> usize {
    900
}

fn default_true() -> bool {
    true
}

fn default_max_structures() -> usize {
    180
}

fn default_schism_threshold() -> f32 {
    2.65
}

fn default_island_separation() -> f32 {
    0.55
}

pub const SIM_STEP_HZ: f64 = 45.0;
pub const PHYSICS_RELATIVE_SPEED: f32 = 1.5;
const MAX_REALTIME_STEPS_PER_FRAME: u32 = 64;

#[derive(Resource, Clone, Serialize, Deserialize)]
pub struct SimParams {
    pub world_seed: u32,
    pub world_half_size: f32,
    pub sim_speed: f32,
    #[serde(default = "default_true")]
    pub static_frame_time: bool,
    #[serde(default)]
    pub paused: bool,
    pub max_food: usize,
    pub food_spawn_per_tick: usize,
    pub noise_patchiness: f32,
    #[serde(default = "default_island_separation")]
    pub island_separation: f32,
    pub obstacle_count: usize,
    pub initial_population: usize,
    pub min_population: usize,
    #[serde(default = "default_max_population")]
    pub max_population: usize,
    pub target_factions: usize,
    pub metabolism: f32,
    pub attack_power: f32,
    pub kin_sharing: bool,
    pub carrion_drops: bool,
    #[serde(default = "default_true")]
    pub structures_enabled: bool,
    #[serde(default = "default_max_structures")]
    pub max_structures: usize,
    pub local_mating_radius: f32,
    pub reproduction_threshold: f32,
    #[serde(default = "default_schism_threshold")]
    pub schism_threshold: f32,
    pub plasticity: bool,
    #[serde(default = "default_true")]
    pub auto_prune: bool,
    pub pruning: bool,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_seed: 420,
            world_half_size: 10400.0,
            sim_speed: 1.0,
            static_frame_time: true,
            paused: false,
            max_food: 3000,
            food_spawn_per_tick: 6,
            noise_patchiness: 1.2,
            island_separation: default_island_separation(),
            obstacle_count: 56,
            initial_population: 360,
            min_population: 80,
            max_population: default_max_population(),
            target_factions: 8,
            metabolism: 1.0,
            attack_power: 1.0,
            kin_sharing: true,
            carrion_drops: true,
            structures_enabled: true,
            max_structures: default_max_structures(),
            local_mating_radius: 340.0,
            reproduction_threshold: 1.38,
            schism_threshold: default_schism_threshold(),
            plasticity: true,
            auto_prune: true,
            pruning: false,
        }
    }
}

fn parse_env_bool(key: &str) -> Option<bool> {
    std::env::var(key)
        .ok()
        .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        })
}

impl SimParams {
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Ok(v) = std::env::var("SECTARII_SEED")
            && let Ok(n) = v.trim().parse::<u32>()
        {
            p.world_seed = n;
        }
        if let Ok(v) = std::env::var("SECTARII_WORLD_HALF_SIZE")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.world_half_size = n.clamp(1500.0, 30000.0);
        }
        if let Ok(v) = std::env::var("SECTARII_SPEED")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.sim_speed = n.clamp(0.0, 1024.0);
        }
        if let Ok(v) = std::env::var("SECTARII_MAX_FOOD")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.max_food = n.clamp(100, 20000);
        }
        if let Ok(v) = std::env::var("SECTARII_FOOD_REGROWTH")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.food_spawn_per_tick = n.clamp(1, 100);
        }
        if let Ok(v) = std::env::var("SECTARII_PATCHINESS")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.noise_patchiness = n.clamp(0.1, 3.0);
        }
        if let Ok(v) = std::env::var("SECTARII_ISLAND_SEPARATION")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.island_separation = n.clamp(0.0, 0.85);
        }
        if let Ok(v) = std::env::var("SECTARII_OBSTACLES")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.obstacle_count = n.clamp(0, 200);
        }
        if let Ok(v) = std::env::var("SECTARII_INITIAL_POP")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.initial_population = n.clamp(16, 5000);
        }
        if let Ok(v) = std::env::var("SECTARII_MIN_POP")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.min_population = n.clamp(0, 2000);
        }
        if let Ok(v) = std::env::var("SECTARII_MAX_POP")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.max_population = n.clamp(50, 5000);
        }
        if let Ok(v) = std::env::var("SECTARII_FACTIONS")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.target_factions = n.clamp(1, 50);
        }
        if let Ok(v) = std::env::var("SECTARII_METABOLISM")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.metabolism = n.clamp(0.1, 5.0);
        }
        if let Ok(v) = std::env::var("SECTARII_ATTACK")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.attack_power = n.clamp(0.0, 5.0);
        }
        if let Ok(v) = std::env::var("SECTARII_REPRO_THRESHOLD")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.reproduction_threshold = n.clamp(1.05, 2.0);
        }
        if let Ok(v) = std::env::var("SECTARII_SCHISM_THRESHOLD")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.schism_threshold = n.clamp(1.0, 6.0);
        }
        if let Some(b) = parse_env_bool("SECTARII_PLASTICITY") {
            p.plasticity = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_AUTO_PRUNE") {
            p.auto_prune = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_KIN_SHARING") {
            p.kin_sharing = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_CARRION") {
            p.carrion_drops = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_STATIC_FRAME_TIME") {
            p.static_frame_time = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_PAUSED") {
            p.paused = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_STRUCTURES") {
            p.structures_enabled = b;
        }
        if let Ok(v) = std::env::var("SECTARII_MAX_STRUCTURES")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            p.max_structures = n.clamp(0, 1000);
        }
        p
    }
}

#[derive(Resource, Default)]
pub struct WorldStats {
    pub births: usize,
    pub eggs_laid: usize,
    pub deaths: usize,
    pub predation_kills: usize,
    pub kin_shares: usize,
    pub structures_built: usize,
    pub ability_uses: usize,
    pub schisms: usize,
    pub elapsed_sim: f32,
    pub sim_steps: u64,
}

#[derive(Resource)]
pub struct SimStepMetrics {
    pub steps_last_frame: u32,
    pub step_once: bool,
    pub stepping_active: bool,
    pub was_static_mode: bool,
}

impl Default for SimStepMetrics {
    fn default() -> Self {
        Self {
            steps_last_frame: 0,
            step_once: false,
            stepping_active: false,
            was_static_mode: true,
        }
    }
}

#[derive(Component, Clone)]
pub struct Hp(pub f32);

#[derive(Component, Clone)]
pub struct Satiety(pub f32);

#[derive(Component, Clone)]
pub struct Stamina(pub f32);

#[derive(Resource, Default)]
pub struct Handlers {
    pub mesh_sectarian: Option<Handle<Mesh>>,
    pub material_sectarii: HashMap<usize, Handle<ColorMaterial>>,
    pub mat_struct_sectarii: HashMap<usize, Handle<ColorMaterial>>,
    pub color_sectarii: HashMap<usize, [u8; 3]>,
    pub mesh_food: Option<Handle<Mesh>>,
    pub mesh_wall: Option<Handle<Mesh>>,
    pub mesh_farm: Option<Handle<Mesh>>,
    pub mesh_hive: Option<Handle<Mesh>>,
    pub mesh_egg: Option<Handle<Mesh>>,
    pub mat_flora: Option<Handle<ColorMaterial>>,
    pub mat_nectar: Option<Handle<ColorMaterial>>,
    pub mat_carrion: Option<Handle<ColorMaterial>>,
}

impl SimParams {
    pub fn is_active(&self) -> bool {
        !self.paused && self.sim_speed > 0.001
    }
}

pub fn sim_active(params: Res<SimParams>, metrics: Option<Res<SimStepMetrics>>) -> bool {
    params.is_active() || metrics.is_some_and(|m| m.stepping_active)
}

fn toggle_pause_input_system(
    guard: Res<camera::UiInputGuard>,
    keys: Res<ButtonInput<KeyCode>>,
    mut params: ResMut<SimParams>,
    mut metrics: ResMut<SimStepMetrics>,
) {
    if guard.keyboard_over_ui {
        return;
    }
    if keys.just_pressed(KeyCode::Space) || keys.just_pressed(KeyCode::KeyP) {
        params.paused = !params.paused;
        if !params.paused && params.sim_speed <= 0.001 {
            params.sim_speed = 1.0;
        }
    } else if params.paused && keys.just_pressed(KeyCode::Period) {
        metrics.step_once = true;
    }
}

fn setup_camera_prestartup(mut commands: Commands) {
    commands.spawn((
        Camera2d,
        Projection::Orthographic(OrthographicProjection {
            scale: 2.2,
            ..OrthographicProjection::default_2d()
        }),
        Transform::from_xyz(0.0, 0.0, 100.0),
        MainCamera,
    ));
}

fn drive_sim_clock_system(
    state: Res<State<AppState>>,
    params: Res<SimParams>,
    real_time: Res<Time<Real>>,
    mut virt_time: ResMut<Time<Virtual>>,
    mut fixed_time: ResMut<Time<Fixed>>,
    mut generic_time: ResMut<Time>,
    mut metrics: ResMut<SimStepMetrics>,
) {
    let single_step = std::mem::take(&mut metrics.step_once);
    if *state.get() != AppState::Running || (!params.is_active() && !single_step) {
        metrics.stepping_active = false;
        metrics.steps_last_frame = 0;
        virt_time.advance_by(std::time::Duration::ZERO);
        *generic_time = virt_time.as_generic();
        return;
    }

    let timestep = fixed_time.timestep();
    let timestep_ns = timestep.as_nanos();
    let advance = if single_step {
        let ov = fixed_time.overstep();
        fixed_time.discard_overstep(ov);
        timestep
    } else if params.static_frame_time {
        if !metrics.was_static_mode {
            let ov = fixed_time.overstep();
            fixed_time.discard_overstep(ov);
            metrics.was_static_mode = true;
        }
        let speed = (params.sim_speed as f64).clamp(0.0, 1024.0);
        let advance_ns = ((timestep_ns as f64) * speed).round() as u64;
        std::time::Duration::from_nanos(advance_ns)
    } else {
        metrics.was_static_mode = false;
        let raw = real_time.delta().min(std::time::Duration::from_millis(50));
        let speed = (params.sim_speed as f64).clamp(0.0, 1024.0);
        let max_advance = timestep * MAX_REALTIME_STEPS_PER_FRAME;
        raw.mul_f64(speed)
            .min(max_advance.saturating_sub(fixed_time.overstep()))
    };

    let predicted_steps = ((fixed_time.overstep() + advance).as_nanos() / timestep_ns) as u32;
    metrics.stepping_active = true;
    metrics.steps_last_frame = predicted_steps;
    virt_time.advance_by(advance);
    *generic_time = virt_time.as_generic();
}

fn reset_sim_clock_system(
    mut fixed_time: ResMut<Time<Fixed>>,
    mut metrics: ResMut<SimStepMetrics>,
    mut phero: ResMut<PheromoneGrid>,
) {
    let ov = fixed_time.overstep();
    fixed_time.discard_overstep(ov);
    *metrics = SimStepMetrics::default();
    phero.clear();
}

fn hp_system(
    mut commands: Commands,
    params: Res<SimParams>,
    handlers: Res<Handlers>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut entities: Query<
        (
            Entity,
            &mut Hp,
            &Satiety,
            &Brain,
            &faction::Traits,
            &sectarii::Body,
            &Transform,
        ),
        (
            With<Sectarian>,
            Without<Food>,
            Without<faction::Structure>,
            Without<sectarii::Egg>,
        ),
    >,
) {
    for (e, mut hp, satiety, brain, traits, body, tr) in &mut entities {
        let max_hp = traits.max_hp(body.maturity);
        hp.0 = hp.0.clamp(0.0, max_hp);
        if hp.0 <= 0.0 {
            neat.0.remove(&brain.key);
            stats.deaths += 1;
            let eff_s = traits.effective_scale(body.maturity);
            let biomass = 0.36 * eff_s * eff_s
                + body.fat * 0.95
                + body.stomach_load * 0.65
                + satiety.0.max(0.0) * 0.35;
            if params.carrion_drops && biomass > 0.16 {
                spawn_carrion(
                    &mut commands,
                    &handlers,
                    tr.translation.truncate(),
                    biomass,
                    params.world_half_size,
                );
            }
            commands.entity(e).despawn();
        }
    }
}

fn egg_hp_system(
    mut commands: Commands,
    eggs: Query<
        (Entity, &Hp),
        (
            With<sectarii::Egg>,
            Changed<Hp>,
            Without<Sectarian>,
            Without<Food>,
            Without<faction::Structure>,
        ),
    >,
) {
    for (e, hp) in &eggs {
        if hp.0 <= 0.0 {
            commands.entity(e).despawn();
        }
    }
}

fn food_hp_system(
    mut commands: Commands,
    mut foods: Query<
        (Entity, &mut Hp, &mut Transform, &FoodKind),
        (
            With<Food>,
            Changed<Hp>,
            Without<Sectarian>,
            Without<faction::Structure>,
            Without<sectarii::Egg>,
        ),
    >,
) {
    for (e, mut hp, mut tr, kind) in &mut foods {
        let max_hp = kind.max_hp();
        if hp.0 > max_hp {
            hp.0 = max_hp;
        }
        if hp.0 <= 0.0 {
            commands.entity(e).despawn();
        } else {
            let s = FoodKind::visual_scale(hp.0);
            if (s - tr.scale.x).abs() >= 0.04 {
                tr.scale = Vec3::splat(s);
            }
        }
    }
}

fn metabolism_system(
    time: Res<Time>,
    params: Res<SimParams>,
    mut stats: ResMut<WorldStats>,
    mut entities: Query<
        (
            &mut Hp,
            &mut Satiety,
            &mut Stamina,
            &mut Age,
            &Brain,
            &sectarii::Species,
            &sectarii::SensorSight,
            &faction::Traits,
            &mut sectarii::Body,
        ),
        (
            With<Sectarian>,
            Without<Food>,
            Without<faction::Structure>,
            Without<sectarii::Egg>,
        ),
    >,
) {
    let dt = time.delta_secs();
    stats.elapsed_sim += dt;
    stats.sim_steps += 1;
    let met = params.metabolism;
    let mut clan_counts: rustc_hash::FxHashMap<usize, usize> = rustc_hash::FxHashMap::default();
    let mut pop = 0usize;
    for (_, _, _, _, _, sp, _, _, _) in &entities {
        *clan_counts.entry(sp.0).or_insert(0) += 1;
        pop += 1;
    }
    let global_ratio = pop as f32 / (params.max_population.max(100) as f32 * 0.62);
    let global_load = if global_ratio <= 1.0 {
        global_ratio.clamp(0.65, 1.0)
    } else {
        (global_ratio * global_ratio).min(3.2)
    };
    let target_per_clan = ((params.max_population.max(100) as f32 * 0.48)
        / (params.target_factions.clamp(2, 12) as f32))
        .max(20.0);
    entities.par_iter_mut().for_each(
        |(mut hp, mut satiety, mut stamina, mut age, brain, species, sensor, traits, mut body)| {
            age.0 += dt;
            let max_hp = traits.max_hp(body.maturity);

            // 1. Stomach digestion with nonlinear plant vs. meat enzyme curves
            if body.stomach_load > 0.0 {
                let speed_mul = 1.0 + 0.85 * body.stomach_meat_share;
                let d_amt = (traits.digest_rate(body.maturity) * speed_mul * dt)
                    .min(body.stomach_load);
                let plant_part = d_amt * (1.0 - body.stomach_meat_share);
                let meat_part = d_amt * body.stomach_meat_share;
                let energy = plant_part * traits.plant_digest_efficiency()
                    + meat_part * traits.meat_digest_efficiency();
                body.stomach_load -= d_amt;
                satiety.0 = (satiety.0 + energy).min(2.0);
                hp.0 = (hp.0 + energy * 0.16).min(max_hp);
            }

            // 2. Hatchling-to-adult growth fueled by digested satiety
            if body.maturity < 1.0 && satiety.0 > 0.65 {
                let grow = (0.042 * dt).min(1.0 - body.maturity);
                body.maturity += grow;
                satiety.0 = (satiety.0 - grow * 0.60).max(0.0);
            }

            // 3. Fat lipogenesis (surplus storage) & lipolysis (starvation void-crossing reserve)
            let max_fat = traits.max_fat(body.maturity);
            if satiety.0 > 1.45 && body.fat < max_fat {
                let store = (0.14 * dt).min(satiety.0 - 1.40).min(max_fat - body.fat);
                if store > 0.0 {
                    satiety.0 -= store;
                    body.fat += store * 0.85;
                }
            } else if satiety.0 < 0.50 && body.fat > 0.0 {
                let burn = (0.16 * dt).min(body.fat).min(0.65 - satiety.0);
                if burn > 0.0 {
                    body.fat -= burn;
                    satiety.0 = (satiety.0 + burn * 0.92).min(2.0);
                }
            }

            // 4. NFDS per-clan load + global load + Kleiber body-size scaling + gentle brain complexity cost
            let clan_pop = clan_counts.get(&species.0).copied().unwrap_or(1);
            let clan_ratio = clan_pop as f32 / target_per_clan;
            let clan_load = if clan_ratio <= 1.0 {
                clan_ratio.clamp(0.50, 1.0)
            } else if clan_ratio <= 1.8 {
                1.0 + (clan_ratio - 1.0) * 0.65 + (clan_ratio - 1.0).powi(2) * 0.30
            } else {
                let over = clan_ratio - 1.8;
                (1.712 + over * 1.15 + over * over * 0.55).min(5.2)
            };
            let eco_load = (0.64 * clan_load + 0.36 * global_load).clamp(0.46, 5.2);
            let pack_mul = if sensor.local_crowd <= 5 && sensor.kin_nearby > 0 {
                1.0 - 0.045 * (sensor.kin_nearby.min(4) as f32)
            } else {
                1.0
            };
            let total_nearby = sensor.kin_nearby + sensor.rival_nearby;
            let crowd_mul = 1.0
                + (sensor.local_crowd.saturating_sub(4) as f32 * 0.28
                    + total_nearby.saturating_sub(6) as f32 * 0.09)
                    .min(2.5);
            let age_mul = 1.0 + ((age.0 - 190.0).max(0.0) * 0.010).min(1.6);
            let size_drain = traits.effective_scale(body.maturity).powf(1.45);
            satiety.0 -= (dt / 86.0)
                * met
                * traits.metabolic_multiplier()
                * brain.complexity_cost
                * size_drain
                * pack_mul
                * crowd_mul
                * age_mul
                * eco_load;
            if satiety.0 <= 0.0 {
                hp.0 -= (dt / 18.0) * met;
            }

            // 5. Merged stamina recovery / sprint drain (avoids second ECS barrier per tick)
            let cruise = 16.5 + 3.5 * (1.0 - traits.physique);
            if brain.linvel < cruise {
                stamina.0 = (stamina.0 + dt * 0.45).clamp(0.0, 2.0);
            } else {
                stamina.0 -= (brain.linvel - (cruise - 1.0)).powi(2) * dt * 0.00045;
                if stamina.0 < 0.0 {
                    if satiety.0 > 0.0 {
                        satiety.0 += stamina.0 * 0.35;
                    } else {
                        hp.0 += stamina.0 * 0.25;
                    }
                }
                stamina.0 = stamina.0.clamp(0.0, 2.0);
            }

            satiety.0 = satiety.0.clamp(0.0, 2.0);
            hp.0 = hp.0.min(max_hp);
        },
    );
}

fn sync_world_params(params: Res<SimParams>, mut world_map: ResMut<WorldMap>) {
    world_map.set_island_separation(params.island_separation);
}

fn cleanup_world_on_menu(
    mut commands: Commands,
    entities: Query<Entity, With<WorldEntity>>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut stats: ResMut<WorldStats>,
    mut effects: ResMut<faction::VisualEffects>,
    mut fixed_time: ResMut<Time<Fixed>>,
    mut metrics: ResMut<SimStepMetrics>,
    mut phero: ResMut<PheromoneGrid>,
) {
    for e in &entities {
        commands.entity(e).despawn();
    }
    neat.0.agents.clear();
    neat.0.species_table.clear();
    handlers.material_sectarii.clear();
    handlers.mat_struct_sectarii.clear();
    handlers.color_sectarii.clear();
    *stats = WorldStats::default();
    effects.0.clear();
    let ov = fixed_time.overstep();
    fixed_time.discard_overstep(ov);
    *metrics = SimStepMetrics::default();
    phero.clear();
}

fn configure_sectarii_app(app: &mut App) {
    let mut virt_time = Time::<Virtual>::from_max_delta(std::time::Duration::MAX);
    virt_time.pause();
    app.init_state::<AppState>()
        .insert_resource(Time::<Fixed>::from_hz(SIM_STEP_HZ))
        .insert_resource(virt_time)
        .add_plugins(PhysicsPlugins::default().with_length_unit(10.0))
        .insert_resource(Time::<Physics>::default().with_relative_speed(PHYSICS_RELATIVE_SPEED))
        .insert_resource(SubstepCount(2))
        .insert_resource(Gravity::ZERO)
        .insert_resource(avian2d::physics_transform::PhysicsTransformConfig {
            transform_to_collider_scale: false,
            ..default()
        })
        .insert_resource(ColliderTreeOptimization {
            optimize_in_place: true,
            ..default()
        })
        .insert_resource(ClearColor(Color::srgb(0.05, 0.065, 0.09)))
        .insert_resource(SimParams::from_env())
        .insert_resource(WorldStats::default())
        .insert_resource(SimStepMetrics::default())
        .insert_resource(Handlers::default())
        .insert_resource(PheromoneGrid::default())
        .insert_resource(LaunchConfig::default())
        .insert_resource(SaveVault::scan())
        .insert_resource(CameraController::default())
        .add_systems(
            PreStartup,
            setup_camera_prestartup.before(EguiStartupSet::InitContexts),
        )
        .add_plugins(WorldPlugin)
        .add_plugins(FoodPlugin)
        .add_plugins(SectariiPlugin)
        .add_plugins(CameraPlugin)
        .add_plugins(UiPlugin)
        .add_systems(OnEnter(AppState::StartMenu), cleanup_world_on_menu)
        .add_systems(OnEnter(AppState::Running), reset_sim_clock_system)
        .add_systems(
            RunFixedMainLoop,
            (
                toggle_pause_input_system.run_if(in_state(AppState::Running)),
                drive_sim_clock_system,
            )
                .chain()
                .in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
        )
        .add_systems(
            FixedUpdate,
            (sync_world_params, metabolism_system)
                .chain()
                .before(sectarii::SectariiSimSet)
                .run_if(in_state(AppState::Running))
                .run_if(sim_active),
        )
        .add_systems(
            FixedUpdate,
            (hp_system, food_hp_system, egg_hp_system)
                .chain()
                .after(sectarii::SectariiSimSet)
                .run_if(in_state(AppState::Running))
                .run_if(sim_active),
        );
}

fn main() {
    let mut app = App::new();

    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Sectarii".into(),
            name: Some("Sectarii".into()),
            resolution: WindowResolution::new(1920, 1080),
            present_mode: bevy::window::PresentMode::AutoNoVsync,
            window_theme: Some(bevy::window::WindowTheme::Dark),
            ..default()
        }),
        ..default()
    }))
    .add_plugins(EguiPlugin::default());

    configure_sectarii_app(&mut app);
    app.run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        asset::AssetPlugin,
        diagnostic::DiagnosticsPlugin,
        gizmos::config::GizmoConfigStore,
        input::{InputPlugin, mouse::MouseWheel},
        state::app::StatesPlugin,
    };

    fn build_headless_test_app(params: SimParams) -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            TransformPlugin,
            DiagnosticsPlugin,
            AssetPlugin::default(),
            InputPlugin,
        ));
        app.init_asset::<Mesh>()
            .init_asset::<ColorMaterial>()
            .init_asset::<Image>()
            .init_asset::<bevy::gizmos::GizmoAsset>()
            .init_resource::<GizmoConfigStore>()
            .init_gizmo_group::<bevy::gizmos::config::DefaultGizmoConfigGroup>()
            .add_message::<MouseWheel>();

        configure_sectarii_app(&mut app);
        app.insert_resource(params);
        app
    }

    fn clear_world_entities(app: &mut App) {
        let existing: Vec<Entity> = app
            .world_mut()
            .query_filtered::<Entity, With<WorldEntity>>()
            .iter(app.world())
            .collect();
        for e in existing {
            app.world_mut().despawn(e);
        }
    }

    #[test]
    fn test_all_schedules_initialize_and_state_transitions() {
        let mut app = build_headless_test_app(SimParams {
            initial_population: 32,
            min_population: 8,
            max_food: 120,
            obstacle_count: 6,
            world_half_size: 1500.0,
            ..SimParams::default()
        });

        app.finish();
        app.cleanup();

        // Validate key game schedules initialize without B0001/B0002 conflicts
        let init_sched =
            |label_name: &str, res: Result<(), bevy::ecs::schedule::ScheduleBuildError>| {
                res.unwrap_or_else(|e| panic!("schedule {label_name} failed init: {e}"));
            };
        init_sched(
            "PreStartup",
            app.world_mut()
                .schedule_scope(PreStartup, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "Startup",
            app.world_mut()
                .schedule_scope(Startup, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "Update",
            app.world_mut()
                .schedule_scope(Update, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "RunFixedMainLoop",
            app.world_mut()
                .schedule_scope(RunFixedMainLoop, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "FixedFirst",
            app.world_mut()
                .schedule_scope(bevy::app::FixedFirst, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "FixedMain",
            app.world_mut()
                .schedule_scope(bevy::app::FixedMain, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "FixedUpdate",
            app.world_mut()
                .schedule_scope(FixedUpdate, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "FixedPostUpdate",
            app.world_mut()
                .schedule_scope(FixedPostUpdate, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "PostUpdate",
            app.world_mut()
                .schedule_scope(PostUpdate, |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "OnEnter(StartMenu)",
            app.world_mut()
                .schedule_scope(OnEnter(AppState::StartMenu), |w, s| {
                    s.initialize(w).map(|_| ())
                }),
        );
        init_sched(
            "OnEnter(Running)",
            app.world_mut()
                .schedule_scope(OnEnter(AppState::Running), |w, s| {
                    s.initialize(w).map(|_| ())
                }),
        );
        init_sched(
            "EguiPrimaryContextPass",
            app.world_mut()
                .schedule_scope(bevy_egui::EguiPrimaryContextPass, |w, s| {
                    s.initialize(w).map(|_| ())
                }),
        );

        // StartMenu updates cleanly
        app.update();
        assert_eq!(
            *app.world().resource::<State<AppState>>().get(),
            AppState::StartMenu
        );

        // Transition StartMenu -> Running and step simulation
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        for _ in 0..4 {
            app.update();
        }

        assert_eq!(
            *app.world().resource::<State<AppState>>().get(),
            AppState::Running
        );

        let sect_cnt = app
            .world_mut()
            .query_filtered::<Entity, With<Sectarian>>()
            .iter(app.world())
            .count();
        let food_cnt = app
            .world_mut()
            .query_filtered::<Entity, With<Food>>()
            .iter(app.world())
            .count();
        let obs_cnt = app
            .world_mut()
            .query_filtered::<Entity, With<world::Obstacle>>()
            .iter(app.world())
            .count();

        assert!(
            sect_cnt >= 16,
            "expected Sectarian entities spawned, got {sect_cnt}"
        );
        assert!(
            food_cnt >= 100,
            "expected Food entities spawned, got {food_cnt}"
        );
        assert!(
            obs_cnt > 0,
            "expected Obstacle entities spawned, got {obs_cnt}"
        );
    }

    #[test]
    fn test_long_run_population_regrowth_perf() {
        let mut app = build_headless_test_app(SimParams::default());
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1.0 / 44.99),
        ));
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.update();

        let ticks = 5400usize;
        let mut max_tick_ms = 0.0f64;
        let mut min_pop = usize::MAX;
        let mut max_pop = 0usize;
        let t0 = std::time::Instant::now();

        for tick in 0..ticks {
            let ft = std::time::Instant::now();
            app.update();
            let ms = ft.elapsed().as_secs_f64() * 1000.0;
            if tick >= 180 && ms > max_tick_ms {
                max_tick_ms = ms;
            }
            let pop = app.world().resource::<Neat>().0.agents.len();
            min_pop = min_pop.min(pop);
            max_pop = max_pop.max(pop);
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let avg_ms = total_ms / ticks as f64;
        let (final_pop, cap) = {
            let p = app.world().resource::<SimParams>();
            (
                app.world().resource::<Neat>().0.agents.len(),
                p.max_population,
            )
        };
        let (births, deaths, kills, shares, structs_built, abil_uses, elapsed_sim) = {
            let s = app.world().resource::<WorldStats>();
            (
                s.births,
                s.deaths,
                s.predation_kills,
                s.kin_shares,
                s.structures_built,
                s.ability_uses,
                s.elapsed_sim,
            )
        };
        let (crowd_sum, crowd_cnt) = app
            .world_mut()
            .query_filtered::<&sectarii::SensorSight, With<Sectarian>>()
            .iter(app.world())
            .fold((0usize, 0usize), |(s, c), sensor| {
                (s + sensor.local_crowd as usize, c + 1)
            });
        let avg_crowd = if crowd_cnt > 0 {
            crowd_sum as f32 / crowd_cnt as f32
        } else {
            0.0
        };
        let active_clans = app.world().resource::<Neat>().0.species_table.len();
        let carn_omni_pop = app
            .world_mut()
            .query_filtered::<&faction::Traits, With<Sectarian>>()
            .iter(app.world())
            .filter(|t| t.diet >= 0.45)
            .count();
        eprintln!(
            "{ticks}-tick stress: avg={avg_ms:.2} ms/frame, max={max_tick_ms:.2} ms, min_pop={min_pop}, max_pop={max_pop}, final_pop={final_pop}, clans={active_clans}, carn_omni={carn_omni_pop}, avg_crowd={avg_crowd:.2}, births={births}, deaths={deaths}, kills={kills}, shares={shares}, structs={structs_built}, abilities={abil_uses}, sim_time={elapsed_sim:.1}s"
        );

        assert!(final_pop > 0, "population went extinct unexpectedly");
        assert!(
            active_clans >= 3,
            "expected multi-clan coexistence (>= 3 clans), got {active_clans}"
        );
        assert!(
            final_pop >= 120 && final_pop < 720,
            "population outside healthy equilibrium [120, 720): final_pop={final_pop}"
        );
        assert!(
            avg_crowd < 3.5,
            "expected dispersed foraging (avg local_crowd < 3.5), got {avg_crowd:.2}"
        );
        assert!(
            max_pop <= cap + 16,
            "population exceeded max_population cap: {max_pop} > {cap}"
        );
        assert!(
            births >= 60,
            "expected sustained reproduction (>= 60 births), got {births}"
        );
        assert!(deaths > 0, "expected deaths during {ticks}-tick run");
        assert!(kills > 0, "expected predation kills during {ticks}-tick run");
        assert!(
            carn_omni_pop > 0,
            "expected living carnivore/omnivore lineages (diet >= 0.45), got {carn_omni_pop}"
        );
        assert!(shares > 0, "expected kin cooperation shares during run");
        assert!(abil_uses > 0, "expected special ability uses during run");
        assert!(structs_built > 0, "expected structures built during run");
        #[cfg(not(debug_assertions))]
        {
            assert!(
                avg_ms < 5.0,
                "release avg frame time too slow: {avg_ms:.2} ms"
            );
            assert!(
                max_tick_ms < 40.0,
                "release max frame spike too high: {max_tick_ms:.2} ms"
            );
        }
    }

    #[test]
    fn test_pause_hotkey_toggles_sim_active() {
        let mut app = build_headless_test_app(SimParams::default());
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.update();

        assert!(app.world().resource::<SimParams>().is_active());

        let send_space = |app: &mut App, state: bevy::input::ButtonState| {
            app.world_mut()
                .write_message(bevy::input::keyboard::KeyboardInput {
                    key_code: KeyCode::Space,
                    logical_key: bevy::input::keyboard::Key::Space,
                    state,
                    text: None,
                    repeat: false,
                    window: Entity::PLACEHOLDER,
                });
        };

        send_space(&mut app, bevy::input::ButtonState::Pressed);
        app.update();
        send_space(&mut app, bevy::input::ButtonState::Released);
        app.update();
        assert!(app.world().resource::<SimParams>().paused);
        assert!(!app.world().resource::<SimParams>().is_active());

        let steps_while_paused = app.world().resource::<WorldStats>().sim_steps;
        app.update();
        app.update();
        assert_eq!(
            app.world().resource::<WorldStats>().sim_steps,
            steps_while_paused,
            "paused simulation must not advance sim_steps"
        );

        let send_period = |app: &mut App, state: bevy::input::ButtonState| {
            app.world_mut()
                .write_message(bevy::input::keyboard::KeyboardInput {
                    key_code: KeyCode::Period,
                    logical_key: bevy::input::keyboard::Key::Character(".".into()),
                    state,
                    text: None,
                    repeat: false,
                    window: Entity::PLACEHOLDER,
                });
        };
        send_period(&mut app, bevy::input::ButtonState::Pressed);
        app.update();
        assert_eq!(
            app.world().resource::<WorldStats>().sim_steps,
            steps_while_paused + 1,
            "single-step hotkey must advance exactly 1 optimal step while paused"
        );
        send_period(&mut app, bevy::input::ButtonState::Released);
        app.update();
        assert_eq!(
            app.world().resource::<WorldStats>().sim_steps,
            steps_while_paused + 1,
            "releasing single-step key must not advance additional steps"
        );

        send_space(&mut app, bevy::input::ButtonState::Pressed);
        app.update();
        send_space(&mut app, bevy::input::ButtonState::Released);
        app.update();
        assert!(!app.world().resource::<SimParams>().paused);
        assert!(app.world().resource::<SimParams>().is_active());
        assert!(
            app.world().resource::<WorldStats>().sim_steps > steps_while_paused + 1,
            "resuming simulation must continue advancing sim_steps"
        );
    }

    #[test]
    fn test_speed_multiplier_preserves_accuracy_and_static_frame_time() {
        #[derive(Resource, Default)]
        struct DtProbe(Vec<f32>);

        fn record_dt(time: Res<Time>, mut probe: ResMut<DtProbe>) {
            probe.0.push(time.delta_secs());
        }

        let build_probe_app = |sim_speed: f32, frame_dur: std::time::Duration| -> (App, Entity) {
            let mut app = build_headless_test_app(SimParams {
                initial_population: 0,
                min_population: 0,
                max_food: 0,
                obstacle_count: 0,
                world_half_size: 800.0,
                sim_speed,
                static_frame_time: true,
                reproduction_threshold: 2.0,
                carrion_drops: false,
                structures_enabled: false,
                ..SimParams::default()
            });
            app.insert_resource(DtProbe::default());
            app.add_systems(
                FixedUpdate,
                record_dt
                    .in_set(sectarii::SectariiSimSet)
                    .run_if(in_state(AppState::Running))
                    .run_if(sim_active),
            );
            app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(frame_dur));
            app.finish();
            app.cleanup();

            app.update();
            app.world_mut()
                .resource_mut::<NextState<AppState>>()
                .set(AppState::Running);
            app.world_mut().resource_mut::<SimParams>().paused = true;
            app.update();

            clear_world_entities(&mut app);

            // Spawn one deterministic Sectarian driven by constant thrust & steer
            let mut nn = sectarii::build_template_nn(false);
            let mut c_thrust = rusty_neat::Connection::new(
                rusty_neat::NodeKey::new(7, 0), // satiety input
                rusty_neat::NodeKey::new(sectarii::NN_OUT_START, 0), // thrust output
                false,
            );
            c_thrust.assign_weight(1.4);
            let mut c_steer = rusty_neat::Connection::new(
                rusty_neat::NodeKey::new(6, 0), // hp input
                rusty_neat::NodeKey::new(sectarii::NN_OUT_START + 1, 0), // steer output
                false,
            );
            c_steer.assign_weight(0.65);
            nn.connections.push((1, c_thrust));
            nn.connections.push((2, c_steer));
            nn.sort_layers();
            nn.compile();
            nn.species = 1;
            nn.active = true;

            let key = {
                let world = app.world_mut();
                let mut neat = world.remove_resource::<Neat>().unwrap();
                let mut handlers = world.remove_resource::<Handlers>().unwrap();
                let mut materials = world.remove_resource::<Assets<ColorMaterial>>().unwrap();
                neat.0.agents.clear();
                neat.0.species_table.clear();
                neat.0
                    .species_table
                    .insert(1, rusty_neat::Species::new(0.0));
                sectarii::ensure_faction_assets(1, &mut handlers, &mut materials);
                let key = neat.0.insert_agent(nn);
                world.insert_resource(materials);
                world.insert_resource(handlers);
                world.insert_resource(neat);
                key
            };

            let traits = faction::Traits::default();
            app.world_mut()
                .resource_scope(|world, handlers: Mut<Handlers>| {
                    let mut cmds = world.commands();
                    sectarii::spawn_sectarian_ext(
                        &mut cmds,
                        &handlers,
                        key,
                        1,
                        0,
                        Transform::from_xyz(0.0, 0.0, 0.0),
                        1.2,
                        1.4,
                        1.0,
                        Vec2::ZERO,
                        traits,
                    );
                });
            app.world_mut().flush();

            let ent = app
                .world_mut()
                .query_filtered::<Entity, With<Sectarian>>()
                .single(app.world())
                .unwrap();

            // Reset stats/probe and unpause for exact measurement window
            *app.world_mut().resource_mut::<WorldStats>() = WorldStats::default();
            app.world_mut().resource_mut::<DtProbe>().0.clear();
            app.world_mut().resource_mut::<SimParams>().paused = false;

            (app, ent)
        };

        // 1. CPU-independence of static frame time (0.5 ms vs 250 ms frames at 8x)
        let (mut fast_cpu, _) = build_probe_app(8.0, std::time::Duration::from_micros(500));
        let (mut slow_cpu, _) = build_probe_app(8.0, std::time::Duration::from_millis(250));
        for _ in 0..10 {
            fast_cpu.update();
            slow_cpu.update();
        }
        assert_eq!(fast_cpu.world().resource::<WorldStats>().sim_steps, 80);
        assert_eq!(slow_cpu.world().resource::<WorldStats>().sim_steps, 80);
        assert_eq!(
            fast_cpu
                .world()
                .resource::<SimStepMetrics>()
                .steps_last_frame,
            8
        );
        assert_eq!(
            slow_cpu
                .world()
                .resource::<SimStepMetrics>()
                .steps_last_frame,
            8
        );
        let fast_t = fast_cpu.world().resource::<WorldStats>().elapsed_sim;
        let slow_t = slow_cpu.world().resource::<WorldStats>().elapsed_sim;
        let expected_t = 80.0 / SIM_STEP_HZ as f32;
        assert!((fast_t - expected_t).abs() < 1e-4, "fast_t={fast_t}");
        assert!((slow_t - expected_t).abs() < 1e-4, "slow_t={slow_t}");

        // 2. Exact step-accuracy invariance: 64 frames at 1x vs 4 frames at 16x
        let (mut app_1x, e_1x) = build_probe_app(1.0, std::time::Duration::from_millis(16));
        let (mut app_16x, e_16x) = build_probe_app(16.0, std::time::Duration::from_millis(16));
        for _ in 0..64 {
            app_1x.update();
        }
        for _ in 0..4 {
            app_16x.update();
        }

        let expected_dt = (1.0 / SIM_STEP_HZ) as f32;
        let dts_1x = &app_1x.world().resource::<DtProbe>().0;
        let dts_16x = &app_16x.world().resource::<DtProbe>().0;
        assert_eq!(dts_1x.len(), 64);
        assert_eq!(dts_16x.len(), 64);
        for &dt in dts_1x.iter().chain(dts_16x.iter()) {
            assert!(
                (dt - expected_dt).abs() < 1e-6,
                "expected constant step dt {expected_dt}, got {dt}"
            );
        }

        assert_eq!(app_1x.world().resource::<WorldStats>().sim_steps, 64);
        assert_eq!(app_16x.world().resource::<WorldStats>().sim_steps, 64);

        let tf_1x = app_1x.world().get::<Transform>(e_1x).unwrap();
        let tf_16x = app_16x.world().get::<Transform>(e_16x).unwrap();
        assert!(
            tf_1x.translation.distance(tf_16x.translation) < 1e-5,
            "translation diverged: {:?} vs {:?}",
            tf_1x.translation,
            tf_16x.translation
        );
        assert!(
            tf_1x.rotation.angle_between(tf_16x.rotation) < 1e-5,
            "rotation diverged: {:?} vs {:?}",
            tf_1x.rotation,
            tf_16x.rotation
        );

        let lv_1x = app_1x.world().get::<LinearVelocity>(e_1x).unwrap().0;
        let lv_16x = app_16x.world().get::<LinearVelocity>(e_16x).unwrap().0;
        assert!(lv_1x.distance(lv_16x) < 1e-5, "linvel diverged: {lv_1x:?} vs {lv_16x:?}");

        let av_1x = app_1x.world().get::<AngularVelocity>(e_1x).unwrap().0;
        let av_16x = app_16x.world().get::<AngularVelocity>(e_16x).unwrap().0;
        assert!((av_1x - av_16x).abs() < 1e-5, "angvel diverged: {av_1x} vs {av_16x}");

        let hp_1x = app_1x.world().get::<Hp>(e_1x).unwrap().0;
        let hp_16x = app_16x.world().get::<Hp>(e_16x).unwrap().0;
        assert!((hp_1x - hp_16x).abs() < 1e-5, "hp diverged: {hp_1x} vs {hp_16x}");

        let sat_1x = app_1x.world().get::<Satiety>(e_1x).unwrap().0;
        let sat_16x = app_16x.world().get::<Satiety>(e_16x).unwrap().0;
        assert!((sat_1x - sat_16x).abs() < 1e-5, "satiety diverged: {sat_1x} vs {sat_16x}");

        let stam_1x = app_1x.world().get::<Stamina>(e_1x).unwrap().0;
        let stam_16x = app_16x.world().get::<Stamina>(e_16x).unwrap().0;
        assert!((stam_1x - stam_16x).abs() < 1e-5, "stamina diverged: {stam_1x} vs {stam_16x}");

        let age_1x = app_1x.world().get::<Age>(e_1x).unwrap().0;
        let age_16x = app_16x.world().get::<Age>(e_16x).unwrap().0;
        assert!((age_1x - age_16x).abs() < 1e-5, "age diverged: {age_1x} vs {age_16x}");

        let out_1x = app_1x.world().get::<Brain>(e_1x).unwrap().last_outputs;
        let out_16x = app_16x.world().get::<Brain>(e_16x).unwrap().last_outputs;
        for i in 0..sectarii::NN_OUTPUTS {
            assert!(
                (out_1x[i] - out_16x[i]).abs() < 1e-5,
                "output[{i}] diverged: {} vs {}",
                out_1x[i],
                out_16x[i]
            );
        }
    }

    #[test]
    fn test_venom_strike_lethal_kill_does_not_panic() {
        let mut app = build_headless_test_app(SimParams {
            initial_population: 0,
            min_population: 0,
            max_food: 0,
            obstacle_count: 0,
            world_half_size: 600.0,
            attack_power: 1.0,
            carrion_drops: false,
            ..SimParams::default()
        });
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1.0 / 44.99),
        ));
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.update();

        // Replace auto-seeded world with a controlled lethal VenomStrike + DoT scenario.
        clear_world_entities(&mut app);

        let make_venom_nn = |species: usize| {
            let mut nn = sectarii::build_template_nn(false);
            let mut c = rusty_neat::Connection::new(
                rusty_neat::NodeKey::new(0, 0),
                rusty_neat::NodeKey::new(sectarii::NN_OUT_START + 3, 0),
                false,
            );
            c.assign_weight(5.0);
            nn.connections.push((1, c));
            nn.sort_layers();
            nn.compile();
            nn.species = species;
            nn.active = true;
            nn
        };

        let mut keys = Vec::new();
        {
            let world = app.world_mut();
            let mut neat = world.remove_resource::<Neat>().unwrap();
            let mut handlers = world.remove_resource::<Handlers>().unwrap();
            let mut materials = world.remove_resource::<Assets<ColorMaterial>>().unwrap();

            neat.0.agents.clear();
            neat.0.species_table.clear();
            neat.0
                .species_table
                .insert(101, rusty_neat::Species::new(0.0));
            neat.0
                .species_table
                .insert(102, rusty_neat::Species::new(0.0));
            sectarii::ensure_faction_assets(101, &mut handlers, &mut materials);
            sectarii::ensure_faction_assets(102, &mut handlers, &mut materials);

            for sp in [101usize, 102, 101, 102] {
                keys.push(neat.0.insert_agent(make_venom_nn(sp)));
            }

            world.insert_resource(materials);
            world.insert_resource(handlers);
            world.insert_resource(neat);
        }

        let venom_traits = faction::Traits {
            physique: 0.5,
            weapon: 0.5,
            craft: 0.1,
            social: 0.5,
            sense: 0.5,
            ..faction::Traits::default()
        };
        let specs = [
            (keys[0], 101usize, Vec2::new(0.0, 0.0), 1.2f32, 1.0f32),
            (keys[1], 102usize, Vec2::new(0.0, 12.0), 0.10, 0.0),
            (keys[2], 101usize, Vec2::new(300.0, 0.0), 1.2, 1.0),
            (keys[3], 102usize, Vec2::new(300.0, 14.0), 0.20, 0.0),
        ];

        let mut spawned = Vec::new();
        app.world_mut()
            .resource_scope(|world, handlers: Mut<Handlers>| {
                let mut cmds = world.commands();
                for &(key, sp, pos, hp, _ability_out) in &specs {
                    sectarii::spawn_sectarian_ext(
                        &mut cmds,
                        &handlers,
                        key,
                        sp,
                        0,
                        Transform::from_xyz(pos.x, pos.y, 0.0),
                        hp,
                        1.0,
                        1.0,
                        Vec2::ZERO,
                        venom_traits,
                    );
                }
            });
        app.world_mut().flush();

        // Prime attackers' ability output before the first FixedUpdate tick.
        {
            let mut q = app.world_mut().query::<(Entity, &mut Brain)>();
            for (e, mut br) in q.iter_mut(app.world_mut()) {
                if br.key == keys[0] || br.key == keys[2] {
                    br.last_outputs[3] = 1.0;
                }
                spawned.push((br.key, e));
            }
        }
        let find_ent = |k: usize| spawned.iter().find(|(bk, _)| *bk == k).unwrap().1;
        let atk1 = find_ent(keys[0]);
        let victim_lethal = find_ent(keys[1]);
        let atk2 = find_ent(keys[2]);
        let victim_dot = find_ent(keys[3]);

        // Tick 1: victim_lethal dies immediately during VenomStrike; victim_dot gets poisoned.
        app.update();

        assert!(
            app.world().get_entity(victim_lethal).is_err(),
            "lethal VenomStrike victim should be despawned cleanly without panicking"
        );
        let dot_abil = app
            .world()
            .get::<faction::AbilityState>(victim_dot)
            .expect("surviving VenomStrike target should still exist after tick 1");
        assert!(
            dot_abil.venom_timer > 0.0 && dot_abil.venom_dps > 0.0,
            "surviving VenomStrike target should carry inline venom state"
        );

        // Subsequent ticks: venom DoT drains victim_dot to <= 0 and hp_system despawns it cleanly.
        for _ in 0..60 {
            app.update();
        }
        assert!(
            app.world().get_entity(victim_dot).is_err(),
            "venom DoT victim should be despawned cleanly once HP drains"
        );
        assert!(app.world().get_entity(atk1).is_ok());
        assert!(app.world().get_entity(atk2).is_ok());
    }

    #[test]
    fn test_birth_locked_factions_and_sparse_plasticity() {
        let mut app = build_headless_test_app(SimParams {
            initial_population: 120,
            min_population: 40,
            target_factions: 6,
            max_food: 600,
            obstacle_count: 8,
            world_half_size: 2400.0,
            ..SimParams::default()
        });
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1.0 / 44.99),
        ));
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.update();

        let mut seen_species: HashMap<Entity, usize> = HashMap::new();
        for _ in 0..300 {
            app.update();
            let mut q = app
                .world_mut()
                .query_filtered::<(Entity, &sectarii::Species), With<Sectarian>>();
            for (e, sp) in q.iter(app.world()) {
                if let Some(&orig) = seen_species.get(&e) {
                    assert_eq!(
                        orig, sp.0,
                        "entity {e:?} switched clan from {orig} to {}",
                        sp.0
                    );
                } else {
                    seen_species.insert(e, sp.0);
                }
            }
        }

        // Verify sparse plasticity stays well below 55% even after mutation bursts
        let mut proto = sectarii::build_template_nn(true);
        let mut neat = rusty_neat::NeatContinous::new(&proto, 40, 4);
        for _ in 0..60 {
            let p = *neat.agents.keys().next().unwrap();
            let c = neat.offspring(&p);
            neat.assign_fixed_species(c, 1);
            let _ = neat.remove(&p);
        }
        let mut active_total = 0usize;
        let mut plastic_total = 0usize;
        for nn in neat.agents.values() {
            for (_, c) in &nn.connections {
                if c.active {
                    active_total += 1;
                    if c.plasticity.abs() >= rusty_neat::PLASTICITY_EPS {
                        plastic_total += 1;
                    }
                }
            }
        }
        let ratio = plastic_total as f32 / active_total.max(1) as f32;
        assert!(
            ratio < 0.55,
            "expected sparse plasticity (< 55%), got {:.1}% ({plastic_total}/{active_total})",
            ratio * 100.0
        );
        // Ensure scrubbing legacy save noise removes micro-plasticity
        proto.connections.push((999, {
            let mut c = rusty_neat::Connection::new(
                rusty_neat::NodeKey::new(1, 0),
                rusty_neat::NodeKey::new(sectarii::NN_OUT_START, 0),
                false,
            );
            c.plasticity = 0.004;
            c
        }));
        proto.scrub_micro_plasticity();
        assert_eq!(proto.connections.last().unwrap().1.plasticity, 0.0);

        // Verify auto-prune removes fossil disabled edges and Identity relay chains with no ceiling
        let mut bloated = sectarii::build_template_nn(true);
        let h_id = rusty_neat::NodeKey::new(90, 0);
        bloated.nodes.push((
            h_id,
            rusty_neat::Node::new(rusty_neat::Genre::Hidden, &rusty_neat::ActFunc::Identity),
        ));
        bloated.nodes.sort_by_key(|(k, _)| *k);
        let mut c_in = rusty_neat::Connection::new(rusty_neat::NodeKey::new(1, 0), h_id, false);
        c_in.assign_weight(1.2);
        let mut c_out = rusty_neat::Connection::new(
            h_id,
            rusty_neat::NodeKey::new(sectarii::NN_OUT_START, 0),
            false,
        );
        c_out.assign_weight(0.9);
        let mut c_fossil = rusty_neat::Connection::new(
            rusty_neat::NodeKey::new(2, 0),
            rusty_neat::NodeKey::new(sectarii::NN_OUT_START + 1, 0),
            false,
        );
        c_fossil.active = false;
        bloated.connections = vec![(1, c_in), (2, c_out), (3, c_fossil)];
        bloated.sort_layers();
        let _ = bloated.optimize_structure(0.015);
        assert_eq!(bloated.topology_stats().disabled_conns, 0);
        assert!(bloated.get_node(&h_id).is_none());
    }

    #[test]
    fn test_toroidal_world_wrap_and_cross_seam_sensing() {
        let half = 1200.0f32;
        let wm = WorldMap::new(420, half, 0.52);
        for sample in [-900.0f32, -250.0, 0.0, 310.0, 880.0] {
            let fx_l = wm.fertility_at(Vec2::new(-half, sample), 1.2);
            let fx_r = wm.fertility_at(Vec2::new(half, sample), 1.2);
            assert!(
                (fx_l - fx_r).abs() < 1e-5,
                "fertility seam mismatch in X at y={sample}: {fx_l} vs {fx_r}"
            );
            let fy_b = wm.fertility_at(Vec2::new(sample, -half), 1.2);
            let fy_t = wm.fertility_at(Vec2::new(sample, half), 1.2);
            assert!(
                (fy_b - fy_t).abs() < 1e-5,
                "fertility seam mismatch in Y at x={sample}: {fy_b} vs {fy_t}"
            );
            let mx_l = wm.mineral_at(Vec2::new(-half, sample));
            let mx_r = wm.mineral_at(Vec2::new(half, sample));
            assert!(
                (mx_l - mx_r).abs() < 1e-5,
                "mineral seam mismatch in X at y={sample}: {mx_l} vs {mx_r}"
            );
            let my_b = wm.mineral_at(Vec2::new(sample, -half));
            let my_t = wm.mineral_at(Vec2::new(sample, half));
            assert!(
                (my_b - my_t).abs() < 1e-5,
                "mineral seam mismatch in Y at x={sample}: {my_b} vs {my_t}"
            );
        }

        let mut app = build_headless_test_app(SimParams {
            initial_population: 0,
            min_population: 0,
            max_food: 0,
            obstacle_count: 0,
            world_half_size: half,
            sim_speed: 1.0,
            static_frame_time: true,
            reproduction_threshold: 2.0,
            carrion_drops: false,
            structures_enabled: false,
            ..SimParams::default()
        });
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.world_mut().resource_mut::<SimParams>().paused = true;
        app.update();

        clear_world_entities(&mut app);

        let key = {
            let world = app.world_mut();
            let mut neat = world.remove_resource::<Neat>().unwrap();
            let mut handlers = world.remove_resource::<Handlers>().unwrap();
            let mut materials = world.remove_resource::<Assets<ColorMaterial>>().unwrap();
            neat.0.agents.clear();
            neat.0.species_table.clear();
            neat.0
                .species_table
                .insert(1, rusty_neat::Species::new(0.0));
            sectarii::ensure_faction_assets(1, &mut handlers, &mut materials);
            let mut nn = sectarii::build_template_nn(false);
            nn.species = 1;
            nn.active = true;
            let k = neat.0.insert_agent(nn);
            world.insert_resource(materials);
            world.insert_resource(handlers);
            world.insert_resource(neat);
            k
        };

        app.world_mut()
            .resource_scope(|world, handlers: Mut<Handlers>| {
                let mut cmds = world.commands();
                // Spawn facing +X right next to +half seam
                let mut tr = Transform::from_xyz(half - 4.0, 0.0, 0.0);
                tr.rotation = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
                sectarii::spawn_sectarian_ext(
                    &mut cmds,
                    &handlers,
                    key,
                    1,
                    0,
                    tr,
                    1.0,
                    1.0,
                    1.0,
                    Vec2::new(80.0, 0.0),
                    faction::Traits::default(),
                );
                // Place food just across the wrap seam at -half + 20.0 (24 px toroidal distance)
                food::spawn_food(
                    &mut cmds,
                    &handlers,
                    Vec2::new(-half + 20.0, 0.0),
                    1.0,
                    FoodKind::Flora,
                );
            });
        app.world_mut().flush();

        let sect_e = app
            .world_mut()
            .query_filtered::<Entity, With<Sectarian>>()
            .single(app.world())
            .unwrap();

        app.world_mut().resource_mut::<SimParams>().paused = false;
        // Tick 1: verify cross-seam sight detects the food at 24 px toroidal distance
        app.update();
        let seen = app
            .world()
            .get::<sectarii::SensorSight>(sect_e)
            .unwrap()
            .food
            .0;
        assert!(
            seen > 0.5,
            "expected Sectarian to see food across toroidal seam (food proximity > 0.5), got {seen}"
        );

        // Next 8 ticks: verify Position and Transform wrap cleanly to negative X side
        for _ in 0..8 {
            app.update();
        }
        let pos = app.world().get::<Position>(sect_e).unwrap().0;
        let tf = app.world().get::<Transform>(sect_e).unwrap().translation;
        assert!(
            pos.x > -half && pos.x < -half + 250.0,
            "expected wrapped Position.x in (-half, -half+250), got {pos:?}"
        );
        assert!(
            tf.x > -half && tf.x < -half + 250.0,
            "expected wrapped Transform.x in (-half, -half+250), got {tf:?}"
        );
        assert!(
            (pos.x - tf.x).abs() < 5.0 && (pos.y - tf.y).abs() < 5.0,
            "expected Position and Transform synced after wrap: pos={pos:?}, tf={tf:?}"
        );
    }

    #[test]
    fn test_bibites_mechanisms_organs_digestion_eggs_grab_pheromones_and_save_upgrade() {
        use rand::SeedableRng;
        // 1. WAGG zero-sum normalization across 100 mutations
        let mut rng = rand::rngs::SmallRng::seed_from_u64(12345);
        let mut t = faction::Traits::for_founder_species(1, &mut rng);
        for i in 0..100 {
            t = faction::Traits::crossover_mutate(&t, None, i % 10 == 0, &mut rng);
            let sum =
                t.w_stomach + t.w_muscle + t.w_armor + t.w_throat + t.w_womb + t.w_fat;
            assert!((sum - 1.0).abs() < 1e-4, "WAGG organ sum drifted: {sum}");
        }

        // 2. Nonlinear herbivore vs carnivore digestion efficiency asymmetry (>3x)
        let herb = faction::Traits {
            diet: 0.0,
            ..faction::Traits::default()
        };
        let carn = faction::Traits {
            diet: 1.0,
            ..faction::Traits::default()
        };
        assert!(
            herb.plant_digest_efficiency() > carn.plant_digest_efficiency() * 3.0,
            "expected herbivore plant eff > 3x carnivore"
        );
        assert!(
            carn.meat_digest_efficiency() > herb.meat_digest_efficiency() * 3.0,
            "expected carnivore meat eff > 3x herbivore"
        );

        // 3. Archipelago void vs island peak separation
        let wm = WorldMap::new(420, 2400.0, 0.55);
        let mut void_cells = 0usize;
        let mut island_cells = 0usize;
        for gy in 0..24 {
            for gx in 0..24 {
                let p = Vec2::new(
                    -2400.0 + (gx as f32 + 0.5) * 200.0,
                    -2400.0 + (gy as f32 + 0.5) * 200.0,
                );
                let f = wm.fertility_at(p, 1.0);
                if f <= 0.01 {
                    void_cells += 1;
                } else if f >= 0.45 {
                    island_cells += 1;
                }
            }
        }
        assert!(void_cells > 40, "expected barren abyssal void cells, got {void_cells}");
        assert!(island_cells > 15, "expected fertile island core cells, got {island_cells}");

        // 4. Legacy 16 -> 5 save upgrade via upgrade_nn_io
        let mut legacy = rusty_neat::NN::new(
            16,
            5,
            Some((0, 0)),
            true,
            0.65,
            rusty_neat::ActFunc::HyperbolicTangent,
            &[rusty_neat::ActFunc::HyperbolicTangent],
        );
        let mut lc = rusty_neat::Connection::new(
            rusty_neat::NodeKey::new(1, 0),
            rusty_neat::NodeKey::new(17, 0),
            false,
        );
        lc.assign_weight(1.25);
        legacy.connections.push((50, lc));
        legacy.sort_layers();
        sectarii::upgrade_nn_io(&mut legacy);
        assert_eq!(legacy.size, (sectarii::NN_INPUTS + 1, sectarii::NN_OUTPUTS));
        assert_eq!(legacy.size_free, (sectarii::NN_FREE_IN, sectarii::NN_FREE_OUT));
        let upgraded_out = legacy.process_network(&[1.0; sectarii::NN_INPUTS])[0];
        assert!(upgraded_out > 0.5, "upgraded legacy reflex should stay intact, got {upgraded_out}");

        // 5. Headless world: egg laying -> incubation -> juvenile hatch -> growth + grab + pheromones + fat
        let mut app = build_headless_test_app(SimParams {
            initial_population: 0,
            min_population: 0,
            max_food: 0,
            obstacle_count: 0,
            world_half_size: 800.0,
            sim_speed: 1.0,
            static_frame_time: true,
            reproduction_threshold: 1.30,
            carrion_drops: false,
            structures_enabled: false,
            ..SimParams::default()
        });
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.world_mut().resource_mut::<SimParams>().paused = true;
        app.update();

        clear_world_entities(&mut app);

        let mut nn = sectarii::build_template_nn(false);
        // Always drive grab (out 5) and pheromone emit (out 6) via bias
        let mut c_grab = rusty_neat::Connection::new(
            rusty_neat::NodeKey::new(0, 0),
            rusty_neat::NodeKey::new(sectarii::NN_OUT_START + 5, 0),
            false,
        );
        c_grab.assign_weight(3.0);
        let mut c_emit = rusty_neat::Connection::new(
            rusty_neat::NodeKey::new(0, 0),
            rusty_neat::NodeKey::new(sectarii::NN_OUT_START + 6, 0),
            false,
        );
        c_emit.assign_weight(3.0);
        nn.connections.push((1, c_grab));
        nn.connections.push((2, c_emit));
        nn.sort_layers();
        nn.compile();
        nn.species = 1;
        nn.active = true;

        let key = {
            let world = app.world_mut();
            let mut neat = world.remove_resource::<Neat>().unwrap();
            let mut handlers = world.remove_resource::<Handlers>().unwrap();
            let mut materials = world.remove_resource::<Assets<ColorMaterial>>().unwrap();
            neat.0.agents.clear();
            neat.0.species_table.clear();
            neat.0
                .species_table
                .insert(1, rusty_neat::Species::new(0.0));
            sectarii::ensure_faction_assets(1, &mut handlers, &mut materials);
            let k = neat.0.insert_agent(nn);
            world.insert_resource(materials);
            world.insert_resource(handlers);
            world.insert_resource(neat);
            k
        };

        let mut mom_traits = faction::Traits::default();
        mom_traits.w_fat = 0.28;
        mom_traits.w_womb = 0.14;
        mom_traits.normalize_budget();

        app.world_mut()
            .resource_scope(|world, handlers: Mut<Handlers>| {
                let mut cmds = world.commands();
                sectarii::spawn_sectarian_ext(
                    &mut cmds,
                    &handlers,
                    key,
                    1,
                    0,
                    Transform::from_xyz(0.0, 0.0, 0.0),
                    1.2,
                    1.75,
                    1.0,
                    Vec2::ZERO,
                    mom_traits,
                );
                food::spawn_food(
                    &mut cmds,
                    &handlers,
                    Vec2::new(0.0, 14.0),
                    1.0,
                    FoodKind::Flora,
                );
            });
        app.world_mut().flush();
        let parent_e = app
            .world_mut()
            .query_filtered::<Entity, With<Sectarian>>()
            .single(app.world())
            .unwrap();
        let food_e = app
            .world_mut()
            .query_filtered::<Entity, With<Food>>()
            .single(app.world())
            .unwrap();

        // Fill parent stomach to trigger food-carrying without eating & fat storage check
        let init_fat = app.world().get::<sectarii::Body>(parent_e).unwrap().fat;
        app.world_mut().resource_mut::<SimParams>().paused = false;
        for _ in 0..8 {
            app.update();
        }
        assert!(
            app.world().resource::<WorldStats>().eggs_laid >= 1,
            "expected mature high-satiety adult to lay an egg"
        );
        let egg_cnt = app
            .world_mut()
            .query::<&sectarii::Egg>()
            .iter(app.world())
            .count();
        assert!(egg_cnt >= 1, "expected Egg entity in world");
        let after_egg_fat = app.world().get::<sectarii::Body>(parent_e).unwrap().fat;
        assert!(
            after_egg_fat < init_fat && after_egg_fat > 0.0,
            "expected egg-laying to invest fat reserve cleanly, {init_fat} -> {after_egg_fat}"
        );
        // Refill satiety above lipogenesis threshold (1.45) to verify fat storage increases
        app.world_mut().get_mut::<Satiety>(parent_e).unwrap().0 = 1.90;
        app.world_mut().resource_mut::<SimParams>().reproduction_threshold = 2.0;
        for _ in 0..10 {
            app.update();
        }
        let stored_fat = app.world().get::<sectarii::Body>(parent_e).unwrap().fat;
        assert!(
            stored_fat > after_egg_fat,
            "expected lipogenesis to store surplus satiety as fat, {after_egg_fat} -> {stored_fat}"
        );
        let grabbed = app.world().get::<sectarii::Body>(parent_e).unwrap().grabbed;
        assert_eq!(grabbed, Some(food_e), "expected organism to grab food via output[5]");
        let total_phero: f32 = app
            .world()
            .resource::<PheromoneGrid>()
            .cells
            .iter()
            .map(|c| c[0] + c[1] + c[2])
            .sum();
        assert!(
            total_phero > 0.05,
            "expected active pheromone field deposit via output[6], got {total_phero}"
        );

        // Advance past egg incubation to verify hatching as an immature juvenile
        let max_inc = app
            .world_mut()
            .query::<&sectarii::Egg>()
            .iter(app.world())
            .next()
            .unwrap()
            .max_timer;
        let hatch_steps = ((max_inc + 1.0) * SIM_STEP_HZ as f32).ceil() as usize;
        for _ in 0..hatch_steps {
            app.update();
        }
        assert!(
            app.world().resource::<WorldStats>().births >= 1,
            "expected egg to hatch into live juvenile"
        );
        let mut has_juvenile = false;
        let mut q = app.world_mut().query::<(Entity, &sectarii::Body)>();
        for (e, b) in q.iter(app.world()) {
            if e != parent_e && b.maturity < 0.90 {
                has_juvenile = true;
            }
        }
        assert!(has_juvenile, "expected newly hatched juvenile with maturity < 0.90");
    }

    #[test]
    fn test_carnivore_pursues_kills_and_ignores_flora() {
        use rand::SeedableRng;
        let mut app = build_headless_test_app(SimParams {
            initial_population: 0,
            min_population: 0,
            max_food: 0,
            obstacle_count: 0,
            world_half_size: 800.0,
            sim_speed: 1.0,
            static_frame_time: true,
            reproduction_threshold: 2.0,
            carrion_drops: false,
            structures_enabled: false,
            attack_power: 1.0,
            ..SimParams::default()
        });
        app.finish();
        app.cleanup();

        app.update();
        app.world_mut()
            .resource_mut::<NextState<AppState>>()
            .set(AppState::Running);
        app.world_mut().resource_mut::<SimParams>().paused = true;
        app.update();
        clear_world_entities(&mut app);

        let mut rng = rand::rngs::SmallRng::seed_from_u64(777);
        let mut pred_traits = faction::Traits::for_founder_species(3, &mut rng);
        pred_traits.diet = 0.88;
        pred_traits.adult_size = 1.15;
        pred_traits.w_throat = 0.30;
        pred_traits.w_muscle = 0.28;
        pred_traits.normalize_budget();

        let mut prey_traits = faction::Traits::for_founder_species(1, &mut rng);
        prey_traits.diet = 0.05;
        prey_traits.adult_size = 0.65;
        prey_traits.w_armor = 0.05;
        prey_traits.normalize_budget();

        let (pred_key, prey_key) = {
            let world = app.world_mut();
            let mut neat = world.remove_resource::<Neat>().unwrap();
            let mut handlers = world.remove_resource::<Handlers>().unwrap();
            let mut materials = world.remove_resource::<Assets<ColorMaterial>>().unwrap();
            neat.0.agents.clear();
            neat.0.species_table.clear();
            neat.0
                .species_table
                .insert(1, rusty_neat::Species::new(0.0));
            neat.0
                .species_table
                .insert(2, rusty_neat::Species::new(0.0));
            sectarii::ensure_faction_assets(1, &mut handlers, &mut materials);
            sectarii::ensure_faction_assets(2, &mut handlers, &mut materials);

            let template = sectarii::build_template_nn(false);
            let mut pred_nn =
                sectarii::seed_minimal_founder_nn(&template, &pred_traits, &mut neat.0, &mut rng);
            pred_nn.species = 1;
            pred_nn.active = true;
            let pk = neat.0.insert_agent(pred_nn);

            let mut prey_nn = template;
            prey_nn.species = 2;
            prey_nn.active = true;
            let qk = neat.0.insert_agent(prey_nn);

            world.insert_resource(materials);
            world.insert_resource(handlers);
            world.insert_resource(neat);
            (pk, qk)
        };

        app.world_mut()
            .resource_scope(|world, handlers: Mut<Handlers>| {
                let mut cmds = world.commands();
                sectarii::spawn_sectarian_ext(
                    &mut cmds,
                    &handlers,
                    pred_key,
                    1,
                    0,
                    Transform::from_xyz(0.0, 0.0, 0.0),
                    1.2,
                    1.0,
                    1.2,
                    Vec2::ZERO,
                    pred_traits,
                );
                sectarii::spawn_sectarian_ext(
                    &mut cmds,
                    &handlers,
                    prey_key,
                    2,
                    0,
                    Transform::from_xyz(0.0, 64.0, 0.0),
                    0.55,
                    1.0,
                    1.0,
                    Vec2::ZERO,
                    prey_traits,
                );
                food::spawn_food(
                    &mut cmds,
                    &handlers,
                    Vec2::new(0.0, 10.0),
                    1.0,
                    FoodKind::Flora,
                );
                food::spawn_food(
                    &mut cmds,
                    &handlers,
                    Vec2::new(0.0, 24.0),
                    1.0,
                    FoodKind::Flora,
                );
            });
        app.world_mut().flush();

        let (pred_e, prey_e) = {
            let mut q = app.world_mut().query::<(Entity, &Brain)>();
            let mut pe = None;
            let mut qe = None;
            for (e, b) in q.iter(app.world()) {
                if b.key == pred_key {
                    pe = Some(e);
                } else if b.key == prey_key {
                    qe = Some(e);
                }
            }
            (pe.unwrap(), qe.unwrap())
        };
        let flora_ents: Vec<Entity> = app
            .world_mut()
            .query_filtered::<Entity, With<Food>>()
            .iter(app.world())
            .collect();
        assert_eq!(flora_ents.len(), 2);

        app.world_mut().resource_mut::<SimParams>().paused = false;
        let mut killed = false;
        for _ in 0..240 {
            app.update();
            if app.world().resource::<WorldStats>().predation_kills >= 1 {
                killed = true;
                break;
            }
        }
        assert!(killed, "expected carnivore to pursue and kill herbivore");
        assert!(
            app.world().get_entity(prey_e).is_err(),
            "expected slain herbivore to be despawned"
        );
        for fe in flora_ents {
            let fhp = app.world().get::<Hp>(fe).expect("Flora should remain untouched").0;
            assert!(
                (fhp - 1.0).abs() < 1e-4,
                "expected carnivore (diet=0.88) to ignore Flora pellet, got hp={fhp}"
            );
        }
        assert_eq!(
            app.world().get::<Brain>(pred_e).unwrap().food_eaten,
            0.0,
            "carnivore must eat zero Flora pellets"
        );
        let pred_body = app.world().get::<sectarii::Body>(pred_e).unwrap();
        let pred_sat = app.world().get::<Satiety>(pred_e).unwrap().0;
        assert!(
            pred_body.stomach_load > 0.05 && pred_body.stomach_meat_share > 0.8 && pred_sat > 1.0,
            "expected carnivore to ingest & digest meat: stom={:.2}, meat_share={:.2}, sat={:.2}",
            pred_body.stomach_load,
            pred_body.stomach_meat_share,
            pred_sat
        );
    }
}
