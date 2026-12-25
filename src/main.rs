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
mod save;
use save::{LaunchConfig, SaveVault};
mod sectarii;
use sectarii::{Age, Brain, Neat, SectariiPlugin, Sectarian};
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

#[derive(Resource, Clone, Serialize, Deserialize)]
pub struct SimParams {
    pub world_seed: u32,
    pub world_half_size: f32,
    pub sim_speed: f32,
    #[serde(default)]
    pub paused: bool,
    pub max_food: usize,
    pub food_spawn_per_tick: usize,
    pub noise_patchiness: f32,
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
    pub pruning: bool,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_seed: 42,
            world_half_size: 5200.0,
            sim_speed: 2.0,
            paused: false,
            max_food: 2500,
            food_spawn_per_tick: 5,
            noise_patchiness: 1.2,
            obstacle_count: 34,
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
            pruning: false,
        }
    }
}

fn parse_env_bool(key: &str) -> Option<bool> {
    std::env::var(key).ok().and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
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
            p.world_half_size = n.clamp(1500.0, 15000.0);
        }
        if let Ok(v) = std::env::var("SECTARII_SPEED")
            && let Ok(n) = v.trim().parse::<f32>()
        {
            p.sim_speed = n.clamp(0.0, 20.0);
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
        if let Some(b) = parse_env_bool("SECTARII_KIN_SHARING") {
            p.kin_sharing = b;
        }
        if let Some(b) = parse_env_bool("SECTARII_CARRION") {
            p.carrion_drops = b;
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
    pub deaths: usize,
    pub predation_kills: usize,
    pub kin_shares: usize,
    pub structures_built: usize,
    pub ability_uses: usize,
    pub schisms: usize,
    pub elapsed_sim: f32,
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
    pub mat_flora: Option<Handle<ColorMaterial>>,
    pub mat_spore_b: Option<Handle<ColorMaterial>>,
    pub mat_nectar: Option<Handle<ColorMaterial>>,
    pub mat_carrion: Option<Handle<ColorMaterial>>,
}

impl SimParams {
    pub fn is_active(&self) -> bool {
        !self.paused && self.sim_speed > 0.001
    }
}

pub fn sim_active(params: Res<SimParams>) -> bool {
    params.is_active()
}

fn toggle_pause_input_system(
    guard: Res<camera::UiInputGuard>,
    keys: Res<ButtonInput<KeyCode>>,
    mut params: ResMut<SimParams>,
) {
    if guard.keyboard_over_ui {
        return;
    }
    if keys.just_pressed(KeyCode::Space) || keys.just_pressed(KeyCode::KeyP) {
        params.paused = !params.paused;
        if !params.paused && params.sim_speed <= 0.001 {
            params.sim_speed = 1.0;
        }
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

fn sync_physics_speed(
    state: Res<State<AppState>>,
    params: Res<SimParams>,
    mut phys_time: ResMut<Time<Physics>>,
) {
    if *state.get() != AppState::Running || params.paused || params.sim_speed <= 0.001 {
        phys_time.set_relative_speed(0.0);
    } else {
        phys_time.set_relative_speed(params.sim_speed * 1.5);
    }
}

fn hp_system(
    mut commands: Commands,
    params: Res<SimParams>,
    handlers: Res<Handlers>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut entities: Query<
        (Entity, &mut Hp, &Satiety, &Brain, &Transform),
        (With<Sectarian>, Without<Food>, Without<faction::Structure>),
    >,
) {
    for (e, mut hp, satiety, brain, tr) in &mut entities {
        hp.0 = hp.0.clamp(0.0, 2.0);
        if hp.0 <= 0.0 {
            neat.0.remove(&brain.key);
            stats.deaths += 1;
            if params.carrion_drops && satiety.0 > 0.08 {
                spawn_carrion(
                    &mut commands,
                    &handlers,
                    tr.translation.truncate(),
                    satiety.0,
                );
            }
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
        ),
    >,
) {
    for (e, mut hp, mut tr, kind) in &mut foods {
        let max_hp = match kind {
            FoodKind::Flora | FoodKind::SporeB => 1.2,
            FoodKind::Nectar => 2.0,
            FoodKind::Carrion => 1.6,
        };
        if hp.0 > max_hp {
            hp.0 = max_hp;
        }
        if hp.0 <= 0.0 {
            commands.entity(e).despawn();
        } else {
            let s = (0.65 + 0.55 * hp.0).clamp(0.5, 1.6);
            if (s - tr.scale.x).abs() >= 0.04 {
                tr.scale = Vec3::splat(s);
            }
        }
    }
}

fn satiety_system(
    time: Res<Time>,
    params: Res<SimParams>,
    mut stats: ResMut<WorldStats>,
    mut entities: Query<
        (
            &mut Hp,
            &mut Satiety,
            &mut Age,
            &sectarii::SensorSight,
            &faction::Traits,
        ),
        (With<Sectarian>, Without<Food>, Without<faction::Structure>),
    >,
) {
    let dt = time.delta_secs() * params.sim_speed;
    stats.elapsed_sim += dt;
    let met = params.metabolism;
    let pop = entities.iter().len();
    let ratio = pop as f32 / (params.max_population.max(100) as f32 * 0.44);
    let eco_load = if ratio <= 1.0 {
        ratio.clamp(0.50, 1.0)
    } else {
        (ratio * ratio * 1.15).min(4.0)
    };
    entities
        .par_iter_mut()
        .for_each(|(mut hp, mut satiety, mut age, sensor, traits)| {
            age.0 += dt;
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
            let age_mul = 1.0 + ((age.0 - 175.0).max(0.0) * 0.010).min(1.6);
            satiety.0 -= (dt / 88.0)
                * met
                * traits.metabolic_multiplier()
                * pack_mul
                * crowd_mul
                * age_mul
                * eco_load;
            if satiety.0 <= 0.0 {
                hp.0 -= (dt / 18.0) * met;
            }
            satiety.0 = satiety.0.clamp(0.0, 2.0);
        });
}

fn stamina_system(
    time: Res<Time>,
    params: Res<SimParams>,
    mut entities: Query<
        (&mut Stamina, &mut Satiety, &mut Hp, &Brain, &faction::Traits),
        (With<Sectarian>, Without<Food>, Without<faction::Structure>),
    >,
) {
    let dt = time.delta_secs() * params.sim_speed;
    entities
        .par_iter_mut()
        .for_each(|(mut stamina, mut satiety, mut hp, brain, traits)| {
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
        });
}

fn drift_seasons(time: Res<Time>, params: Res<SimParams>, mut world_map: ResMut<WorldMap>) {
    world_map.season_phase += time.delta_secs() * params.sim_speed * 0.008;
}

fn cleanup_world_on_menu(
    mut commands: Commands,
    entities: Query<Entity, With<WorldEntity>>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut stats: ResMut<WorldStats>,
    mut effects: ResMut<faction::VisualEffects>,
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
}

fn configure_sectarii_app(app: &mut App) {
    app.init_state::<AppState>()
        .insert_resource(Time::<Fixed>::from_hz(45.0))
        .insert_resource(Time::<Virtual>::from_max_delta(
            std::time::Duration::from_millis(100),
        ))
        .add_plugins(PhysicsPlugins::default().with_length_unit(10.0))
        .insert_resource(Time::<Physics>::default().with_relative_speed(3.0))
        .insert_resource(SubstepCount(4))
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
        .insert_resource(Handlers::default())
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
        .add_systems(
            Update,
            (
                toggle_pause_input_system.run_if(in_state(AppState::Running)),
                sync_physics_speed,
            )
                .chain(),
        )
        .add_systems(
            FixedUpdate,
            (drift_seasons, satiety_system, stamina_system)
                .chain()
                .before(sectarii::SectariiSimSet)
                .run_if(in_state(AppState::Running))
                .run_if(sim_active),
        )
        .add_systems(
            FixedUpdate,
            (hp_system, food_hp_system)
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
            present_mode: bevy::window::PresentMode::AutoVsync,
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

    #[test]
    fn test_all_schedules_initialize_and_state_transitions() {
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
        app.insert_resource(SimParams::default());

        {
            let mut params = app.world_mut().resource_mut::<SimParams>();
            params.initial_population = 32;
            params.min_population = 8;
            params.max_food = 120;
            params.obstacle_count = 6;
            params.world_half_size = 1500.0;
        }

        app.finish();
        app.cleanup();

        // Validate key game schedules initialize without B0001/B0002 conflicts
        let init_sched = |label_name: &str, res: Result<(), bevy::ecs::schedule::ScheduleBuildError>| {
            res.unwrap_or_else(|e| panic!("schedule {label_name} failed init: {e}"));
        };
        init_sched("PreStartup", app.world_mut().schedule_scope(PreStartup, |w, s| s.initialize(w).map(|_| ())));
        init_sched("Startup", app.world_mut().schedule_scope(Startup, |w, s| s.initialize(w).map(|_| ())));
        init_sched("Update", app.world_mut().schedule_scope(Update, |w, s| s.initialize(w).map(|_| ())));
        init_sched("FixedUpdate", app.world_mut().schedule_scope(FixedUpdate, |w, s| s.initialize(w).map(|_| ())));
        init_sched("FixedPostUpdate", app.world_mut().schedule_scope(FixedPostUpdate, |w, s| s.initialize(w).map(|_| ())));
        init_sched("PostUpdate", app.world_mut().schedule_scope(PostUpdate, |w, s| s.initialize(w).map(|_| ())));
        init_sched(
            "OnEnter(StartMenu)",
            app.world_mut().schedule_scope(OnEnter(AppState::StartMenu), |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "OnEnter(Running)",
            app.world_mut().schedule_scope(OnEnter(AppState::Running), |w, s| s.initialize(w).map(|_| ())),
        );
        init_sched(
            "EguiPrimaryContextPass",
            app.world_mut().schedule_scope(bevy_egui::EguiPrimaryContextPass, |w, s| s.initialize(w).map(|_| ())),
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

        assert!(sect_cnt >= 16, "expected Sectarian entities spawned, got {sect_cnt}");
        assert!(food_cnt >= 100, "expected Food entities spawned, got {food_cnt}");
        assert!(obs_cnt > 0, "expected Obstacle entities spawned, got {obs_cnt}");
    }

    #[test]
    fn test_long_run_population_regrowth_perf() {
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
        app.insert_resource(SimParams::default());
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
            if tick >= 15 && ms > max_tick_ms {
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
        eprintln!(
            "{ticks}-tick stress: avg={avg_ms:.2} ms/frame, max={max_tick_ms:.2} ms, min_pop={min_pop}, max_pop={max_pop}, final_pop={final_pop}, avg_crowd={avg_crowd:.2}, births={births}, deaths={deaths}, kills={kills}, shares={shares}, structs={structs_built}, abilities={abil_uses}, sim_time={elapsed_sim:.1}s"
        );

        assert!(final_pop > 0, "population went extinct unexpectedly");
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
        assert!(shares > 0, "expected kin cooperation shares during run");
        assert!(abil_uses > 0, "expected special ability uses during run");
        assert!(structs_built > 0, "expected structures built during run");
        #[cfg(not(debug_assertions))]
        {
            assert!(avg_ms < 5.0, "release avg frame time too slow: {avg_ms:.2} ms");
            assert!(max_tick_ms < 40.0, "release max frame spike too high: {max_tick_ms:.2} ms");
        }
    }

    #[test]
    fn test_pause_hotkey_toggles_sim_active() {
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
        app.insert_resource(SimParams::default());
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

        send_space(&mut app, bevy::input::ButtonState::Pressed);
        app.update();
        send_space(&mut app, bevy::input::ButtonState::Released);
        app.update();
        assert!(!app.world().resource::<SimParams>().paused);
        assert!(app.world().resource::<SimParams>().is_active());
    }

    #[test]
    fn test_venom_strike_lethal_kill_does_not_panic() {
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
        app.insert_resource(SimParams {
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
        let existing: Vec<Entity> = app
            .world_mut()
            .query_filtered::<Entity, With<WorldEntity>>()
            .iter(app.world())
            .collect();
        for e in existing {
            app.world_mut().despawn(e);
        }

        let make_venom_nn = |species: usize| {
            let mut nn = sectarii::build_template_nn(false);
            let mut c = rusty_neat::Connection::new(
                rusty_neat::NodeKey::new(0, 0),
                rusty_neat::NodeKey::new(20, 0),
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
            neat.0.species_table.insert(101, rusty_neat::Species::new(0.0));
            neat.0.species_table.insert(102, rusty_neat::Species::new(0.0));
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
        };
        let specs = [
            (keys[0], 101usize, Vec2::new(0.0, 0.0), 1.2f32, 1.0f32),
            (keys[1], 102usize, Vec2::new(0.0, 12.0), 0.10, 0.0),
            (keys[2], 101usize, Vec2::new(300.0, 0.0), 1.2, 1.0),
            (keys[3], 102usize, Vec2::new(300.0, 14.0), 0.20, 0.0),
        ];

        let mut spawned = Vec::new();
        app.world_mut().resource_scope(|world, handlers: Mut<Handlers>| {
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
        for _ in 0..40 {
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
        app.insert_resource(SimParams {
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
                    assert_eq!(orig, sp.0, "entity {e:?} switched clan from {orig} to {}", sp.0);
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
        proto.connections.push((
            999,
            {
                let mut c = rusty_neat::Connection::new(
                    rusty_neat::NodeKey::new(1, 0),
                    rusty_neat::NodeKey::new(17, 0),
                    false,
                );
                c.plasticity = 0.004;
                c
            },
        ));
        sectarii::scrub_micro_plasticity(&mut proto);
        assert_eq!(proto.connections.last().unwrap().1.plasticity, 0.0);
    }
}
