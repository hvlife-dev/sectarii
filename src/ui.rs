use std::collections::{HashMap, VecDeque};

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    ecs::system::SystemParam,
    prelude::*,
    window::PrimaryWindow,
};
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};
use rand::RngExt;
use rusty_neat::{
    Genre, LayoutEdge, NN, NodeKey, RgbaColor, chop_dashed_2d, chop_polyline_dashed_2d,
};

use crate::{
    AppState, Handlers, Hp, SIM_STEP_HZ, Satiety, SimParams, SimStepMetrics, Stamina, WorldStats,
    camera::{CameraController, CameraMode, MainCamera, SelectionState, UiInputGuard},
    faction::{AbilityState, Structure, StructureKind, Traits, draw_effects_gizmos},
    food::{Food, FoodKind},
    pheromone::{PheromoneGrid, draw_pheromone_plumes},
    save::{
        LaunchConfig, SaveVault, build_saved_faction, save_ecosystem_to_disk, save_faction_to_disk,
    },
    sectarii::{
        Age, Body, Brain, Egg, Neat, SIGHT_CIRCLE_R, SIGHT_CONE_HALF_W, SIGHT_CONE_LEN, Sectarian,
        SensorSight, Species, TOUCH_RADIUS, describe_node_key, faction_color_rgb,
    },
    world::WorldMap,
};

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FrameTimeDiagnosticsPlugin::default())
            .insert_resource(SelectionState::default())
            .insert_resource(HistoryPlot::default())
            .insert_resource(MenuUiState::default())
            .insert_resource(BrainExplorerState::default())
            .add_systems(OnEnter(AppState::Running), reset_ui_on_enter)
            .add_systems(
                FixedUpdate,
                sample_history
                    .after(crate::sectarii::SectariiSimSet)
                    .run_if(in_state(AppState::Running))
                    .run_if(crate::sim_active),
            )
            .add_systems(
                Update,
                (
                    hover_and_pick_system,
                    draw_sensor_ranges_gizmos,
                    draw_effects_gizmos,
                    draw_pheromones_and_grabs_gizmos,
                )
                    .chain()
                    .run_if(in_state(AppState::Running)),
            )
            .add_systems(
                EguiPrimaryContextPass,
                start_menu_ui.run_if(in_state(AppState::StartMenu)),
            )
            .add_systems(
                EguiPrimaryContextPass,
                running_ui.run_if(in_state(AppState::Running)),
            );
    }
}

#[derive(Resource)]
struct BrainExplorerState {
    open: bool,
    zoom: f32,
    pan: egui::Vec2,
    focused_node: Option<NodeKey>,
    hide_unwired_inputs: bool,
    show_labels: bool,
    min_weight: f32,
}

impl Default for BrainExplorerState {
    fn default() -> Self {
        Self {
            open: false,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            focused_node: None,
            hide_unwired_inputs: true,
            show_labels: true,
            min_weight: 0.0,
        }
    }
}

fn update_ui_input_guard(
    ctx: &egui::Context,
    guard: &mut UiInputGuard,
    rects: &[egui::Rect],
) {
    let pointer_in_any = ctx.input(|i| {
        i.pointer
            .interact_pos()
            .or_else(|| i.pointer.hover_pos())
            .is_some_and(|p| rects.iter().any(|r| r.contains(p)))
    });
    guard.pointer_over_ui =
        pointer_in_any || ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    guard.keyboard_over_ui = ctx.egui_wants_keyboard_input();
}

#[derive(Resource)]
struct MenuUiState {
    tab_load: bool,
    selected_factions: Vec<bool>,
    only_seeded: bool,
    eco_save_name: String,
    show_pheromones: bool,
}

impl Default for MenuUiState {
    fn default() -> Self {
        Self {
            tab_load: false,
            selected_factions: Vec::new(),
            only_seeded: false,
            eco_save_name: "eco_1".to_string(),
            show_pheromones: true,
        }
    }
}

fn draw_pheromones_and_grabs_gizmos(
    mut gizmos: Gizmos,
    params: Res<SimParams>,
    menu: Res<MenuUiState>,
    ctrl: Res<CameraController>,
    phero: Res<PheromoneGrid>,
    sectarii: Query<(&Transform, &Body), With<Sectarian>>,
    tfs: Query<&Transform>,
) {
    let half = params.world_half_size;
    if menu.show_pheromones {
        draw_pheromone_plumes(&mut gizmos, &phero, half, ctrl.pos, ctrl.scale);
    }
    let tether_col = Color::srgba(0.98, 0.85, 0.35, 0.72);
    for (tf, body) in &sectarii {
        if let Some(target) = body.grabbed
            && let Ok(ttf) = tfs.get(target)
        {
            let p = tf.translation.truncate();
            let d = crate::world::torus_delta(p, ttf.translation.truncate(), half);
            if d.length_squared() <= 72.0 * 72.0 {
                gizmos.line_2d(p, p + d, tether_col);
            }
        }
    }
}

#[derive(Resource)]
pub struct HistoryPlot {
    timer: Timer,
    total_pop: VecDeque<f32>,
    food_count: VecDeque<f32>,
    faction_counts: HashMap<usize, VecDeque<f32>>,
    show_factions: bool,
    samples: usize,
}

impl Default for HistoryPlot {
    fn default() -> Self {
        Self {
            timer: Timer::from_seconds(1.0, TimerMode::Repeating),
            total_pop: VecDeque::with_capacity(240),
            food_count: VecDeque::with_capacity(240),
            faction_counts: HashMap::new(),
            show_factions: false,
            samples: 0,
        }
    }
}

const MAX_HISTORY: usize = 240;

fn reset_ui_on_enter(
    mut sel: ResMut<SelectionState>,
    mut hist: ResMut<HistoryPlot>,
    mut ctrl: ResMut<CameraController>,
) {
    *sel = SelectionState::default();
    *hist = HistoryPlot::default();
    ctrl.reset_for_new_world();
}

fn push_capped(q: &mut VecDeque<f32>, val: f32) {
    if q.len() >= MAX_HISTORY {
        q.pop_front();
    }
    q.push_back(val);
}

fn sample_history(
    time: Res<Time>,
    neat: Res<Neat>,
    foods: Query<&Food>,
    mut hist: ResMut<HistoryPlot>,
) {
    if !hist.timer.tick(time.delta()).just_finished() {
        return;
    }
    hist.samples += 1;
    let pop = neat.0.agents.len() as f32;
    let food = foods.iter().len() as f32;
    push_capped(&mut hist.total_pop, pop);
    push_capped(&mut hist.food_count, food);

    let cur_len = hist.total_pop.len();
    for (&sid, sp) in &neat.0.species_table {
        let entry = hist.faction_counts.entry(sid).or_insert_with(|| {
            let mut d = VecDeque::with_capacity(MAX_HISTORY);
            for _ in 0..cur_len.saturating_sub(1) {
                d.push_back(0.0);
            }
            d
        });
        push_capped(entry, sp.size as f32);
    }
    for (sid, q) in hist.faction_counts.iter_mut() {
        if !neat.0.species_table.contains_key(sid) {
            push_capped(q, 0.0);
        }
    }
    hist.faction_counts
        .retain(|_, q| q.iter().any(|&v| v > 0.0));
}

fn hover_and_pick_system(
    guard: Res<UiInputGuard>,
    params: Res<SimParams>,
    mouse: Res<ButtonInput<MouseButton>>,
    window_q: Query<&Window, With<PrimaryWindow>>,
    camera_q: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    sectarii: Query<(Entity, &Transform, &Brain), With<Sectarian>>,
    mut sel: ResMut<SelectionState>,
    mut ctrl: ResMut<CameraController>,
) {
    if guard.pointer_over_ui {
        sel.hovered_entity = None;
        return;
    }
    let (Ok(window), Ok((camera, cam_gt))) = (window_q.single(), camera_q.single()) else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        sel.hovered_entity = None;
        return;
    };
    let Ok(ray) = camera.viewport_to_world(cam_gt, cursor) else {
        return;
    };
    let half = params.world_half_size;
    let world_pos = crate::world::wrap_pos(ray.origin.truncate(), half);
    let pick_radius = (85.0 * ctrl.scale.max(0.6)).clamp(45.0, 260.0);

    let closest = sectarii
        .iter()
        .map(|(e, tf, b)| {
            (
                e,
                b.key,
                crate::world::torus_delta(tf.translation.truncate(), world_pos, half).length(),
            )
        })
        .filter(|&(_, _, d)| d <= pick_radius)
        .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    sel.hovered_entity = closest.map(|(e, _, _)| e);

    let clicked = (mouse.just_released(MouseButton::Left) && ctrl.drag_moved_px < 6.0)
        || mouse.just_pressed(MouseButton::Right);

    if clicked && let Some((e, key, _)) = closest {
        sel.selected_entity = Some(e);
        sel.selected_key = Some(key);
        if ctrl.mode == CameraMode::FollowSelected {
            ctrl.recenter_leash();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_entity_ranges(
    gizmos: &mut Gizmos,
    pos: Vec2,
    rot: Quat,
    sight_mul: f32,
    cone_col: Color,
    circle_col: Color,
    touch_col: Color,
    sensor: Option<&SensorSight>,
    draw_targets: bool,
) {
    let tip_l = pos
        + (rot
            * Vec3::new(
                -SIGHT_CONE_HALF_W * sight_mul,
                SIGHT_CONE_LEN * sight_mul,
                0.0,
            ))
        .truncate();
    let tip_r = pos
        + (rot
            * Vec3::new(
                SIGHT_CONE_HALF_W * sight_mul,
                SIGHT_CONE_LEN * sight_mul,
                0.0,
            ))
        .truncate();

    gizmos.line_2d(pos, tip_l, cone_col);
    gizmos.line_2d(pos, tip_r, cone_col);
    gizmos.line_2d(tip_l, tip_r, cone_col);

    gizmos.circle_2d(pos, SIGHT_CIRCLE_R * sight_mul, circle_col);
    gizmos.circle_2d(pos, TOUCH_RADIUS, touch_col);

    if draw_targets && let Some(s) = sensor {
        if let Some(ft) = s.food_target {
            gizmos.line_2d(pos, ft, Color::srgba(0.25, 0.95, 0.55, 0.72));
            gizmos.circle_2d(ft, 6.0, Color::srgba(0.25, 0.95, 0.55, 0.85));
        }
        if let Some(kt) = s.kin_target {
            gizmos.line_2d(pos, kt, Color::srgba(0.35, 0.75, 1.0, 0.65));
            gizmos.circle_2d(kt, 7.0, Color::srgba(0.35, 0.75, 1.0, 0.80));
        }
        if let Some(rt) = s.rival_target {
            gizmos.line_2d(pos, rt, Color::srgba(1.0, 0.35, 0.32, 0.78));
            gizmos.circle_2d(rt, 8.0, Color::srgba(1.0, 0.35, 0.32, 0.90));
        }
        if let Some(st) = s.struct_target {
            let scol = Color::srgba(0.35, 0.95, 0.92, 0.72);
            for [a, b] in chop_dashed_2d((pos.x, pos.y), (st.x, st.y), 8.0, 6.0) {
                gizmos.line_2d(Vec2::new(a.0, a.1), Vec2::new(b.0, b.1), scol);
            }
            gizmos.circle_2d(st, 11.0, scol);
        }
    }
}

fn draw_sensor_ranges_gizmos(
    mut gizmos: Gizmos,
    sel: Res<SelectionState>,
    handlers: Res<Handlers>,
    sectarii: Query<(&Transform, &Brain, &Species, &SensorSight, &Traits), With<Sectarian>>,
) {
    // 1. Hovered preview ranges
    if let Some(he) = sel.hovered_entity
        && Some(he) != sel.selected_entity
        && let Ok((tf, _, _, sensor, traits)) = sectarii.get(he)
    {
        let pos = tf.translation.truncate();
        gizmos.circle_2d(pos, 13.5, Color::srgba(0.75, 0.92, 1.0, 0.55));
        draw_entity_ranges(
            &mut gizmos,
            pos,
            tf.rotation,
            traits.sight_multiplier(),
            Color::srgba(0.65, 0.88, 1.0, 0.28),
            Color::srgba(0.65, 0.88, 1.0, 0.24),
            Color::srgba(1.0, 0.85, 0.45, 0.45),
            Some(sensor),
            false,
        );
    }

    // 2. Selected active entity ranges + target locks
    if let Some(se) = sel.selected_entity
        && let Ok((tf, brain, sp, sensor, traits)) = sectarii.get(se)
    {
        let pos = tf.translation.truncate();
        let rgb = handlers
            .color_sectarii
            .get(&sp.0)
            .copied()
            .unwrap_or_else(|| faction_color_rgb(sp.0));
        let fcol = Color::srgba(
            rgb[0] as f32 / 255.0,
            rgb[1] as f32 / 255.0,
            rgb[2] as f32 / 255.0,
            0.55,
        );
        let social = brain.last_outputs[2];
        let touch_col = if social < -0.15 {
            Color::srgba(0.25, 0.92, 0.65, 0.90)
        } else if social > 0.25 {
            Color::srgba(1.0, 0.28, 0.30, 0.90)
        } else {
            Color::srgba(1.0, 0.82, 0.32, 0.85)
        };

        gizmos.circle_2d(pos, 15.0, Color::srgba(1.0, 0.92, 0.28, 0.95));
        draw_entity_ranges(
            &mut gizmos,
            pos,
            tf.rotation,
            traits.sight_multiplier(),
            fcol,
            fcol.with_alpha(0.42),
            touch_col,
            Some(sensor),
            true,
        );
    }
}

fn start_menu_ui(
    mut contexts: EguiContexts,
    mut guard: ResMut<UiInputGuard>,
    mut params: ResMut<SimParams>,
    mut launch: ResMut<LaunchConfig>,
    mut vault: ResMut<SaveVault>,
    mut menu: ResMut<MenuUiState>,
    mut next_state: ResMut<NextState<AppState>>,
) -> Result {
    let ctx = contexts.ctx_mut()?;

    if menu.selected_factions.len() != vault.factions.len() {
        menu.selected_factions = vec![false; vault.factions.len()];
    }

    let win_resp = egui::Window::new("Sectarii — Neuroevolution Ecosystem")
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .collapsible(false)
        .resizable(false)
        .default_width(540.0)
        .show(ctx, |ui| {
            ui.visuals_mut().dark_mode = true;
            ui.horizontal(|ui| {
                if ui.selectable_label(!menu.tab_load, "New World").clicked() {
                    menu.tab_load = false;
                }
                if ui.selectable_label(menu.tab_load, "Load Ecosystem").clicked() {
                    menu.tab_load = true;
                    vault.refresh();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Refresh Saves").clicked() {
                        vault.refresh();
                    }
                });
            });
            ui.separator();

            if !menu.tab_load {
                ui.horizontal(|ui| {
                    ui.label("World Seed:");
                    ui.add(egui::DragValue::new(&mut params.world_seed).speed(1))
                        .on_hover_text("Seed for the periodic 4D Perlin archipelago and reef placement.");
                    if ui.button("Random").clicked() {
                        let mut rng = rand::rng();
                        params.world_seed = rng.random_range(1..999_999);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut params.world_half_size, 3000.0..=24000.0)
                        .text("World Size (Half)"),
                )
                .on_hover_text("Half-width/height of the toroidal map. 10400 = 20,800x20,800 (4x legacy area).");
                ui.add(
                    egui::Slider::new(&mut params.initial_population, 100..=1500)
                        .text("Initial Population"),
                )
                .on_hover_text("Total founder organisms distributed across initial clans.");
                ui.add(
                    egui::Slider::new(&mut params.max_population, 200..=2500)
                        .text("Max Population"),
                )
                .on_hover_text("Global carrying capacity including incubating eggs.");
                ui.add(
                    egui::Slider::new(&mut params.target_factions, 2..=18)
                        .text("Target Factions"),
                )
                .on_hover_text("Initial number of distinct birth-locked founder clans.");
                ui.add(
                    egui::Slider::new(&mut params.max_food, 500..=8000)
                        .text("Max Food"),
                )
                .on_hover_text("Global cap on Flora, Nectar, and Carrion pellets.");
                ui.add(
                    egui::Slider::new(&mut params.noise_patchiness, 0.3..=2.5)
                        .text("Perlin Patchiness"),
                )
                .on_hover_text("Contrast of fertility gradients across islands.");
                ui.add(
                    egui::Slider::new(&mut params.island_separation, 0.0..=0.85)
                        .text("Island Void"),
                )
                .on_hover_text("Sea-level threshold separating fertile islands with barren Abyssal Void.");
                ui.add(
                    egui::Slider::new(&mut params.obstacle_count, 0..=80)
                        .text("Reef Obstacles"),
                )
                .on_hover_text("Static basalt reef colliders scattered across the torus.");
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut params.kin_sharing, "Kin Cooperation")
                        .on_hover_text("Allows clanmates to share satiety/energy and repair allied structures.");
                    ui.checkbox(&mut params.plasticity, "Hebbian Plasticity")
                        .on_hover_text("Enables lifetime neuromodulated fast-weight learning on plastic synapses.");
                    ui.checkbox(&mut params.auto_prune, "Auto-Prune")
                        .on_hover_text("Continuously removes fossil/dead edges and redundant linear relay nodes with no brain-size ceiling.");
                    ui.checkbox(&mut params.carrion_drops, "Carrion")
                        .on_hover_text("Dead organisms drop biomass-proportional meat chunks.");
                    ui.checkbox(&mut params.structures_enabled, "Structures")
                        .on_hover_text("Allows clans to build Bio-Walls, Mycelium Farms, and Pheromone Hives.");
                    ui.checkbox(&mut params.static_frame_time, "Static Frame Time")
                        .on_hover_text("Steps exact fixed 1/45s increments per frame regardless of CPU speed.");
                });

                ui.separator();
                ui.label(format!(
                    "Pre-saved Factions to Seed ({} available in saves/factions/):",
                    vault.factions.len()
                ));
                egui::ScrollArea::vertical()
                    .max_height(140.0)
                    .show(ui, |ui| {
                        if vault.factions.is_empty() {
                            ui.weak("No saved factions yet. Export any faction during a run to seed it here.");
                        }
                        for (idx, (label, _, fac)) in vault.factions.iter().enumerate() {
                            ui.horizontal(|ui| {
                                let col = egui::Color32::from_rgb(
                                    fac.color[0],
                                    fac.color[1],
                                    fac.color[2],
                                );
                                ui.checkbox(&mut menu.selected_factions[idx], "");
                                ui.colored_label(col, "■");
                                ui.label(format!(
                                    "{label}  (best fit {:.1}, orig pop {})",
                                    fac.best_fitness, fac.total_pop
                                ));
                            });
                        }
                    });
                if menu.selected_factions.iter().any(|&b| b) {
                    ui.checkbox(
                        &mut menu.only_seeded,
                        "Only spawn selected factions (disable random founders)",
                    );
                }

                ui.add_space(8.0);
                if ui
                    .button(egui::RichText::new("  Launch Ecosystem  ").size(16.0))
                    .clicked()
                {
                    let seed_factions = vault
                        .factions
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| menu.selected_factions.get(*i).copied().unwrap_or(false))
                        .map(|(_, (_, _, f))| f.clone())
                        .collect();
                    *launch = LaunchConfig::Fresh {
                        seed_factions,
                        only_seeded: menu.only_seeded,
                    };
                    next_state.set(AppState::Running);
                }
            } else {
                ui.label(format!(
                    "Saved Ecosystems ({} in saves/ecosystems/):",
                    vault.ecosystems.len()
                ));
                let mut load_target = None;
                egui::ScrollArea::vertical()
                    .max_height(240.0)
                    .show(ui, |ui| {
                        if vault.ecosystems.is_empty() {
                            ui.weak("No saved ecosystems yet. Use 'Save Eco' during a simulation.");
                        }
                        for (idx, (label, _, eco)) in vault.ecosystems.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!(
                                    "{label}  |  seed {}  |  {} factions  |  pop {}",
                                    eco.params.world_seed,
                                    eco.factions.len(),
                                    eco.factions.iter().map(|f| f.total_pop).sum::<usize>()
                                ));
                                if ui.button("Load").clicked() {
                                    load_target = Some(idx);
                                }
                            });
                        }
                    });
                if let Some(idx) = load_target {
                    let eco = vault.ecosystems[idx].2.clone();
                    *params = eco.params.clone();
                    *launch = LaunchConfig::LoadedEcosystem(eco);
                    next_state.set(AppState::Running);
                }
            }

            if !vault.status_msg.is_empty() {
                ui.separator();
                ui.weak(&vault.status_msg);
            }
        });

    let rects: Vec<egui::Rect> = win_resp.iter().map(|r| r.response.rect).collect();
    update_ui_input_guard(ctx, &mut guard, &rects);

    Ok(())
}

struct FactionSummary {
    id: usize,
    color: [u8; 3],
    pop: usize,
    best_fit: f32,
    avg_fit: f32,
    max_gen: usize,
    avg_traits: Traits,
    doctrine: &'static str,
    shares_total: f32,
    kills_total: usize,
    structs: (usize, usize, usize),
    rep_entity: Option<Entity>,
    rep_key: usize,
    rep_pos: Vec2,
}

#[derive(SystemParam)]
struct RunningUiRes<'w> {
    diagnostics: Res<'w, DiagnosticsStore>,
    guard: ResMut<'w, UiInputGuard>,
    ctrl: ResMut<'w, CameraController>,
    sel: ResMut<'w, SelectionState>,
    params: ResMut<'w, SimParams>,
    metrics: ResMut<'w, SimStepMetrics>,
    stats: Res<'w, WorldStats>,
    world_map: Res<'w, WorldMap>,
    neat: Res<'w, Neat>,
    handlers: Res<'w, Handlers>,
    hist: ResMut<'w, HistoryPlot>,
    vault: ResMut<'w, SaveVault>,
    menu: ResMut<'w, MenuUiState>,
    explorer: ResMut<'w, BrainExplorerState>,
    next_state: ResMut<'w, NextState<AppState>>,
}

fn running_ui(
    mut contexts: EguiContexts,
    mut r: RunningUiRes,
    foods: Query<&FoodKind, With<Food>>,
    structures: Query<&Structure>,
    eggs_q: Query<&Egg>,
    sectarii: Query<
        (
            Entity,
            &Transform,
            &Brain,
            &Species,
            &Hp,
            &Satiety,
            &Stamina,
            &Age,
            &SensorSight,
            &Traits,
            &AbilityState,
            &Body,
        ),
        With<Sectarian>,
    >,
) -> Result {
    let ctx = contexts.ctx_mut()?;

    let diagnostics = &r.diagnostics;
    let ctrl = &mut r.ctrl;
    let sel = &mut r.sel;
    let params = &mut r.params;
    let metrics = &mut r.metrics;
    let stats = &r.stats;
    let world_map = &r.world_map;
    let neat = &r.neat;
    let handlers = &r.handlers;
    let hist = &mut r.hist;
    let vault = &mut r.vault;
    let menu = &mut r.menu;
    let explorer = &mut r.explorer;
    let next_state = &mut r.next_state;

    // Count food by trophic niche
    let (mut flora_n, mut nectar_n, mut carrion_n) = (0usize, 0usize, 0usize);
    for k in &foods {
        match k {
            FoodKind::Flora => flora_n += 1,
            FoodKind::Nectar => nectar_n += 1,
            FoodKind::Carrion => carrion_n += 1,
        }
    }

    // Count structures globally and per-faction
    let (mut wall_n, mut farm_n, mut hive_n) = (0usize, 0usize, 0usize);
    let mut f_structs: HashMap<usize, (usize, usize, usize)> = HashMap::new();
    for st in &structures {
        let entry = f_structs.entry(st.species).or_insert((0, 0, 0));
        match st.kind {
            StructureKind::Wall => {
                wall_n += 1;
                entry.0 += 1;
            }
            StructureKind::Farm => {
                farm_n += 1;
                entry.1 += 1;
            }
            StructureKind::Hive => {
                hive_n += 1;
                entry.2 += 1;
            }
        }
    }

    struct FactionAcc {
        pop: usize,
        best_fit: f32,
        sum_fit: f32,
        max_gen: usize,
        sum_traits: [f32; 5],
        sum_organs: [f32; 6],
        sum_diet: f32,
        sum_adult_size: f32,
        sum_phero: f32,
        shares_total: f32,
        kills_total: usize,
        rep_entity: Option<Entity>,
        rep_key: usize,
        rep_pos: Vec2,
    }

    // Aggregate per-faction stats + find individual & hovered data
    let mut f_acc: HashMap<usize, FactionAcc> = HashMap::new();
    let mut trait_map: HashMap<usize, Traits> = HashMap::new();
    let mut best_overall: Option<(Entity, usize, f32)> = None;
    let (mut herb_n, mut omni_n, mut carn_n) = (0usize, 0usize, 0usize);

    for (e, tf, brain, sp, _, _, _, _, _, traits, _, _) in &sectarii {
        if traits.diet < 0.34 {
            herb_n += 1;
        } else if traits.diet < 0.67 {
            omni_n += 1;
        } else {
            carn_n += 1;
        }
        trait_map.insert(brain.key, *traits);
        let fit = neat
            .0
            .agents
            .get(&brain.key)
            .map(|a| a.fitness)
            .unwrap_or(0.0);
        if best_overall.map_or(true, |(_, _, bf)| fit > bf) {
            best_overall = Some((e, brain.key, fit));
        }
        let ent = f_acc.entry(sp.0).or_insert(FactionAcc {
            pop: 0,
            best_fit: 0.0,
            sum_fit: 0.0,
            max_gen: 0,
            sum_traits: [0.0; 5],
            sum_organs: [0.0; 6],
            sum_diet: 0.0,
            sum_adult_size: 0.0,
            sum_phero: 0.0,
            shares_total: 0.0,
            kills_total: 0,
            rep_entity: None,
            rep_key: 0,
            rep_pos: Vec2::ZERO,
        });
        ent.pop += 1;
        ent.sum_fit += fit;
        if fit >= ent.best_fit {
            ent.best_fit = fit;
            ent.rep_entity = Some(e);
            ent.rep_key = brain.key;
            ent.rep_pos = tf.translation.truncate();
        }
        if brain.generation > ent.max_gen {
            ent.max_gen = brain.generation;
        }
        ent.sum_traits[0] += traits.physique;
        ent.sum_traits[1] += traits.weapon;
        ent.sum_traits[2] += traits.craft;
        ent.sum_traits[3] += traits.social;
        ent.sum_traits[4] += traits.sense;
        ent.sum_organs[0] += traits.w_stomach;
        ent.sum_organs[1] += traits.w_muscle;
        ent.sum_organs[2] += traits.w_armor;
        ent.sum_organs[3] += traits.w_throat;
        ent.sum_organs[4] += traits.w_womb;
        ent.sum_organs[5] += traits.w_fat;
        ent.sum_diet += traits.diet;
        ent.sum_adult_size += traits.adult_size;
        ent.sum_phero += traits.phero_channel;
        ent.shares_total += brain.kin_shared;
        ent.kills_total += brain.kills;
    }

    let mut factions: Vec<FactionSummary> = f_acc
        .into_iter()
        .map(|(id, acc)| {
            let n = acc.pop.max(1) as f32;
            let avg_traits = Traits {
                physique: acc.sum_traits[0] / n,
                weapon: acc.sum_traits[1] / n,
                craft: acc.sum_traits[2] / n,
                social: acc.sum_traits[3] / n,
                sense: acc.sum_traits[4] / n,
                w_stomach: acc.sum_organs[0] / n,
                w_muscle: acc.sum_organs[1] / n,
                w_armor: acc.sum_organs[2] / n,
                w_throat: acc.sum_organs[3] / n,
                w_womb: acc.sum_organs[4] / n,
                w_fat: acc.sum_organs[5] / n,
                diet: acc.sum_diet / n,
                adult_size: acc.sum_adult_size / n,
                phero_channel: acc.sum_phero / n,
            };
            let color = handlers
                .color_sectarii
                .get(&id)
                .copied()
                .unwrap_or_else(|| faction_color_rgb(id));
            FactionSummary {
                id,
                color,
                pop: acc.pop,
                best_fit: acc.best_fit,
                avg_fit: acc.sum_fit / n,
                max_gen: acc.max_gen,
                doctrine: avg_traits.doctrine_label(),
                avg_traits,
                shares_total: acc.shares_total,
                kills_total: acc.kills_total,
                structs: f_structs.get(&id).copied().unwrap_or((0, 0, 0)),
                rep_entity: acc.rep_entity,
                rep_key: acc.rep_key,
                rep_pos: acc.rep_pos,
            }
        })
        .collect();
    factions.sort_by(|a, b| b.pop.cmp(&a.pop).then_with(|| a.id.cmp(&b.id)));

    // Resolve inspected individual (only auto-fall back if FollowBest or nothing selected)
    if (sel.selected_entity.is_none() || ctrl.mode == CameraMode::FollowBest)
        && let Some((be, bk, _)) = best_overall
    {
        if ctrl.mode == CameraMode::FollowBest {
            if let Some(fe) = ctrl.followed_best {
                if let Ok((_, _, br, _, _, _, _, _, _, _, _, _)) = sectarii.get(fe) {
                    sel.selected_entity = Some(fe);
                    sel.selected_key = Some(br.key);
                }
            } else {
                sel.selected_entity = Some(be);
                sel.selected_key = Some(bk);
            }
        } else if sel.selected_entity.is_none() {
            sel.selected_entity = Some(be);
            sel.selected_key = Some(bk);
        }
    }

    let inspected = sel.selected_entity.and_then(|e| sectarii.get(e).ok());
    let hovered_detail = sel
        .hovered_entity
        .and_then(|e| sectarii.get(e).ok());
    let hovered_info = hovered_detail
        .map(|(_, _, b, sp, hp, _, _, _, _, _, _, _)| (b.key, sp.0, hp.0));

    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);

    let mut viewport_ui = egui::Ui::new(
        ctx.clone(),
        "viewport".into(),
        egui::UiBuilder::new()
            .layer_id(egui::LayerId::background())
            .max_rect(ctx.viewport_rect()),
    );

    let panel_resp = egui::Panel::left("sectarii_panel")
        .exact_size(404.0)
        .resizable(false)
        .show(&mut viewport_ui, |ui| {
            ui.visuals_mut().dark_mode = true;
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let inner_w = (ui.available_width() - 6.0).max(260.0);
                    ui.set_max_width(inner_w);
                    let col_w = ((inner_w - 10.0) * 0.5).max(120.0);

                    // --- 1. WORLD & PARAMS READOUT ---
                    ui.horizontal(|ui| {
                        ui.heading("World & Params");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Menu").clicked() {
                                next_state.set(AppState::StartMenu);
                            }
                        });
                    });

                    let total_pop = sectarii.iter().len();
                    let egg_cnt = eggs_q.iter().len();
                    egui::Grid::new("world_readout_grid")
                        .num_columns(2)
                        .spacing([8.0, 2.0])
                        .max_col_width(col_w)
                        .show(ui, |ui| {
                            ui.label(format!(
                                "Pop: {}/{} (+{} eggs)",
                                total_pop, params.max_population, egg_cnt
                            ))
                            .on_hover_text("Living organisms / global carrying capacity (+ incubating eggs).");
                            ui.label(format!(
                                "Clans: {} (schism {:.2})",
                                factions.len(),
                                params.schism_threshold
                            ))
                            .on_hover_text("Active birth-locked clans. Populous diverged lineages can bud a new clan above the schism distance.");
                            ui.end_row();
                            ui.label(format!(
                                "Food: {} (Fl:{} Nc:{} Cr:{})",
                                flora_n + nectar_n + carrion_n,
                                flora_n,
                                nectar_n,
                                carrion_n
                            ))
                            .on_hover_text("Total food pellets: Emerald Flora (Fl), mineral Nectar (Nc), and meat Carrion (Cr).");
                            ui.horizontal(|ui| {
                                ui.label("Diet");
                                ui.colored_label(
                                    egui::Color32::from_rgb(72, 232, 142),
                                    format!("H:{herb_n}"),
                                );
                                ui.colored_label(
                                    egui::Color32::from_rgb(235, 200, 96),
                                    format!("O:{omni_n}"),
                                );
                                ui.colored_label(
                                    egui::Color32::from_rgb(245, 96, 96),
                                    format!("C:{carn_n}"),
                                );
                            })
                            .response
                            .on_hover_text(
                                "Living trophic breakdown:\nHerbivores (H): diet < 0.34\nOmnivores (O): 0.34 .. 0.67\nCarnivores (C): diet >= 0.67",
                            );
                            ui.end_row();
                            ui.label(format!(
                                "B:{} | D:{} | Sch:{}",
                                stats.births, stats.deaths, stats.schisms
                            ))
                            .on_hover_text("Cumulative egg hatchlings (B), deaths (D), and clan schism events (Sch).");
                            let pause_tag = if params.paused { " [P]" } else { "" };
                            ui.label(format!(
                                "FPS:{:.0} | T:{:.0}s{}",
                                fps, stats.elapsed_sim, pause_tag
                            ))
                            .on_hover_text("Rendered frames per second and accumulated simulation time (1/45s per step).");
                            ui.end_row();
                            ui.label(format!(
                                "K:{} | Sh:{} | Ab:{}",
                                stats.predation_kills, stats.kin_shares, stats.ability_uses
                            ))
                            .on_hover_text("Cumulative predation kills (K), kin energy shares (Sh), and weapon ability activations (Ab).");
                            ui.label(format!(
                                "St:{} (W{} F{} H{})",
                                wall_n + farm_n + hive_n,
                                wall_n,
                                farm_n,
                                hive_n
                            ))
                            .on_hover_text("Active structures: Bio-Walls (W), Mycelium Farms (F), and Pheromone Hives (H).");
                            ui.end_row();
                            ui.label(format!(
                                "Met:{:.2} Atk:{:.2} Rep:{:.2}",
                                params.metabolism, params.attack_power, params.reproduction_threshold
                            ))
                            .on_hover_text("Global metabolism multiplier, combat damage multiplier, and satiety required to lay an egg.");
                            ui.label(format!(
                                "Seed:{} Z:{:.2}x",
                                world_map.seed, ctrl.scale
                            ))
                            .on_hover_text("World seed and current camera zoom scale.");
                            ui.end_row();
                        });

                    ui.horizontal(|ui| {
                        let pause_lbl = if params.paused {
                            "▶ Resume (Space)"
                        } else {
                            "⏸ Pause (Space)"
                        };
                        if ui.button(pause_lbl).clicked() {
                            params.paused = !params.paused;
                        }
                        if params.paused
                            && ui
                                .small_button("⏭ +1")
                                .on_hover_text("Advance 1 optimal step (.)")
                                .clicked()
                        {
                            metrics.step_once = true;
                        }
                        ui.add(
                            egui::Slider::new(&mut params.sim_speed, 0.0..=256.0)
                                .logarithmic(true)
                                .text("Speed"),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut params.static_frame_time, "Static DT").on_hover_text(
                            "Advance exact fixed 1/45s steps per rendered frame (displaying 1/x frames), independent of CPU speed.",
                        );
                        for (val, lbl) in [
                            (1.0f32, "1x"),
                            (4.0, "4x"),
                            (16.0, "16x"),
                            (64.0, "64x"),
                            (256.0, "256x"),
                        ] {
                            if ui.small_button(lbl).clicked() {
                                params.sim_speed = val;
                            }
                        }
                        ui.weak(format!("{} st/f", metrics.steps_last_frame));
                    });

                    ui.horizontal_wrapped(|ui| {
                        ui.label("Cam:");
                        if ui
                            .selectable_label(ctrl.mode == CameraMode::Free, "Free")
                            .clicked()
                        {
                            ctrl.mode = CameraMode::Free;
                        }
                        if ui
                            .selectable_label(ctrl.mode == CameraMode::FollowBest, "Follow Best")
                            .clicked()
                        {
                            ctrl.mode = CameraMode::FollowBest;
                            ctrl.recenter_leash();
                        }
                        if ui
                            .selectable_label(ctrl.mode == CameraMode::FollowSelected, "Follow Sel")
                            .clicked()
                        {
                            ctrl.mode = CameraMode::FollowSelected;
                            ctrl.recenter_leash();
                        }
                        if ctrl.mode != CameraMode::Free && ui.button("Center (C)").clicked() {
                            ctrl.recenter_leash();
                        }
                    });

                    egui::CollapsingHeader::new("Tune Parameters & Save Ecosystem")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Slider::new(&mut params.max_food, 300..=8000).text("Max Food"),
                            )
                            .on_hover_text("Global cap on concurrent food pellets.");
                            ui.add(
                                egui::Slider::new(&mut params.food_spawn_per_tick, 1..=25)
                                    .text("Food Regrowth"),
                            )
                            .on_hover_text("Food regrowth rate multiplier across islands and mineral atolls.");
                            ui.add(
                                egui::Slider::new(&mut params.noise_patchiness, 0.3..=2.5)
                                    .text("Patchiness"),
                            )
                            .on_hover_text("Fertility contrast across Perlin noise islands (live backdrop refresh).");
                            ui.add(
                                egui::Slider::new(&mut params.island_separation, 0.0..=0.85)
                                    .text("Island Void"),
                            )
                            .on_hover_text("Separates islands with barren Abyssal Void (live LUT + backdrop rebuild).");
                            ui.add(
                                egui::Slider::new(&mut params.metabolism, 0.2..=3.0)
                                    .text("Metabolism"),
                            )
                            .on_hover_text("Global satiety and starvation drain multiplier.");
                            ui.add(
                                egui::Slider::new(&mut params.attack_power, 0.0..=3.0)
                                    .text("Attack Power"),
                            )
                            .on_hover_text("Inter-faction melee and ability damage multiplier.");
                            ui.add(
                                egui::Slider::new(&mut params.reproduction_threshold, 1.1..=2.0)
                                    .text("Repro Thresh"),
                            )
                            .on_hover_text("Minimum Satiety needed for a mature adult to lay an egg.");
                            ui.add(
                                egui::Slider::new(&mut params.schism_threshold, 1.2..=5.0)
                                    .text("Schism Dist"),
                            )
                            .on_hover_text("Combined genetic + trait divergence needed for a rare clan split.");
                            ui.add(
                                egui::Slider::new(&mut params.target_factions, 2..=12)
                                    .text("Init Clans"),
                            )
                            .on_hover_text("Target number of niches used by NFDS equilibrium scaling.");
                            ui.add(
                                egui::Slider::new(&mut params.max_population, 200..=2500)
                                    .text("Max Population"),
                            )
                            .on_hover_text("Global organism + egg cap.");
                            ui.add(
                                egui::Slider::new(&mut params.max_structures, 0..=600)
                                    .text("Max Structs"),
                            )
                            .on_hover_text("Global cap on Bio-Walls, Mycelium Farms, and Pheromone Hives.");
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut params.kin_sharing, "Kin Share")
                                    .on_hover_text("Enable same-faction energy sharing and structure repair.");
                                ui.checkbox(&mut params.structures_enabled, "Structs")
                                    .on_hover_text("Allow clans to construct Walls, Farms, and Hives.");
                                ui.checkbox(&mut params.carrion_drops, "Carrion")
                                    .on_hover_text("Spawn biomass-proportional Carrion chunks on death.");
                                ui.checkbox(&mut params.plasticity, "Plasticity")
                                    .on_hover_text("Enable lifetime neuromodulated Hebbian learning.");
                                ui.checkbox(&mut params.auto_prune, "Auto-Prune")
                                    .on_hover_text("Continuously removes fossil/dead edges and redundant linear relays with zero size cap.");
                                ui.checkbox(&mut params.pruning, "Force Prune")
                                    .on_hover_text("Manual strong-pruning mode (still mixes in normal weight mutations so evolution doesn't freeze).");
                                ui.checkbox(&mut menu.show_pheromones, "Pheromones")
                                    .on_hover_text("Toggle 2D diffusing pheromone plume visualization in the world.");
                            });
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut menu.eco_save_name)
                                        .desired_width(140.0),
                                );
                                if ui.button("Save Ecosystem").clicked() {
                                    let _ = save_ecosystem_to_disk(
                                        &menu.eco_save_name,
                                        params,
                                        neat,
                                        &trait_map,
                                        &handlers.color_sectarii,
                                        faction_color_rgb,
                                        vault,
                                    );
                                }
                            });
                            if !vault.status_msg.is_empty() {
                                ui.weak(&vault.status_msg);
                            }
                        });

                    ui.separator();

                    // --- 2. FACTIONS LEADERBOARD ---
                    ui.heading("Clans (Fixed at Birth)");
                    let mut focus_target: Option<(Option<Entity>, usize, Vec2)> = None;
                    let mut export_target: Option<(usize, [u8; 3], usize)> = None;

                    egui::ScrollArea::vertical()
                        .id_salt("factions_scroll")
                        .auto_shrink([false, true])
                        .max_height(155.0)
                        .show(ui, |ui| {
                            ui.set_max_width(inner_w - 8.0);
                            for f in &factions {
                                let pct = (f.pop as f32 / total_pop.max(1) as f32) * 100.0;
                                let col = egui::Color32::from_rgb(f.color[0], f.color[1], f.color[2]);
                                let row_resp = ui
                                    .vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.colored_label(col, "■");
                                            ui.add(
                                                egui::Label::new(format!(
                                                    "C{} — {}",
                                                    f.id, f.doctrine
                                                ))
                                                .truncate(),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("Save").clicked() {
                                                        export_target =
                                                            Some((f.id, f.color, f.max_gen));
                                                    }
                                                    if ui.small_button("Go").clicked() {
                                                        focus_target = Some((
                                                            f.rep_entity,
                                                            f.rep_key,
                                                            f.rep_pos,
                                                        ));
                                                    }
                                                },
                                            );
                                        });
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "  Pop {:>3} ({:>4.1}%) | G{} | bf:{:.1} | W{} F{} H{} | Sh:{:.1}",
                                                    f.pop,
                                                    pct,
                                                    f.max_gen,
                                                    f.best_fit,
                                                    f.structs.0,
                                                    f.structs.1,
                                                    f.structs.2,
                                                    f.shares_total
                                                ))
                                                .small()
                                                .weak(),
                                            )
                                            .truncate(),
                                        );
                                    })
                                    .response;
                                row_resp.on_hover_text(format!(
                                    "Clan #{}: {}\nPop: {} ({:.1}%)  Gen: {}  AvgFit: {:.1}\nDiet: {} ({:.2})  Size: {:.2}x\nOrgans St:{:.0}% Mu:{:.0}% Ar:{:.0}% Jw:{:.0}% Wm:{:.0}% Ft:{:.0}%\nWeapon: {}  Craft: {}\nPlantEff: {:.2}x  NectarEff: {:.2}x  MeatEff: {:.2}x\nKin Shares: {:.1}  Kills: {}  Structs W/F/H: {}/{}/{}",
                                    f.id,
                                    f.doctrine,
                                    f.pop,
                                    pct,
                                    f.max_gen,
                                    f.avg_fit,
                                    f.avg_traits.diet_label(),
                                    f.avg_traits.diet,
                                    f.avg_traits.adult_size,
                                    f.avg_traits.w_stomach * 100.0,
                                    f.avg_traits.w_muscle * 100.0,
                                    f.avg_traits.w_armor * 100.0,
                                    f.avg_traits.w_throat * 100.0,
                                    f.avg_traits.w_womb * 100.0,
                                    f.avg_traits.w_fat * 100.0,
                                    f.avg_traits.weapon_kind().label(),
                                    f.avg_traits.structure_kind().label(),
                                    f.avg_traits.plant_digest_efficiency(),
                                    f.avg_traits.nectar_efficiency(),
                                    f.avg_traits.meat_digest_efficiency(),
                                    f.shares_total,
                                    f.kills_total,
                                    f.structs.0,
                                    f.structs.1,
                                    f.structs.2
                                ));
                            }
                        });

                    if let Some((ent, key, pos)) = focus_target {
                        sel.selected_entity = ent;
                        sel.selected_key = Some(key);
                        if ctrl.mode == CameraMode::FollowBest {
                            ctrl.mode = CameraMode::FollowSelected;
                        }
                        ctrl.focus_world_point(pos, params.world_half_size);
                    }
                    if let Some((sid, col, generation)) = export_target {
                        let fname = format!("faction_{}_g{}", sid, generation);
                        if let Some(sf) = build_saved_faction(sid, fname, col, neat, &trait_map, 4) {
                            let _ = save_faction_to_disk(&sf, vault);
                        }
                    }

                    ui.separator();

                    // --- 3. INDIVIDUAL & FACTION INSPECTOR ---
                    ui.horizontal(|ui| {
                        ui.heading("Inspector");
                        if inspected.is_some()
                            && ui
                                .selectable_label(explorer.open, "Brain Explorer")
                                .on_hover_text("Open interactive pan/zoom Brain Explorer with pathway isolation and synapse inspector.")
                                .clicked()
                        {
                            explorer.open = !explorer.open;
                        }
                        if let Some((hk, hsp, hhp)) = hovered_info {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.weak(format!("H#{hk} C{hsp} HP:{hhp:.1}"));
                            });
                        }
                    });

                    if let Some((
                        _,
                        tf,
                        brain,
                        species,
                        hp,
                        satiety,
                        stamina,
                        age,
                        sensor,
                        traits,
                        abil,
                        body,
                    )) = inspected
                    {
                        let poisoned = abil.venom_timer > 0.0;
                        let f_rank = factions
                            .iter()
                            .position(|f| f.id == species.0)
                            .map(|i| i + 1)
                            .unwrap_or(0);
                        let f_summary = factions.iter().find(|f| f.id == species.0);
                        let rgb = handlers
                            .color_sectarii
                            .get(&species.0)
                            .copied()
                            .unwrap_or_else(|| faction_color_rgb(species.0));
                        let faction_col = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);

                        let biome =
                            world_map.biome_label(tf.translation.truncate(), params.noise_patchiness);
                        let nn_opt = neat.0.agents.get(&brain.key);
                        let tstats = nn_opt.map(|nn| nn.topology_stats()).unwrap_or_default();
                        let plast_pct = if tstats.active_conns > 0 {
                            (tstats.plastic_conns as f32 / tstats.active_conns as f32) * 100.0
                        } else {
                            0.0
                        };
                        let fit = nn_opt.map(|nn| nn.fitness).unwrap_or(0.0);
                        let size_drain = traits.effective_scale(body.maturity).powf(1.60);

                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "■ Clan #{} (Rank #{}, Pop {}) — {}",
                                    species.0,
                                    f_rank,
                                    f_summary.map(|f| f.pop).unwrap_or(1),
                                    f_summary.map(|f| f.doctrine).unwrap_or(traits.doctrine_label())
                                ))
                                .color(faction_col),
                            )
                            .wrap(),
                        );
                        ui.label(format!(
                            "ID: #{} | Gen: {} | Age: {:.0}s | Kills: {}{}",
                            brain.key,
                            brain.generation,
                            age.0,
                            brain.kills,
                            if poisoned { " [VENOM]" } else { "" }
                        ))
                        .on_hover_text(format!(
                            "Lifetime telemetry:\nFood eaten: {:.2}\nDamage dealt: {:.2}\nKin energy shared: {:.2}\nKills: {}\nAbilities used: {}  Structures built: {}",
                            brain.food_eaten,
                            brain.damage_dealt,
                            brain.kin_shared,
                            brain.kills,
                            abil.abilities_used,
                            abil.structures_built
                        ));
                        ui.add(
                            egui::Label::new(format!(
                                "Biome: {} | Diet: {} ({:.2}) | Mat: {:.0}% ({:.2}x)",
                                biome,
                                traits.diet_label(),
                                traits.diet,
                                body.maturity * 100.0,
                                traits.effective_scale(body.maturity)
                            ))
                            .wrap(),
                        )
                        .on_hover_text(format!(
                            "Digestion efficiency multipliers:\nPlant (Flora): {:.2}x\nNectar: {:.2}x\nMeat (Carrion/Bite/Egg): {:.2}x\nKleiber size drain (scale^1.45): {:.2}x",
                            traits.plant_digest_efficiency(),
                            traits.nectar_efficiency(),
                            traits.meat_digest_efficiency(),
                            size_drain
                        ));
                        ui.weak(format!(
                            "Organs St:{:.0} Mu:{:.0} Ar:{:.0} Jw:{:.0} Wm:{:.0} Ft:{:.0} | Fit:{:.1}",
                            traits.w_stomach * 100.0,
                            traits.w_muscle * 100.0,
                            traits.w_armor * 100.0,
                            traits.w_throat * 100.0,
                            traits.w_womb * 100.0,
                            traits.w_fat * 100.0,
                            fit
                        ))
                        .on_hover_text(format!(
                            "Zero-sum WAGG organ budget (sums to 100%):\nStomach: {:.1}% (cap {:.2}, digest {:.2}/s)\nMuscle: {:.1}% (thrust {:.2}x)\nArmor: {:.1}% (dmg mul {:.2}x)\nThroat/Jaw: {:.1}% (bite {:.2}x, grab {:.2})\nWomb: {:.1}% (hatch mat {:.0}%, inc {:.1}s)\nFat: {:.1}% (cap {:.2})",
                            traits.w_stomach * 100.0,
                            traits.max_stomach(body.maturity),
                            traits.digest_rate(body.maturity),
                            traits.w_muscle * 100.0,
                            traits.thrust_multiplier(),
                            traits.w_armor * 100.0,
                            traits.armor_multiplier(sensor.kin_nearby),
                            traits.w_throat * 100.0,
                            traits.bite_rate_mul(),
                            traits.grab_strength(body.maturity),
                            traits.w_womb * 100.0,
                            traits.hatch_maturity() * 100.0,
                            traits.egg_incubation_secs(),
                            traits.w_fat * 100.0,
                            traits.max_fat(body.maturity),
                        ));
                        ui.weak(format!(
                            "Atk: {} ({}) | Build: {} ({}) | K:{} R:{}",
                            traits.weapon_kind().label(),
                            abil.abilities_used,
                            traits.structure_kind().label(),
                            abil.structures_built,
                            sensor.kin_nearby,
                            sensor.rival_nearby
                        ))
                        .on_hover_text("Evolved weapon & structure specialization plus nearby clanmates (K) and rivals (R) within pack radius.");
                        ui.weak(format!(
                            "N:{} (+{}h) C:{} (Dis:{} Pl:{} [{:.0}%] Rec:{} Gt:{}) | +{:.1}%",
                            tstats.total_nodes,
                            tstats.hidden_nodes,
                            tstats.active_conns,
                            tstats.disabled_conns,
                            tstats.plastic_conns,
                            plast_pct,
                            tstats.recurrent_conns,
                            tstats.gated_conns,
                            (brain.complexity_cost - 1.0) * 100.0
                        ))
                        .on_hover_text(format!(
                            "Brain topology (no size ceiling):\nNodes: {} ({} hidden, {} leaky, {} latched)\nActive edges: {} ({} plastic, {} modulated, {} rec, {} gated)\nDisabled fossil edges: {}\nMetabolic brain cost: {:.3}x (+{:.1}%)",
                            tstats.total_nodes,
                            tstats.hidden_nodes,
                            tstats.leaky_nodes,
                            tstats.latch_nodes,
                            tstats.active_conns,
                            tstats.plastic_conns,
                            tstats.modulated_conns,
                            tstats.recurrent_conns,
                            tstats.gated_conns,
                            tstats.disabled_conns,
                            brain.complexity_cost,
                            (brain.complexity_cost - 1.0) * 100.0
                        ));
                        ui.weak(format!(
                            "Sight Fd:{:.2} Cue:{:+.0} Kn:{:.2} Rv:{:.2} St:{:.2} Cr:{} Rw:{:+.2}",
                            sensor.food.0,
                            sensor.food_cue,
                            sensor.kin.0,
                            sensor.rival.0,
                            sensor.allied_struct.0,
                            sensor.local_crowd,
                            brain.reward_signal
                        ))
                        .on_hover_text("Live sight proximities (0..1), trophic cue (-1 Flora, 0 Nectar, +0.75 Egg, +1 Carrion), crowding count, and neuromodulatory reward signal.");

                        let max_hp = traits.max_hp(body.maturity).max(0.1);
                        let max_st = traits.max_stomach(body.maturity).max(0.1);
                        let max_ft = traits.max_fat(body.maturity).max(0.1);
                        ui.add(
                            egui::ProgressBar::new((hp.0 / max_hp).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(160, 46, 46))
                                .text(format!("HP: {:.2}/{:.2}", hp.0, max_hp)),
                        )
                        .on_hover_text("Vitality. Drains when starved (Satiety == 0) or bitten/poisoned.");
                        ui.add(
                            egui::ProgressBar::new((satiety.0 * 0.5).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(46, 145, 68))
                                .text(format!("Satiety: {:.2}", satiety.0)),
                        )
                        .on_hover_text(format!(
                            "Digested energy (0..2). Above {:.2} triggers egg laying; above 1.45 stores surplus as fat.",
                            params.reproduction_threshold
                        ));
                        ui.add(
                            egui::ProgressBar::new((body.stomach_load / max_st).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(132, 168, 56))
                                .text(format!(
                                    "Stomach: {:.2}/{:.2} ({:.0}% meat)",
                                    body.stomach_load,
                                    max_st,
                                    body.stomach_meat_share * 100.0
                                )),
                        )
                        .on_hover_text(format!(
                            "Undigested food converting into Satiety at {:.2}/s using plant ({:.2}x) and meat ({:.2}x) enzyme efficiencies.",
                            traits.digest_rate(body.maturity),
                            traits.plant_digest_efficiency(),
                            traits.meat_digest_efficiency()
                        ));
                        ui.add(
                            egui::ProgressBar::new((body.fat / max_ft).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(194, 152, 62))
                                .text(format!("Fat: {:.2}/{:.2}", body.fat, max_ft)),
                        )
                        .on_hover_text("Emergency reserve stored above Satiety 1.45 and burned below Satiety 0.50 to cross barren voids.");
                        ui.add(
                            egui::ProgressBar::new((stamina.0 * 0.5).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(48, 102, 178))
                                .text(format!("Stamina: {:.2}", stamina.0)),
                        )
                        .on_hover_text("Used by sprinting, attacking, grabbing, and constructing structures.");
                        ui.add(
                            egui::ProgressBar::new((brain.linvel / 50.0).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(140, 122, 42))
                                .text(format!(
                                    "V:{:.1} T{:+.1} S{:+.1} Sc{:+.1} A{:+.1} B{:+.1} G{:+.1} P{:+.1}",
                                    brain.linvel,
                                    brain.last_outputs[0],
                                    brain.last_outputs[1],
                                    brain.last_outputs[2],
                                    brain.last_outputs[3],
                                    brain.last_outputs[4],
                                    brain.last_outputs[5],
                                    brain.last_outputs[6]
                                )),
                        )
                        .on_hover_text("Live speed and 7 NN outputs: Thrust (T), Steer (S), Social (Sc), Ability (A), Build (B), Grab (G), Pheromone Emit (P).");

                        ui.add_space(4.0);

                        // --- 4. REUSED BEZIER BRAIN TOPOLOGY (click node to focus / inspect) ---
                        if let Some(nn) = nn_opt {
                            draw_egui_bezier_network(ui, nn, inner_w, 215.0, explorer, false);
                        }
                    } else {
                        ui.weak("Click any individual or press 'Follow Best' to inspect.");
                    }

                    ui.separator();

                    // --- 5. POPULATION & FACTION HISTORY ---
                    ui.horizontal(|ui| {
                        ui.label("History:");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .selectable_label(hist.show_factions, "By Clan")
                                .clicked()
                            {
                                hist.show_factions = true;
                            }
                            if ui
                                .selectable_label(!hist.show_factions, "Total + Food")
                                .clicked()
                            {
                                hist.show_factions = false;
                            }
                        });
                    });
                    draw_egui_history_plot(ui, hist, inner_w, 125.0);
                });
        });

    let mut ui_rects = vec![panel_resp.response.rect];

    // Floating interactive Brain Explorer window
    if explorer.open
        && let Some((_, _, brain, species, _, _, _, _, _, _, _, _)) = inspected
        && let Some(nn) = neat.0.agents.get(&brain.key)
    {
        let mut open = explorer.open;
        let win_resp = egui::Window::new("Brain Explorer")
            .open(&mut open)
            .resizable(true)
            .default_size([640.0, 540.0])
            .min_size([420.0, 340.0])
            .show(ctx, |ui| {
                let ts = nn.topology_stats();
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("Agent #{} (Clan #{})", brain.key, species.0));
                    ui.weak(format!(
                        "Nodes:{} (+{}h) | Conns:{} (Dis:{} Pl:{} Mod:{} Rec:{} Gt:{}) | Cost:+{:.1}%",
                        ts.total_nodes,
                        ts.hidden_nodes,
                        ts.active_conns,
                        ts.disabled_conns,
                        ts.plastic_conns,
                        ts.modulated_conns,
                        ts.recurrent_conns,
                        ts.gated_conns,
                        (brain.complexity_cost - 1.0) * 100.0
                    ));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut explorer.hide_unwired_inputs, "Hide Unwired In")
                        .on_hover_text("Dim/hide input pins with zero active outgoing synapses.");
                    ui.checkbox(&mut explorer.show_labels, "Labels")
                        .on_hover_text("Show semantic pin labels and hidden activation names.");
                    ui.add(
                        egui::Slider::new(&mut explorer.min_weight, 0.0..=1.0).text("Min |w|"),
                    )
                    .on_hover_text("Dim synapses whose effective |weight| is below this threshold.");
                    if ui.small_button("Reset View").clicked() {
                        explorer.zoom = 1.0;
                        explorer.pan = egui::Vec2::ZERO;
                    }
                    if explorer.focused_node.is_some() && ui.small_button("Clear Focus").clicked() {
                        explorer.focused_node = None;
                    }
                });
                ui.separator();

                let canvas_h = (ui.available_height() - 145.0).max(200.0);
                let canvas_w = ui.available_width().max(260.0);
                draw_egui_bezier_network(ui, nn, canvas_w, canvas_h, explorer, true);

                ui.separator();
                draw_focused_node_table(ui, nn, explorer);
            });
        explorer.open = open;
        if let Some(wr) = win_resp {
            ui_rects.push(wr.response.rect);
        }
    }

    update_ui_input_guard(ctx, &mut r.guard, &ui_rects);

    // Floating viewport tooltip when hovering an organism in the world
    if !r.guard.pointer_over_ui
        && let Some((_, _, brain, sp, hp, satiety, _, age, _, traits, abil, body)) = hovered_detail
    {
        let behavior = if abil.venom_timer > 0.0 {
            "Poisoned"
        } else if brain.last_outputs[3] > 0.45 {
            traits.weapon_kind().label()
        } else if brain.last_outputs[4] > 0.55 {
            "Building"
        } else if brain.last_outputs[5] > 0.35 {
            "Grabbing"
        } else if brain.last_outputs[2] < -0.15 {
            "Sharing"
        } else if brain.last_outputs[2] > 0.25 {
            "Hunting"
        } else {
            "Foraging"
        };
        let max_hp = traits.max_hp(body.maturity);
        egui::Tooltip::always_open(
            ctx.clone(),
            egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("world_hover_tip_layer")),
            egui::Id::new("world_hover_tip"),
            egui::PopupAnchor::Pointer,
        )
        .show(|ui| {
            ui.label(format!(
                "Agent #{}  •  Clan #{} ({})",
                brain.key,
                sp.0,
                traits.doctrine_label()
            ));
            ui.weak(format!(
                "{} ({:.2}) | Mat {:.0}% | Gen {} | Age {:.0}s",
                traits.diet_label(),
                traits.diet,
                body.maturity * 100.0,
                brain.generation,
                age.0
            ));
            ui.weak(format!(
                "HP {:.2}/{:.2} | Sat {:.2} | State: {}",
                hp.0, max_hp, satiety.0, behavior
            ));
        });
    }

    Ok(())
}

fn node_short_name(key: NodeKey, genre: Genre) -> String {
    if let Some((short, _, _)) = describe_node_key(key) {
        return short.to_string();
    }
    match genre {
        Genre::Hidden => {
            if key.dup == 0 {
                format!("H{}", key.sconn)
            } else {
                format!("H{}:{}", key.sconn, key.dup)
            }
        }
        _ => format!("{}", key.sconn),
    }
}

fn point_to_segment_dist(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq();
    if len2 < 1e-4 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn dim_color(c: RgbaColor, alpha_mul: f32) -> egui::Color32 {
    let a = (c.3 as f32 * alpha_mul).clamp(0.0, 255.0) as u8;
    egui::Color32::from_rgba_unmultiplied(c.0, c.1, c.2, a)
}

#[inline]
fn to_c32(c: RgbaColor) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.0, c.1, c.2, c.3)
}

/// Renders `NN::build_visual_graph` directly using `rusty_neat`'s Bezier curves, self-loops,
/// dashed control links, memory rings, semantic labels, pathway isolation, and rich tooltips.
fn draw_egui_bezier_network(
    ui: &mut egui::Ui,
    nn: &NN,
    w: f32,
    h: f32,
    explorer: &mut BrainExplorerState,
    interactive: bool,
) {
    let graph = nn.build_visual_graph(14);
    let sense = if interactive {
        egui::Sense::click_and_drag()
    } else {
        egui::Sense::click()
    };
    let (response, painter) = ui.allocate_painter(egui::vec2(w, h), sense);
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, to_c32(graph.bg));
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 58, 70)),
        egui::StrokeKind::Inside,
    );

    if interactive {
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (scroll * 0.002).exp();
                explorer.zoom = (explorer.zoom * factor).clamp(0.6, 5.0);
            }
        }
        if response.dragged() {
            explorer.pan += response.drag_delta();
        }
    }

    let legend_h = 18.0;
    let body = egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, rect.max.y - legend_h));
    let clip_painter = painter.with_clip_rect(body);
    let (pad_x, pad_y) = if interactive {
        (78.0, 24.0)
    } else {
        (12.0, 12.0)
    };
    let base_w = (body.width() - 2.0 * pad_x).max(1.0);
    let base_h = (body.height() - 2.0 * pad_y).max(1.0);
    let (zoom, pan) = if interactive {
        (explorer.zoom, explorer.pan)
    } else {
        (1.0, egui::Vec2::ZERO)
    };
    let cx = body.center().x;
    let cy = body.center().y;
    let to_pos = |p: (f32, f32)| -> (f32, f32) {
        let bx = (p.0 - 0.5) * base_w * zoom;
        let by = (p.1 - 0.5) * base_h * zoom;
        (cx + bx + pan.x, cy + by + pan.y)
    };
    let to_egui = |p: (f32, f32)| -> egui::Pos2 { egui::pos2(p.0, p.1) };

    // Build edge lookup & per-node connectivity for tooltips & unwired-input hiding
    let mut edge_by_id: HashMap<usize, &LayoutEdge> = HashMap::with_capacity(graph.edges.len());
    let mut in_deg: HashMap<NodeKey, usize> = HashMap::new();
    let mut out_deg: HashMap<NodeKey, usize> = HashMap::new();
    let mut used_as_ctrl: HashMap<NodeKey, bool> = HashMap::new();
    for e in &graph.edges {
        edge_by_id.insert(e.id, e);
        *out_deg.entry(e.from).or_insert(0) += 1;
        *in_deg.entry(e.to).or_insert(0) += 1;
        if let Some((gk, _)) = e.gater {
            used_as_ctrl.insert(gk, true);
        }
        if let Some((mk, _)) = e.modulator {
            used_as_ctrl.insert(mk, true);
        }
    }
    for n in &graph.nodes {
        if let Some(mg) = n.mem_gater {
            used_as_ctrl.insert(mg, true);
        }
    }

    let focused = explorer.focused_node;
    let hide_unwired = interactive && explorer.hide_unwired_inputs;
    let min_w = if interactive { explorer.min_weight } else { 0.0 };

    let is_node_connected = |k: NodeKey| -> bool {
        out_deg.get(&k).copied().unwrap_or(0) > 0
            || in_deg.get(&k).copied().unwrap_or(0) > 0
            || used_as_ctrl.contains_key(&k)
    };

    // Collect visible nodes and evenly re-space visible inputs when unwired inputs are hidden.
    let mut node_norm_pos: HashMap<NodeKey, (f32, f32)> = HashMap::with_capacity(graph.nodes.len());
    let mut visible_nodes: Vec<usize> = Vec::with_capacity(graph.nodes.len());
    let mut visible_inputs: Vec<usize> = Vec::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        let is_unwired_in = node.genre == Genre::Input && !is_node_connected(node.key);
        if hide_unwired && is_unwired_in && focused != Some(node.key) {
            continue;
        }
        visible_nodes.push(idx);
        node_norm_pos.insert(node.key, node.pos);
        if hide_unwired && node.genre == Genre::Input {
            visible_inputs.push(idx);
        }
    }
    if hide_unwired && !visible_inputs.is_empty() {
        visible_inputs.sort_by(|&a, &b| {
            graph.nodes[a]
                .pos
                .1
                .partial_cmp(&graph.nodes[b].pos.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let count = visible_inputs.len();
        for (rank, &idx) in visible_inputs.iter().enumerate() {
            let y = if count == 1 {
                0.5
            } else {
                0.06 + 0.88 * (rank as f32 / (count - 1) as f32)
            };
            let n = &graph.nodes[idx];
            node_norm_pos.insert(n.key, (n.pos.0, y));
        }
    }

    let mut incident_nodes: HashMap<NodeKey, bool> = HashMap::new();
    let mut incident_edges: HashMap<usize, bool> = HashMap::new();
    if let Some(fk) = focused {
        incident_nodes.insert(fk, true);
        for e in &graph.edges {
            let touch = e.from == fk
                || e.to == fk
                || e.gater.is_some_and(|(g, _)| g == fk)
                || e.modulator.is_some_and(|(m, _)| m == fk);
            if touch {
                incident_edges.insert(e.id, true);
                incident_nodes.insert(e.from, true);
                incident_nodes.insert(e.to, true);
            }
        }
        for n in &graph.nodes {
            if n.mem_gater == Some(fk) || (n.key == fk && n.mem_gater.is_some()) {
                incident_nodes.insert(n.key, true);
                if let Some(mg) = n.mem_gater {
                    incident_nodes.insert(mg, true);
                }
            }
        }
    }

    let hover_pos = response.hover_pos();
    let mut best_edge_hit: Option<(f32, usize)> = None;
    let mut curve_mid_norm: HashMap<usize, (f32, f32)> = HashMap::with_capacity(graph.curves.len());

    for curve in &graph.curves {
        let eff_w = edge_by_id
            .get(&curve.edge_id)
            .map(|e| (e.weight + e.fast_weight).abs())
            .unwrap_or(1.0);
        let mut amul = 1.0f32;
        if eff_w < min_w {
            amul *= 0.14;
        }
        if focused.is_some() && !incident_edges.contains_key(&curve.edge_id) {
            amul *= 0.18;
        }
        let col = dim_color(curve.color, amul);
        let thick = curve.width.clamp(0.8, 3.6);
        let new_p0 = node_norm_pos.get(&curve.from).copied().unwrap_or(curve.p0);
        let new_p1 = node_norm_pos.get(&curve.to).copied().unwrap_or(curve.p1);
        let moved = (new_p0.0 - curve.p0.0).abs() > 1e-4
            || (new_p0.1 - curve.p0.1).abs() > 1e-4
            || (new_p1.0 - curve.p1.0).abs() > 1e-4
            || (new_p1.1 - curve.p1.1).abs() > 1e-4;
        let pts: Vec<(f32, f32)> = if moved {
            let adjusted_ctrl = (
                curve.ctrl.0,
                curve.ctrl.1 + 0.5 * ((new_p0.1 - curve.p0.1) + (new_p1.1 - curve.p1.1)),
            );
            curve_mid_norm.insert(
                curve.edge_id,
                (
                    0.25 * new_p0.0 + 0.5 * adjusted_ctrl.0 + 0.25 * new_p1.0,
                    0.25 * new_p0.1 + 0.5 * adjusted_ctrl.1 + 0.25 * new_p1.1,
                ),
            );
            let segs = (curve.points.len().saturating_sub(1)).max(8);
            (0..=segs)
                .map(|i| {
                    let t = i as f32 / segs as f32;
                    let u = 1.0 - t;
                    let x = u * u * new_p0.0 + 2.0 * u * t * adjusted_ctrl.0 + t * t * new_p1.0;
                    let y = u * u * new_p0.1 + 2.0 * u * t * adjusted_ctrl.1 + t * t * new_p1.1;
                    to_pos((x, y))
                })
                .collect()
        } else {
            curve_mid_norm.insert(
                curve.edge_id,
                (
                    0.25 * curve.p0.0 + 0.5 * curve.ctrl.0 + 0.25 * curve.p1.0,
                    0.25 * curve.p0.1 + 0.5 * curve.ctrl.1 + 0.25 * curve.p1.1,
                ),
            );
            curve.points.iter().map(|&p| to_pos(p)).collect()
        };
        if let Some(hp) = hover_pos
            && amul > 0.25
        {
            for win in pts.windows(2) {
                let d = point_to_segment_dist(hp, to_egui(win[0]), to_egui(win[1]));
                if d <= 5.5 && best_edge_hit.is_none_or(|(bd, _)| d < bd) {
                    best_edge_hit = Some((d, curve.edge_id));
                }
            }
        }
        if curve.dashed {
            for [a, b] in chop_polyline_dashed_2d(&pts, 5.0, 3.5) {
                clip_painter.line_segment([to_egui(a), to_egui(b)], egui::Stroke::new(thick, col));
            }
        } else {
            let epts: Vec<egui::Pos2> = pts.into_iter().map(to_egui).collect();
            clip_painter.add(egui::Shape::line(epts, egui::Stroke::new(thick, col)));
        }
    }

    for sl in &graph.self_loops {
        let sl_norm = node_norm_pos
            .get(&sl.from)
            .copied()
            .unwrap_or(sl.node_pos);
        let (fx, fy) = to_pos(sl_norm);
        let center = egui::pos2(fx, fy - 10.0 * zoom.min(1.8));
        let sr = 7.5 * zoom.min(1.8);
        let mut amul = 1.0f32;
        if focused.is_some() && !incident_edges.contains_key(&sl.edge_id) {
            amul *= 0.18;
        }
        if let Some(hp) = hover_pos
            && amul > 0.25
        {
            let d = (hp.distance(center) - sr).abs();
            if d <= 5.5 && best_edge_hit.is_none_or(|(bd, _)| d < bd) {
                best_edge_hit = Some((d, sl.edge_id));
            }
        }
        clip_painter.circle_stroke(
            center,
            sr,
            egui::Stroke::new(sl.width.clamp(0.8, 3.2), dim_color(sl.color, amul)),
        );
    }

    for link in &graph.control_links {
        let a_norm = node_norm_pos
            .get(&link.from_key)
            .copied()
            .unwrap_or(link.from);
        let b_norm = link
            .target_node
            .and_then(|tk| node_norm_pos.get(&tk).copied())
            .or_else(|| link.target_edge.and_then(|eid| curve_mid_norm.get(&eid).copied()))
            .unwrap_or(link.to);
        let a = to_pos(a_norm);
        let b = to_pos(b_norm);
        let touch = focused.is_none()
            || focused == Some(link.from_key)
            || link.target_node == focused
            || link.target_edge.is_some_and(|eid| incident_edges.contains_key(&eid));
        let col = dim_color(link.color, if touch { 1.0 } else { 0.15 });
        for [s0, s1] in chop_dashed_2d(a, b, 4.5, 3.0) {
            clip_painter.line_segment([to_egui(s0), to_egui(s1)], egui::Stroke::new(1.0_f32, col));
        }
        if link.dot_radius > 0.0 {
            clip_painter.circle_filled(to_egui(b), link.dot_radius.min(2.6), col);
        }
    }

    let r = if interactive {
        if graph.max_layer_size > 14 { 7.5 } else { 9.2 }
    } else if graph.max_layer_size > 12 {
        5.4
    } else {
        6.6
    };

    // Pre-pass node hit-testing so hover highlight & pill labels update on the same frame.
    let mut hovered_node_key: Option<NodeKey> = None;
    let mut hovered_node_idx: Option<usize> = None;
    let mut best_node_dist = r + 5.0;
    if let Some(hp) = hover_pos {
        for &idx in &visible_nodes {
            let node = &graph.nodes[idx];
            let p = to_egui(to_pos(node_norm_pos[&node.key]));
            let d = hp.distance(p);
            if d <= best_node_dist {
                best_node_dist = d;
                hovered_node_key = Some(node.key);
                hovered_node_idx = Some(idx);
            }
        }
    }

    let mut hovered_tip: Option<String> = None;
    let mut clicked_node: Option<NodeKey> = None;
    if let Some(idx) = hovered_node_idx {
        let node = &graph.nodes[idx];
        if response.clicked() {
            clicked_node = Some(node.key);
        }
        let title = if let Some((_, name, desc)) = describe_node_key(node.key) {
            format!("{name} ({})\n{desc}\n", node.key)
        } else {
            format!("Hidden Node {} ({:?})\n", node.key, node.act_func)
        };
        let half_life = if node.alpha < 0.99 {
            let hl_ticks = -2.0f32.ln() / (1.0 - node.alpha).max(1e-4).ln();
            let hl_secs = hl_ticks / (SIM_STEP_HZ as f32);
            format!("{:.3} (~{:.2}s half-life)", node.alpha, hl_secs)
        } else {
            "1.000 (instant)".to_string()
        };
        let latch_str = node
            .mem_gater
            .map(|mk| {
                let gn = nn.get_node(&mk).map(|n| n.genre).unwrap_or(Genre::Hidden);
                format!("{} ({})", node_short_name(mk, gn), mk)
            })
            .unwrap_or_else(|| "None".to_string());
        hovered_tip = Some(format!(
            "{title}Genre: {:?} | Func: {:?}\nVal: {:+.3}  Gate: {:.2}\nAlpha: {half_life}\nMem Latch: {latch_str}\nActive In: {}  Out: {}\n(Click to isolate pathway)",
            node.genre,
            node.act_func,
            node.value,
            node.value_gate,
            in_deg.get(&node.key).copied().unwrap_or(0),
            out_deg.get(&node.key).copied().unwrap_or(0),
        ));
    }

    // Node circle rendering pass
    for &idx in &visible_nodes {
        let node = &graph.nodes[idx];
        let is_unwired_in = node.genre == Genre::Input && !is_node_connected(node.key);
        let p = to_egui(to_pos(node_norm_pos[&node.key]));
        let mut amul = 1.0f32;
        if focused.is_some() && !incident_nodes.contains_key(&node.key) {
            amul = 0.20;
        } else if is_unwired_in {
            amul = 0.45;
        }

        if let Some((rw, col)) = node.latch_ring {
            clip_painter.circle_stroke(
                p,
                r + 3.6,
                egui::Stroke::new(rw.min(1.8), dim_color(col, amul)),
            );
        }
        if let Some((rw, col)) = node.leaky_ring {
            clip_painter.circle_stroke(
                p,
                r + 2.0,
                egui::Stroke::new(rw.min(1.8), dim_color(col, amul)),
            );
        }
        if focused == Some(node.key) {
            clip_painter.circle_stroke(
                p,
                r + 5.2,
                egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 232, 92)),
            );
        } else if hovered_node_key == Some(node.key) {
            clip_painter.circle_stroke(
                p,
                r + 4.4,
                egui::Stroke::new(1.6_f32, egui::Color32::from_rgb(255, 222, 88)),
            );
        }
        clip_painter.circle_filled(p, r, dim_color(node.fill, amul));
        clip_painter.circle_stroke(p, r, egui::Stroke::new(0.9_f32, dim_color(node.border, amul)));
    }

    // Foreground high-contrast pill badge label pass ordered by priority
    let font_size = if interactive {
        (11.5 * zoom.powf(0.25)).clamp(11.0, 14.0)
    } else {
        10.5
    };
    let font = egui::FontId::proportional(font_size);
    let mut label_candidates: Vec<(u8, usize, f32)> = Vec::new();
    for &idx in &visible_nodes {
        let node = &graph.nodes[idx];
        let is_focused = focused == Some(node.key);
        let is_hovered = hovered_node_key == Some(node.key);
        let is_incident = focused.is_some() && incident_nodes.contains_key(&node.key);
        let is_unwired_in = node.genre == Genre::Input && !is_node_connected(node.key);
        let show = (interactive && explorer.show_labels) || is_focused || is_hovered;
        if !show {
            continue;
        }
        let amul = if focused.is_some() && !is_incident {
            0.22
        } else if is_unwired_in {
            0.52
        } else {
            1.0
        };
        if amul <= 0.25 && !is_focused && !is_hovered {
            continue;
        }
        let prio = if is_focused {
            0
        } else if is_hovered {
            1
        } else if is_incident {
            2
        } else {
            match node.genre {
                Genre::Output => 3,
                Genre::Input => 4,
                Genre::Hidden => 5,
            }
        };
        label_candidates.push((prio, idx, amul));
    }
    label_candidates.sort_by_key(|&(prio, idx, _)| (prio, idx));

    let mut placed_pills: Vec<egui::Rect> = Vec::with_capacity(label_candidates.len());
    let inner_bounds = body.shrink(2.0);
    for (prio, idx, amul) in label_candidates {
        let node = &graph.nodes[idx];
        let is_focused = focused == Some(node.key);
        let is_hovered = hovered_node_key == Some(node.key);
        let show_val = is_focused || is_hovered || (interactive && zoom >= 1.35);
        let text = match node.genre {
            Genre::Input | Genre::Output => {
                let sname = node_short_name(node.key, node.genre);
                if show_val {
                    format!("{sname} {:+.2}", node.value)
                } else {
                    sname
                }
            }
            Genre::Hidden => {
                let act = node.act_func.short_name();
                if show_val {
                    format!("H{} · {} {:+.2}", node.key.sconn, act, node.value)
                } else {
                    act.to_string()
                }
            }
        };
        let p = to_egui(to_pos(node_norm_pos[&node.key]));
        let text_col = egui::Color32::from_rgba_unmultiplied(
            242,
            245,
            252,
            (255.0 * amul.max(0.35)).clamp(0.0, 255.0) as u8,
        );
        let galley = clip_painter.layout_no_wrap(text, font.clone(), text_col);
        let pad_pill = egui::vec2(5.0, 2.0);
        let pill_sz = galley.size() + pad_pill * 2.0;

        let mut pill_min = match node.genre {
            Genre::Input => egui::pos2(p.x - r - 5.0 - pill_sz.x, p.y - pill_sz.y * 0.5),
            Genre::Output => egui::pos2(p.x + r + 5.0, p.y - pill_sz.y * 0.5),
            Genre::Hidden => egui::pos2(p.x - pill_sz.x * 0.5, p.y + r + 4.0),
        };
        // Keep labels inside the visible graph rect so edge pins never clip off screen.
        let max_x = (inner_bounds.max.x - pill_sz.x).max(inner_bounds.min.x);
        let max_y = (inner_bounds.max.y - pill_sz.y).max(inner_bounds.min.y);
        pill_min.x = pill_min.x.clamp(inner_bounds.min.x, max_x);
        pill_min.y = pill_min.y.clamp(inner_bounds.min.y, max_y);
        let pill_rect = egui::Rect::from_min_size(pill_min, pill_sz);

        if prio >= 2 && placed_pills.iter().any(|pr| pr.intersects(pill_rect.expand(1.5))) {
            continue;
        }
        placed_pills.push(pill_rect);

        let bg_a = (236.0 * amul.max(0.55)).clamp(0.0, 255.0) as u8;
        let bg = egui::Color32::from_rgba_unmultiplied(10, 12, 18, bg_a);
        let border_rgb = if is_focused || is_hovered {
            [255, 222, 88]
        } else {
            match node.genre {
                Genre::Input => [64, 175, 118],
                Genre::Hidden => [128, 134, 168],
                Genre::Output => [218, 92, 92],
            }
        };
        let border_a = (240.0 * amul.max(0.45)).clamp(0.0, 255.0) as u8;
        let border_col = egui::Color32::from_rgba_unmultiplied(
            border_rgb[0],
            border_rgb[1],
            border_rgb[2],
            border_a,
        );
        clip_painter.rect_filled(pill_rect, 4.0, bg);
        clip_painter.rect_stroke(
            pill_rect,
            4.0,
            egui::Stroke::new(1.0_f32, border_col),
            egui::StrokeKind::Inside,
        );
        clip_painter.galley(pill_min + pad_pill, galley, text_col);
    }

    if let Some(ck) = clicked_node {
        explorer.focused_node = if explorer.focused_node == Some(ck) {
            None
        } else {
            Some(ck)
        };
    } else if response.clicked() && interactive {
        explorer.focused_node = None;
    }

    // Synapse hover tooltip (when pointer is not directly on a node)
    if hovered_tip.is_none()
        && let Some((_, eid)) = best_edge_hit
        && let Some(e) = edge_by_id.get(&eid)
    {
        let f_genre = nn.get_node(&e.from).map(|n| n.genre).unwrap_or(Genre::Hidden);
        let t_genre = nn.get_node(&e.to).map(|n| n.genre).unwrap_or(Genre::Hidden);
        let kind = if e.recurrent {
            "Recurrent (t-1)"
        } else {
            "Feedforward"
        };
        let eff_w = e.weight + e.fast_weight;
        let gater_str = e
            .gater
            .map(|(gk, _)| {
                let g = nn.get_node(&gk).map(|n| n.genre).unwrap_or(Genre::Hidden);
                node_short_name(gk, g)
            })
            .unwrap_or_else(|| "None".to_string());
        let mod_str = e
            .modulator
            .map(|(mk, _)| {
                let g = nn.get_node(&mk).map(|n| n.genre).unwrap_or(Genre::Hidden);
                node_short_name(mk, g)
            })
            .unwrap_or_else(|| "None".to_string());
        let decay = nn
            .get_connection(eid)
            .map(|c| c.plasticity_decay)
            .unwrap_or(0.0);
        hovered_tip = Some(format!(
            "Synapse #{} [{}]\n{} -> {}\nBase w: {:+.3}  Fast Δw: {:+.3}  Eff: {:+.3}\nLive signal: {:+.3}\nPlasticity η: {:+.3} (decay {:.4})\nModulator: {}  |  Gater: {}",
            eid,
            kind,
            node_short_name(e.from, f_genre),
            node_short_name(e.to, t_genre),
            e.weight,
            e.fast_weight,
            eff_w,
            e.live_signal,
            e.plasticity,
            decay,
            mod_str,
            gater_str,
        ));
    }

    // Bottom legend bar matching visu()
    let lrect = egui::Rect::from_min_max(egui::pos2(rect.min.x, body.max.y), rect.max);
    painter.rect_filled(lrect, 2.0, to_c32(graph.legend_bg));
    let step = lrect.width() / graph.legend.len() as f32;
    for (idx, &(col, lbl)) in graph.legend.iter().enumerate() {
        let lx = lrect.min.x + 8.0 + idx as f32 * step;
        let ly = lrect.center().y;
        painter.circle_filled(egui::pos2(lx, ly), 3.0, to_c32(col));
        painter.text(
            egui::pos2(lx + 5.0, ly),
            egui::Align2::LEFT_CENTER,
            lbl,
            egui::FontId::monospace(9.0),
            egui::Color32::from_rgb(200, 204, 214),
        );
    }

    if let Some(tip) = hovered_tip {
        response.on_hover_text(tip);
    }
}

fn draw_focused_node_table(ui: &mut egui::Ui, nn: &NN, explorer: &mut BrainExplorerState) {
    let Some(fk) = explorer.focused_node else {
        ui.weak("Click any neuron in the graph to isolate its pathway and inspect all connected synapses.");
        return;
    };
    let Some(node) = nn.get_node(&fk) else {
        explorer.focused_node = None;
        return;
    };
    let title = describe_node_key(fk)
        .map(|(_, name, desc)| format!("{name} — {desc}"))
        .unwrap_or_else(|| format!("Hidden {:?} (alpha={:.3})", node.act_func, node.alpha));
    ui.horizontal_wrapped(|ui| {
        ui.strong(format!("Focused: {} ({})", node_short_name(fk, node.genre), fk));
        ui.weak(format!(
            "val={:+.3} gate={:.2} | {title}",
            nn.node_value(&fk).unwrap_or(node.value),
            nn.node_gate(&fk).unwrap_or(node.value_gate)
        ));
    });

    let mut jump_to: Option<NodeKey> = None;
    egui::ScrollArea::vertical()
        .id_salt("brain_explorer_syn_scroll")
        .max_height(105.0)
        .show(ui, |ui| {
            let mut rows = 0usize;
            for &(id, ref c) in &nn.connections {
                if !c.active {
                    continue;
                }
                let role = if c.from == fk {
                    Some(("OUT", c.to))
                } else if c.to == fk {
                    Some(("IN", c.from))
                } else if c.gater == Some(fk) {
                    Some(("GATE", c.to))
                } else if c.modulator == Some(fk) {
                    Some(("MOD", c.to))
                } else {
                    None
                };
                if let Some((tag, peer)) = role {
                    rows += 1;
                    let pg = nn.get_node(&peer).map(|n| n.genre).unwrap_or(Genre::Hidden);
                    let fw = nn.conn_fast_weight(id);
                    let rtag = if c.recurrent { "R" } else { "FF" };
                    ui.horizontal(|ui| {
                        ui.weak(format!("#{id:<4} {tag:<4} {rtag}"));
                        if ui
                            .small_button(format!("{} ({peer})", node_short_name(peer, pg)))
                            .clicked()
                        {
                            jump_to = Some(peer);
                        }
                        ui.monospace(format!("w={:+.2} Δ={:+.2}", c.weight, fw));
                        if c.plasticity.abs() >= rusty_neat::PLASTICITY_EPS {
                            ui.colored_label(
                                egui::Color32::from_rgb(188, 78, 245),
                                format!("η={:+.2}", c.plasticity),
                            );
                        }
                    });
                }
            }
            if rows == 0 {
                ui.weak("No active synapses connected to this node.");
            }
        });
    if let Some(target) = jump_to {
        explorer.focused_node = Some(target);
    }
}

fn draw_egui_history_plot(ui: &mut egui::Ui, hist: &HistoryPlot, w: f32, h: f32) {
    let (response, painter) = ui.allocate_painter(egui::vec2(w, h), egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 18, 22));
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 58, 70)),
        egui::StrokeKind::Inside,
    );

    let pad = 8.0;
    let plot = rect.shrink(pad);
    let grid_col = egui::Color32::from_rgb(40, 42, 50);

    for i in 1..4 {
        let frac = i as f32 / 4.0;
        let gy = plot.min.y + plot.height() * frac;
        painter.line_segment(
            [egui::pos2(plot.min.x, gy), egui::pos2(plot.max.x, gy)],
            egui::Stroke::new(1.0_f32, grid_col),
        );
        let gx = plot.min.x + plot.width() * frac;
        painter.line_segment(
            [egui::pos2(gx, plot.min.y), egui::pos2(gx, plot.max.y)],
            egui::Stroke::new(1.0_f32, grid_col),
        );
    }

    let max_val = if hist.show_factions {
        hist.faction_counts
            .values()
            .flat_map(|q| q.iter())
            .copied()
            .fold(10.0f32, f32::max)
    } else {
        hist.total_pop
            .iter()
            .chain(hist.food_count.iter())
            .copied()
            .fold(10.0f32, f32::max)
    };

    let plot_deque = |q: &VecDeque<f32>, col: egui::Color32| {
        if q.len() < 2 {
            return;
        }
        let n = (q.len() - 1) as f32;
        let pts: Vec<egui::Pos2> = q
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let x = plot.min.x + plot.width() * (i as f32 / n);
                let y = plot.max.y - plot.height() * (v / max_val).clamp(0.0, 1.0);
                egui::pos2(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, col)));
    };

    if hist.show_factions {
        let mut sorted_sids: Vec<usize> = hist.faction_counts.keys().copied().collect();
        sorted_sids.sort_unstable();
        for sid in sorted_sids {
            if let Some(q) = hist.faction_counts.get(&sid) {
                let rgb = faction_color_rgb(sid);
                plot_deque(q, egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
            }
        }
    } else {
        plot_deque(&hist.food_count, egui::Color32::from_rgb(72, 200, 118));
        plot_deque(&hist.total_pop, egui::Color32::from_rgb(235, 82, 78));
    }

    painter.text(
        egui::pos2(plot.min.x + 2.0, plot.min.y + 2.0),
        egui::Align2::LEFT_TOP,
        format!("max {:.0} ({}s)", max_val, hist.samples),
        egui::FontId::monospace(10.0),
        egui::Color32::from_rgb(165, 170, 182),
    );

    if let Some(hp) = response.hover_pos()
        && plot.contains(hp)
        && !hist.total_pop.is_empty()
    {
        let frac = ((hp.x - plot.min.x) / plot.width().max(1.0)).clamp(0.0, 1.0);
        let max_idx = hist.total_pop.len() - 1;
        let idx = (frac * max_idx as f32).round() as usize;
        let vx = plot.min.x + plot.width() * (idx as f32 / max_idx.max(1) as f32);
        painter.line_segment(
            [egui::pos2(vx, plot.min.y), egui::pos2(vx, plot.max.y)],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(220, 224, 236, 90)),
        );
        let sample_t = hist.samples.saturating_sub(max_idx - idx);
        let mut tip = format!("Sample ~{sample_t}s");
        if hist.show_factions {
            let mut sids: Vec<usize> = hist.faction_counts.keys().copied().collect();
            sids.sort_unstable();
            for sid in sids {
                if let Some(v) = hist.faction_counts.get(&sid).and_then(|q| q.get(idx))
                    && *v > 0.0
                {
                    tip.push_str(&format!("\nC{sid}: {:.0}", v));
                }
            }
        } else {
            let pop_v = hist.total_pop.get(idx).copied().unwrap_or(0.0);
            let food_v = hist.food_count.get(idx).copied().unwrap_or(0.0);
            tip.push_str(&format!("\nPop: {pop_v:.0}\nFood: {food_v:.0}"));
        }
        response.on_hover_text(tip);
    }
}
