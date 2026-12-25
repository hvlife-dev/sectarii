use std::collections::{HashMap, VecDeque};

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    ecs::system::SystemParam,
    prelude::*,
    window::PrimaryWindow,
};
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};
use rand::RngExt;
use rusty_neat::{NN, RgbaColor, chop_dashed_2d, chop_polyline_dashed_2d};

use crate::{
    AppState, Handlers, Hp, Satiety, SimParams, Stamina, WorldStats,
    camera::{CameraController, CameraMode, MainCamera, SelectionState, UiInputGuard},
    faction::{AbilityState, Structure, StructureKind, Traits, draw_effects_gizmos},
    food::{Food, FoodKind},
    save::{
        LaunchConfig, SaveVault, build_saved_faction, save_ecosystem_to_disk, save_faction_to_disk,
    },
    sectarii::{
        Age, Brain, Neat, SIGHT_CIRCLE_R, SIGHT_CONE_HALF_W, SIGHT_CONE_LEN, Sectarian,
        SensorSight, Species, TOUCH_RADIUS, faction_color_rgb,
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
            .add_systems(OnEnter(AppState::Running), reset_ui_on_enter)
            .add_systems(
                Update,
                (
                    sample_history,
                    hover_and_pick_system,
                    draw_sensor_ranges_gizmos,
                    draw_effects_gizmos,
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
struct MenuUiState {
    tab_load: bool,
    selected_factions: Vec<bool>,
    only_seeded: bool,
    eco_save_name: String,
}

impl Default for MenuUiState {
    fn default() -> Self {
        Self {
            tab_load: false,
            selected_factions: Vec::new(),
            only_seeded: false,
            eco_save_name: "eco_1".to_string(),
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
    let world_pos = ray.origin.truncate();
    let pick_radius = (85.0 * ctrl.scale.max(0.6)).clamp(45.0, 260.0);

    let closest = sectarii
        .iter()
        .map(|(e, tf, b)| (e, b.key, tf.translation.truncate().distance(world_pos)))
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
        + (rot * Vec3::new(-SIGHT_CONE_HALF_W * sight_mul, SIGHT_CONE_LEN * sight_mul, 0.0))
            .truncate();
    let tip_r = pos
        + (rot * Vec3::new(SIGHT_CONE_HALF_W * sight_mul, SIGHT_CONE_LEN * sight_mul, 0.0))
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
                    ui.add(egui::DragValue::new(&mut params.world_seed).speed(1));
                    if ui.button("Random").clicked() {
                        let mut rng = rand::rng();
                        params.world_seed = rng.random_range(1..999_999);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut params.initial_population, 100..=1500)
                        .text("Initial Population"),
                );
                ui.add(
                    egui::Slider::new(&mut params.max_population, 200..=2500)
                        .text("Max Population"),
                );
                ui.add(
                    egui::Slider::new(&mut params.target_factions, 2..=18)
                        .text("Target Factions"),
                );
                ui.add(
                    egui::Slider::new(&mut params.max_food, 500..=8000)
                        .text("Max Food"),
                );
                ui.add(
                    egui::Slider::new(&mut params.noise_patchiness, 0.3..=2.5)
                        .text("Perlin Patchiness"),
                );
                ui.add(
                    egui::Slider::new(&mut params.obstacle_count, 0..=80)
                        .text("Reef Obstacles"),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut params.kin_sharing, "Kin Cooperation");
                    ui.checkbox(&mut params.plasticity, "Hebbian Plasticity");
                    ui.checkbox(&mut params.carrion_drops, "Carrion");
                    ui.checkbox(&mut params.structures_enabled, "Structures");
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

    let pointer_in_win = win_resp.as_ref().is_some_and(|r| {
        ctx.input(|i| {
            i.pointer
                .interact_pos()
                .or_else(|| i.pointer.hover_pos())
                .is_some_and(|p| r.response.rect.contains(p))
        })
    });
    guard.pointer_over_ui =
        pointer_in_win || ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    guard.keyboard_over_ui = ctx.egui_wants_keyboard_input();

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
    stats: Res<'w, WorldStats>,
    world_map: Res<'w, WorldMap>,
    neat: Res<'w, Neat>,
    handlers: Res<'w, Handlers>,
    hist: ResMut<'w, HistoryPlot>,
    vault: ResMut<'w, SaveVault>,
    menu: ResMut<'w, MenuUiState>,
    next_state: ResMut<'w, NextState<AppState>>,
}

fn running_ui(
    mut contexts: EguiContexts,
    mut r: RunningUiRes,
    foods: Query<&FoodKind, With<Food>>,
    structures: Query<&Structure>,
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
        ),
        With<Sectarian>,
    >,
) -> Result {
    let ctx = contexts.ctx_mut()?;

    let diagnostics = &r.diagnostics;
    let ctrl = &mut r.ctrl;
    let sel = &mut r.sel;
    let params = &mut r.params;
    let stats = &r.stats;
    let world_map = &r.world_map;
    let neat = &r.neat;
    let handlers = &r.handlers;
    let hist = &mut r.hist;
    let vault = &mut r.vault;
    let menu = &mut r.menu;
    let next_state = &mut r.next_state;

    // Count food by biome niche
    let (mut flora_n, mut spore_b_n, mut nectar_n, mut carrion_n) = (0usize, 0usize, 0usize, 0usize);
    for k in &foods {
        match k {
            FoodKind::Flora => flora_n += 1,
            FoodKind::SporeB => spore_b_n += 1,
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

    for (e, tf, brain, sp, _, _, _, _, _, traits, _) in &sectarii {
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
                if let Ok((_, _, br, _, _, _, _, _, _, _, _)) = sectarii.get(fe) {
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
    let hovered_info = sel
        .hovered_entity
        .and_then(|e| sectarii.get(e).ok())
        .map(|(_, _, b, sp, hp, _, _, _, _, _, _)| (b.key, sp.0, hp.0));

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
                    let polarity = world_map.spore_polarity();
                    let (season_lbl, season_col) = if polarity >= 0.15 {
                        ("Emerald+", egui::Color32::from_rgb(72, 232, 142))
                    } else if polarity <= -0.15 {
                        ("Violet+", egui::Color32::from_rgb(198, 118, 248))
                    } else {
                        ("Shift", egui::Color32::from_rgb(230, 210, 120))
                    };
                    egui::Grid::new("world_readout_grid")
                        .num_columns(2)
                        .spacing([8.0, 2.0])
                        .max_col_width(col_w)
                        .show(ui, |ui| {
                            ui.label(format!(
                                "Pop: {}/{} (min {})",
                                total_pop, params.max_population, params.min_population
                            ));
                            ui.label(format!(
                                "Clans: {} (schism {:.2})",
                                factions.len(),
                                params.schism_threshold
                            ));
                            ui.end_row();
                            ui.label(format!(
                                "Food: {} (E:{} V:{})",
                                flora_n + spore_b_n + nectar_n + carrion_n,
                                flora_n,
                                spore_b_n
                            ));
                            ui.horizontal(|ui| {
                                ui.label(format!("N:{} C:{} ", nectar_n, carrion_n));
                                ui.colored_label(season_col, season_lbl);
                            });
                            ui.end_row();
                            ui.label(format!(
                                "B:{} | D:{} | Sch:{}",
                                stats.births, stats.deaths, stats.schisms
                            ));
                            let pause_tag = if params.paused { " [P]" } else { "" };
                            ui.label(format!(
                                "FPS:{:.0} | T:{:.0}s{}",
                                fps, stats.elapsed_sim, pause_tag
                            ));
                            ui.end_row();
                            ui.label(format!(
                                "K:{} | Sh:{} | Ab:{}",
                                stats.predation_kills, stats.kin_shares, stats.ability_uses
                            ));
                            ui.label(format!(
                                "St:{} (W{} F{} H{})",
                                wall_n + farm_n + hive_n,
                                wall_n,
                                farm_n,
                                hive_n
                            ));
                            ui.end_row();
                            ui.label(format!(
                                "Met:{:.2} Atk:{:.2} Rep:{:.2}",
                                params.metabolism, params.attack_power, params.reproduction_threshold
                            ));
                            ui.label(format!(
                                "Seed:{} Z:{:.2}x",
                                world_map.seed, ctrl.scale
                            ));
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
                        ui.add(egui::Slider::new(&mut params.sim_speed, 0.0..=8.0).text("Speed"));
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
                            );
                            ui.add(
                                egui::Slider::new(&mut params.food_spawn_per_tick, 1..=25)
                                    .text("Food Regrowth"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.noise_patchiness, 0.3..=2.5)
                                    .text("Patchiness"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.metabolism, 0.2..=3.0)
                                    .text("Metabolism"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.attack_power, 0.0..=3.0)
                                    .text("Attack Power"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.reproduction_threshold, 1.1..=2.0)
                                    .text("Repro Thresh"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.schism_threshold, 1.2..=5.0)
                                    .text("Schism Dist"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.target_factions, 2..=12)
                                    .text("Init Clans"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.max_population, 200..=2500)
                                    .text("Max Population"),
                            );
                            ui.add(
                                egui::Slider::new(&mut params.max_structures, 0..=600)
                                    .text("Max Structs"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut params.kin_sharing, "Kin Share");
                                ui.checkbox(&mut params.structures_enabled, "Structs");
                                ui.checkbox(&mut params.carrion_drops, "Carrion");
                                ui.checkbox(&mut params.plasticity, "Plasticity");
                                ui.checkbox(&mut params.pruning, "Prune");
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
                                    "Clan #{}: {}\nPop: {} ({:.1}%)  Gen: {}  AvgFit: {:.1}\nWeapon: {}  Craft: {}\nPhysique: {:.2}  Social: {:.2}  Sense: {:.2}\nFloraEff: {:.2}x  NectarEff: {:.2}x  MeatEff: {:.2}x\nKin Shares: {:.1}  Kills: {}  Structs W/F/H: {}/{}/{}",
                                    f.id,
                                    f.doctrine,
                                    f.pop,
                                    pct,
                                    f.max_gen,
                                    f.avg_fit,
                                    f.avg_traits.weapon_kind().label(),
                                    f.avg_traits.structure_kind().label(),
                                    f.avg_traits.physique,
                                    f.avg_traits.social,
                                    f.avg_traits.sense,
                                    f.avg_traits.flora_digest_efficiency(),
                                    f.avg_traits.nectar_efficiency(),
                                    f.avg_traits.meat_efficiency(),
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
                        ctrl.focus_world_point(pos);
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
                        if let Some((hk, hsp, hhp)) = hovered_info {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.weak(format!("Hover #{hk} C{hsp} HP:{hhp:.1}"));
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
                        let (active_conns, plastic_conns, mod_conns, rec_conns, gate_conns) = nn_opt
                            .map(|nn| {
                                let mut a = 0usize;
                                let mut p = 0usize;
                                let mut m = 0usize;
                                let mut rc = 0usize;
                                let mut g = 0usize;
                                for (_, c) in &nn.connections {
                                    if !c.active {
                                        continue;
                                    }
                                    a += 1;
                                    if c.plasticity.abs() >= rusty_neat::PLASTICITY_EPS {
                                        p += 1;
                                        if c.modulator.is_some() {
                                            m += 1;
                                        }
                                    }
                                    if c.recurrent {
                                        rc += 1;
                                    }
                                    if c.gater.is_some() {
                                        g += 1;
                                    }
                                }
                                (a, p, m, rc, g)
                            })
                            .unwrap_or((0, 0, 0, 0, 0));
                        let plast_pct = if active_conns > 0 {
                            (plastic_conns as f32 / active_conns as f32) * 100.0
                        } else {
                            0.0
                        };
                        let nodes_cnt = nn_opt.map(|nn| nn.nodes.len()).unwrap_or(0);
                        let fit = nn_opt.map(|nn| nn.fitness).unwrap_or(0.0);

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
                        ));
                        ui.add(
                            egui::Label::new(format!(
                                "Biome: {} | Atk: {} ({}) | Build: {} ({})",
                                biome,
                                traits.weapon_kind().label(),
                                abil.abilities_used,
                                traits.structure_kind().label(),
                                abil.structures_built
                            ))
                            .wrap(),
                        );
                        ui.weak(format!(
                            "Traits P:{:.2} S:{:.2} E:{:.2} | Pack K:{} R:{} | Fit:{:.1}",
                            traits.physique,
                            traits.social,
                            traits.sense,
                            sensor.kin_nearby,
                            sensor.rival_nearby,
                            fit
                        ));
                        ui.weak(format!(
                            "N:{} C:{} (Pl:{} [{:.0}%] Mod:{} Rec:{} Gt:{})",
                            nodes_cnt,
                            active_conns,
                            plastic_conns,
                            plast_pct,
                            mod_conns,
                            rec_conns,
                            gate_conns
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
                        ));

                        ui.add(
                            egui::ProgressBar::new((hp.0 * 0.5).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(160, 46, 46))
                                .text(format!("HP: {:.2}", hp.0)),
                        );
                        ui.add(
                            egui::ProgressBar::new((satiety.0 * 0.5).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(46, 145, 68))
                                .text(format!("Satiety: {:.2}", satiety.0)),
                        );
                        ui.add(
                            egui::ProgressBar::new((stamina.0 * 0.5).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(48, 102, 178))
                                .text(format!("Stamina: {:.2}", stamina.0)),
                        );
                        ui.add(
                            egui::ProgressBar::new((brain.linvel / 50.0).clamp(0.0, 1.0))
                                .fill(egui::Color32::from_rgb(140, 122, 42))
                                .text(format!(
                                    "V:{:.1} T{:+.1} S{:+.1} Sc{:+.1} A{:+.1} B{:+.1}",
                                    brain.linvel,
                                    brain.last_outputs[0],
                                    brain.last_outputs[1],
                                    brain.last_outputs[2],
                                    brain.last_outputs[3],
                                    brain.last_outputs[4]
                                )),
                        );

                        ui.add_space(4.0);

                        // --- 4. REUSED BEZIER BRAIN TOPOLOGY ---
                        if let Some(nn) = nn_opt {
                            draw_egui_bezier_network(ui, nn, inner_w, 215.0);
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

    let pointer_in_panel = ctx.input(|i| {
        i.pointer
            .interact_pos()
            .or_else(|| i.pointer.hover_pos())
            .is_some_and(|p| panel_resp.response.rect.contains(p))
    });
    r.guard.pointer_over_ui =
        pointer_in_panel || ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    r.guard.keyboard_over_ui = ctx.egui_wants_keyboard_input();

    Ok(())
}

#[inline]
fn to_c32(c: RgbaColor) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.0, c.1, c.2, c.3)
}

/// Renders `NN::build_visual_graph` directly using `rusty_neat`'s Bezier curves, self-loops,
/// dashed control links, memory rings, labels, and legend.
fn draw_egui_bezier_network(ui: &mut egui::Ui, nn: &NN, w: f32, h: f32) {
    let graph = nn.build_visual_graph(14);
    let (response, painter) = ui.allocate_painter(egui::vec2(w, h), egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, to_c32(graph.bg));
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 58, 70)),
        egui::StrokeKind::Inside,
    );

    let legend_h = 18.0;
    let body = egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, rect.max.y - legend_h));
    let pad = 12.0;
    let gx = body.min.x + pad;
    let gy = body.min.y + pad;
    let gw = (body.width() - 2.0 * pad).max(1.0);
    let gh = (body.height() - 2.0 * pad).max(1.0);
    let to_pos = |p: (f32, f32)| -> (f32, f32) { (gx + p.0 * gw, gy + p.1 * gh) };
    let to_egui = |p: (f32, f32)| -> egui::Pos2 { egui::pos2(p.0, p.1) };

    for curve in &graph.curves {
        let col = to_c32(curve.color);
        let thick = curve.width.clamp(0.8, 3.6);
        let pts: Vec<(f32, f32)> = curve.points.iter().map(|&p| to_pos(p)).collect();
        if curve.dashed {
            for [a, b] in chop_polyline_dashed_2d(&pts, 5.0, 3.5) {
                painter.line_segment([to_egui(a), to_egui(b)], egui::Stroke::new(thick, col));
            }
        } else {
            let epts: Vec<egui::Pos2> = pts.into_iter().map(to_egui).collect();
            painter.add(egui::Shape::line(epts, egui::Stroke::new(thick, col)));
        }
    }

    for sl in &graph.self_loops {
        let (fx, fy) = to_pos(sl.node_pos);
        painter.circle_stroke(
            egui::pos2(fx, fy - 10.0),
            7.5,
            egui::Stroke::new(sl.width.clamp(0.8, 3.2), to_c32(sl.color)),
        );
    }

    for link in &graph.control_links {
        let a = to_pos(link.from);
        let b = to_pos(link.to);
        let col = to_c32(link.color);
        for [s0, s1] in chop_dashed_2d(a, b, 4.5, 3.0) {
            painter.line_segment([to_egui(s0), to_egui(s1)], egui::Stroke::new(1.0_f32, col));
        }
        if link.dot_radius > 0.0 {
            painter.circle_filled(to_egui(b), link.dot_radius.min(2.4), col);
        }
    }

    let r = if graph.max_layer_size > 12 { 5.4 } else { 6.6 };
    let hover_pos = response.hover_pos();
    let mut hovered_tip: Option<String> = None;

    for node in &graph.nodes {
        let p = to_egui(to_pos(node.pos));
        if let Some((rw, col)) = node.latch_ring {
            painter.circle_stroke(p, r + 3.6, egui::Stroke::new(rw.min(1.8), to_c32(col)));
        }
        if let Some((rw, col)) = node.leaky_ring {
            painter.circle_stroke(p, r + 2.0, egui::Stroke::new(rw.min(1.8), to_c32(col)));
        }
        painter.circle_filled(p, r, to_c32(node.fill));
        painter.circle_stroke(p, r, egui::Stroke::new(0.9_f32, to_c32(node.border)));

        if let Some(hp) = hover_pos
            && hp.distance(p) <= r + 4.0
        {
            hovered_tip = Some(format!(
                "Node {} ({:?})\nFunc: {:?}\nVal: {:+.3}  Gate: {:.2}\nAlpha: {:.3}  Latch: {:?}",
                node.label,
                node.genre,
                node.act_func,
                node.value,
                node.value_gate,
                node.alpha,
                node.mem_gater.map(|k| format!("{}", k))
            ));
        }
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
}
