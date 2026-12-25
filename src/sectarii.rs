use std::f32::consts::PI;

use avian2d::prelude::*;
use bevy::prelude::*;
use rand::RngExt;
use rusty_neat::{ActFunc, NN, NeatContinous, PLASTICITY_EPS, Species as NeatSpecies};

use crate::{
    AppState, GameLayer, Handlers, Hp, Satiety, SimParams, Stamina, WorldEntity, WorldStats,
    faction::{AbilityState, Structure, StructureKind, Traits, VisualEffects},
    food::{Food, FoodKind},
    save::LaunchConfig,
    sim_active,
    world::WorldMap,
};

pub const SIGHT_CONE_LEN: f32 = 185.0;
pub const SIGHT_CONE_HALF_W: f32 = 92.0;
pub const SIGHT_CIRCLE_R: f32 = 42.0;
pub const CROWD_RADIUS: f32 = 44.0;
pub const PACK_RADIUS: f32 = 115.0;
pub const TOUCH_RADIUS: f32 = 7.5;
const GRID_CELL: f32 = 215.0;
const FOOD_TOUCH_R2: f32 = (TOUCH_RADIUS + 6.5) * (TOUCH_RADIUS + 6.5);
const SECT_TOUCH_R2: f32 = (TOUCH_RADIUS + 6.0) * (TOUCH_RADIUS + 6.0);
const KIN_SHARE_R2: f32 = 52.0 * 52.0;
const STRUCT_TOUCH_R2: f32 = 22.0 * 22.0;

#[derive(Resource, Default)]
pub struct SpatialGrid {
    origin: f32,
    inv_cell: f32,
    pub dims: usize,
    food_head: Vec<u32>,
    food_next: Vec<u32>,
    foods: Vec<(Entity, Vec2, f32)>,
    pub sect_head: Vec<u32>,
    pub sect_next: Vec<u32>,
    pub sects: Vec<(Entity, Vec2, usize)>,
    pub struct_head: Vec<u32>,
    pub struct_next: Vec<u32>,
    pub structs: Vec<(Entity, Vec2, usize, StructureKind)>,
}

impl SpatialGrid {
    fn reset(&mut self, world_half_size: f32) {
        let half = world_half_size.max(500.0) + 200.0;
        let origin = -half;
        let dims = (((half * 2.0) / GRID_CELL).ceil() as usize).max(1);
        let cells = dims * dims;
        if self.dims != dims || (self.origin - origin).abs() > 1.0 {
            self.origin = origin;
            self.inv_cell = 1.0 / GRID_CELL;
            self.dims = dims;
            self.food_head.resize(cells, u32::MAX);
            self.sect_head.resize(cells, u32::MAX);
            self.struct_head.resize(cells, u32::MAX);
        }
        self.food_head.fill(u32::MAX);
        self.sect_head.fill(u32::MAX);
        self.struct_head.fill(u32::MAX);
        self.food_next.clear();
        self.foods.clear();
        self.sect_next.clear();
        self.sects.clear();
        self.struct_next.clear();
        self.structs.clear();
    }

    #[inline]
    pub fn cell_1d(&self, v: f32) -> isize {
        let idx = ((v - self.origin) * self.inv_cell).floor() as isize;
        idx.clamp(0, (self.dims as isize) - 1)
    }

    #[inline]
    fn cell_idx(&self, pos: Vec2) -> usize {
        let cx = self.cell_1d(pos.x) as usize;
        let cy = self.cell_1d(pos.y) as usize;
        cy * self.dims + cx
    }
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SectariiSimSet;

pub struct SectariiPlugin;

impl Plugin for SectariiPlugin {
    fn build(&self, app: &mut App) {
        let template = build_template_nn(true);
        let neat = NeatContinous::new(&template, 1, 8);

        app.insert_resource(Neat(neat))
            .insert_resource(SpatialGrid::default())
            .insert_resource(VisualEffects::default())
            .insert_resource(UpdateTimer(Timer::from_seconds(10.0, TimerMode::Repeating)))
            .add_systems(
                OnEnter(AppState::Running),
                setup_sectarii.after(crate::world::WorldEnvReady),
            )
            .add_systems(
                FixedUpdate,
                (
                    rebuild_spatial_grid,
                    sensor_sight,
                    sensor_steal,
                    crate::faction::ability_and_build_system,
                    crate::faction::structure_tick_system,
                    crate::faction::venom_tick_system,
                    reproduction_system,
                    update_system,
                    evaluate_neat,
                )
                    .chain()
                    .in_set(SectariiSimSet)
                    .run_if(in_state(AppState::Running))
                    .run_if(sim_active),
            );
    }
}

pub fn build_template_nn(plasticity: bool) -> NN {
    let mut agent = NN::new(
        16,
        5,
        Some((0, 0)),
        true,
        0.65,
        ActFunc::HyperbolicTangent,
        &[
            ActFunc::HyperbolicTangent,
            ActFunc::SigmoidBipolar,
            ActFunc::SELU,
            ActFunc::Identity,
            ActFunc::Sinusoid,
        ],
    );
    agent.set_plasticity(plasticity);
    agent.set_chances(&[180, 24, 10, 14, 4, 2, 2, 10, 18, 12, 3, 8, 6]);
    agent
}

pub fn scrub_micro_plasticity(nn: &mut NN) {
    for (_, c) in &mut nn.connections {
        if c.plasticity.abs() < PLASTICITY_EPS {
            c.plasticity = 0.0;
            c.modulator = None;
        }
    }
}

pub fn upgrade_nn_io(nn: &mut NN) {
    while nn.size.0 < 17 && nn.add_input() {}
    while nn.size.1 < 5 && nn.add_output(&ActFunc::HyperbolicTangent) {}
    scrub_micro_plasticity(nn);
    nn.compile();
}

#[derive(Component)]
pub struct Brain {
    pub key: usize,
    pub fitness: (f32, f32), // (foraging, social/combat)
    pub food_eaten: f32,
    pub damage_dealt: f32,
    pub kin_shared: f32,
    pub kills: usize,
    pub linvel: f32,
    pub angvel: f32,
    pub last_outputs: [f32; 5],
    pub prev_vital: f32,
    pub coop_bonus: f32,
    pub reward_signal: f32,
    pub generation: usize,
}

impl Brain {
    pub fn new(key: usize, generation: usize) -> Self {
        Self {
            key,
            fitness: (0.0, 0.0),
            food_eaten: 0.0,
            damage_dealt: 0.0,
            kin_shared: 0.0,
            kills: 0,
            linvel: 0.0,
            angvel: 0.0,
            last_outputs: [0.0; 5],
            prev_vital: 2.0,
            coop_bonus: 0.0,
            reward_signal: 0.0,
            generation,
        }
    }
}

#[derive(Component, Clone)]
pub struct Age(pub f32);

#[derive(Component, Clone)]
pub struct Species(pub usize);

#[derive(Component, Clone)]
pub struct Sectarian;

#[derive(Component, Clone, Default)]
pub struct SensorSight {
    pub food: (f32, f32),
    pub kin: (f32, f32),
    pub rival: (f32, f32),
    pub allied_struct: (f32, f32),
    pub food_target: Option<Vec2>,
    pub food_cue: f32,
    pub kin_target: Option<Vec2>,
    pub rival_target: Option<Vec2>,
    pub struct_target: Option<Vec2>,
    pub local_crowd: u16,
    pub kin_nearby: u16,
    pub rival_nearby: u16,
}

#[derive(Resource)]
pub struct Neat(pub NeatContinous);

#[derive(Resource)]
struct UpdateTimer(Timer);

pub fn faction_color_rgb(species: usize) -> [u8; 3] {
    let hue = ((species * 137) % 360) as f32;
    let c = Color::hsv(hue, 0.85, 0.96).to_srgba();
    [
        (c.red * 255.0) as u8,
        (c.green * 255.0) as u8,
        (c.blue * 255.0) as u8,
    ]
}

pub(crate) fn ensure_faction_assets(
    species: usize,
    handlers: &mut Handlers,
    materials: &mut Assets<ColorMaterial>,
) {
    let rgb = *handlers
        .color_sectarii
        .entry(species)
        .or_insert_with(|| faction_color_rgb(species));
    handlers
        .material_sectarii
        .entry(species)
        .or_insert_with(|| materials.add(Color::srgb_u8(rgb[0], rgb[1], rgb[2])));
    handlers
        .mat_struct_sectarii
        .entry(species)
        .or_insert_with(|| materials.add(Color::srgba_u8(rgb[0], rgb[1], rgb[2], 188)));
}

fn update_system(
    mut commands: Commands,
    time: Res<Time>,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    mut timer: ResMut<UpdateTimer>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    sectarii: Query<(&Brain, &Species, &Traits, &Transform), With<Sectarian>>,
) {
    neat.0.species_amount = params.target_factions.max(2);

    if timer.0.tick(time.delta()).just_finished() {
        let stale: Vec<usize> = handlers
            .material_sectarii
            .keys()
            .filter(|k| !neat.0.species_table.contains_key(*k))
            .copied()
            .collect();
        for k in stale {
            handlers.material_sectarii.remove(&k);
            handlers.mat_struct_sectarii.remove(&k);
            handlers.color_sectarii.remove(&k);
        }
    }

    if let Some((cur_plast, cur_prune)) = neat
        .0
        .agents
        .values()
        .next()
        .map(|s| (s.get_plasticity(), s.get_pruning().0))
    {
        if cur_plast != params.plasticity {
            neat.0.set_plasticity(params.plasticity);
        }
        if cur_prune != params.pruning {
            neat.0.set_pruning(params.pruning, 0.2);
        }
    }

    let pop = sectarii.iter().len();
    let mut rng = rand::rng();
    let bound = (params.world_half_size - 600.0).max(500.0);

    // Rescue below min_population round-robin across surviving clans so no single winner wipes out diversity
    if pop < params.min_population && !neat.0.agents.is_empty() {
        let mut by_clan: std::collections::HashMap<usize, Vec<(usize, f32, Traits, Vec3)>> =
            std::collections::HashMap::new();
        for (b, sp, t, tf) in &sectarii {
            let fit = neat
                .0
                .agents
                .get(&b.key)
                .map(|a| a.fitness)
                .unwrap_or(0.0);
            by_clan
                .entry(sp.0)
                .or_default()
                .push((b.key, fit, *t, tf.translation));
        }
        let mut clan_ids: Vec<usize> = by_clan.keys().copied().collect();
        clan_ids.sort_unstable();
        for list in by_clan.values_mut() {
            list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }

        if !clan_ids.is_empty() {
            let to_spawn = (params.min_population - pop).min(4);
            for i in 0..to_spawn {
                let sid = clan_ids[i % clan_ids.len()];
                let (parent_key, _, ptraits, ppos) = by_clan[&sid][0];
                let child_key = neat.0.offspring_asexual(&parent_key);
                neat.0.assign_fixed_species(child_key, sid);
                let generation = neat
                    .0
                    .agents
                    .get(&child_key)
                    .map(|a| a.generation)
                    .unwrap_or(0);
                let ctraits = Traits::crossover_mutate(&ptraits, None, false, &mut rng);
                ensure_faction_assets(sid, &mut handlers, &mut materials);
                let offset = Vec2::new(
                    rng.random_range(-260.0..260.0),
                    rng.random_range(-260.0..260.0),
                );
                let spawn_p = (ppos.truncate() + offset).clamp(Vec2::splat(-bound), Vec2::splat(bound));
                let mut tr = Transform::from_xyz(spawn_p.x, spawn_p.y, 0.0);
                tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
                spawn_sectarian_ext(
                    &mut commands,
                    &handlers,
                    child_key,
                    sid,
                    generation,
                    tr,
                    1.0,
                    1.05,
                    1.0,
                    Vec2::ZERO,
                    ctraits,
                );
            }
        }
    }

    // If total monoculture occurs (fewer than 2 clans), immigrate one distinct founder band
    if neat.0.species_table.len() < 2 && pop < params.max_population / 2 {
        let mut best_pt = Vec2::ZERO;
        let mut best_score = -1.0f32;
        for _ in 0..8 {
            let cand = Vec2::new(
                rng.random_range(-bound * 0.75..bound * 0.75),
                rng.random_range(-bound * 0.75..bound * 0.75),
            );
            let score = world_map.fertility_at(cand, params.noise_patchiness);
            if score > best_score {
                best_score = score;
                best_pt = cand;
            }
        }
        let template = build_template_nn(params.plasticity);
        let new_sid = neat.0.species_table.keys().max().copied().unwrap_or(0) + 1;
        let base_traits = Traits::for_founder_species(new_sid, &mut rng);
        let mut founder_nn = template;
        for _ in 0..10 {
            founder_nn.mutate();
        }
        founder_nn.set_plasticity(params.plasticity);
        founder_nn.set_pruning(params.pruning, 0.2);
        let mut sp_rec = NeatSpecies::new(0.0);
        sp_rec.size = 0;
        neat.0.species_table.insert(new_sid, sp_rec);
        ensure_faction_assets(new_sid, &mut handlers, &mut materials);
        for i in 0..6 {
            let mut nn = founder_nn.clone();
            nn.species = new_sid;
            nn.reset_state();
            if i > 0 {
                nn.mutate();
            }
            let key = neat.0.insert_agent(nn);
            neat.0.assign_fixed_species(key, new_sid);
            let traits = Traits::crossover_mutate(&base_traits, None, false, &mut rng);
            let p = (best_pt
                + Vec2::new(
                    rng.random_range(-180.0..180.0),
                    rng.random_range(-180.0..180.0),
                ))
            .clamp(Vec2::splat(-bound), Vec2::splat(bound));
            let mut tr = Transform::from_xyz(p.x, p.y, 0.0);
            tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
            spawn_sectarian_ext(
                &mut commands,
                &handlers,
                key,
                new_sid,
                0,
                tr,
                1.0,
                1.1,
                1.0,
                Vec2::ZERO,
                traits,
            );
        }
    }
}

fn reproduction_system(
    mut commands: Commands,
    params: Res<SimParams>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut entities: Query<
        (
            &mut Satiety,
            &Hp,
            &Brain,
            &Species,
            &Traits,
            &mut AbilityState,
            &Transform,
        ),
        With<Sectarian>,
    >,
) {
    let cur_pop = entities.iter().len();
    if cur_pop >= params.max_population {
        return;
    }

    let mut ready_parents: Vec<(usize, usize, Traits, Vec3)> = Vec::new();
    let mut potential_mates: Vec<(usize, usize, Traits, Vec3, f32)> = Vec::new();
    let mut clan_trait_sum: std::collections::HashMap<usize, ([f32; 5], usize)> =
        std::collections::HashMap::new();

    for (mut satiety, hp, brain, species, traits, mut abil, transform) in &mut entities {
        let entry = clan_trait_sum
            .entry(species.0)
            .or_insert(([0.0; 5], 0));
        entry.0[0] += traits.physique;
        entry.0[1] += traits.weapon;
        entry.0[2] += traits.craft;
        entry.0[3] += traits.social;
        entry.0[4] += traits.sense;
        entry.1 += 1;

        if satiety.0 > params.reproduction_threshold && hp.0 > 0.65 && abil.repro_cd <= 0.0 {
            satiety.0 -= 0.80;
            abil.repro_cd = 10.0;
            ready_parents.push((brain.key, species.0, *traits, transform.translation));
        } else if satiety.0 > 0.7 {
            potential_mates.push((
                brain.key,
                species.0,
                *traits,
                transform.translation,
                satiety.0,
            ));
        }
    }

    if ready_parents.is_empty() {
        return;
    }
    let room = params.max_population.saturating_sub(cur_pop);
    ready_parents.truncate(room);

    let mut rng = rand::rng();
    let mate_r2 = params.local_mating_radius * params.local_mating_radius;
    let max_clans = (params.target_factions.max(2) * 2).min(18);

    for (pkey, psid, ptrait, ppos) in ready_parents {
        if !neat.0.agents.contains_key(&pkey) {
            continue;
        }
        let local_mate = potential_mates
            .iter()
            .filter(|&&(mk, msid, _, mpos, _)| {
                mk != pkey
                    && msid == psid
                    && mpos.truncate().distance_squared(ppos.truncate()) <= mate_r2
                    && neat.0.agents.contains_key(&mk)
            })
            .min_by(|a, b| {
                a.3.truncate()
                    .distance_squared(ppos.truncate())
                    .partial_cmp(&b.3.truncate().distance_squared(ppos.truncate()))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|&(mk, _, mtrait, _, _)| (mk, mtrait));

        let (child_key, mate_traits) = match local_mate {
            Some((mk, mt)) => (neat.0.offspring_with(&pkey, &mk), Some(mt)),
            None => (neat.0.offspring(&pkey), None),
        };

        // Birth-locked faction inheritance; only rare organic schisms spawn a brand-new clan.
        let mut s = psid;
        neat.0.assign_fixed_species(child_key, psid);

        let clan_size = neat
            .0
            .species_table
            .get(&psid)
            .map(|sp| sp.size)
            .unwrap_or(1);
        let mut schism = false;
        if neat.0.species_table.len() < max_clans && clan_size >= 28 {
            let genetic_dist = neat.0.species_distance_to_rep(child_key, psid);
            let trait_dist = clan_trait_sum
                .get(&psid)
                .map(|&(sums, cnt)| {
                    let n = cnt.max(1) as f32;
                    let avg = Traits {
                        physique: sums[0] / n,
                        weapon: sums[1] / n,
                        craft: sums[2] / n,
                        social: sums[3] / n,
                        sense: sums[4] / n,
                    };
                    ptrait.distance(&avg)
                })
                .unwrap_or(0.0);
            if genetic_dist + 1.8 * trait_dist > params.schism_threshold && rng.random_bool(0.18) {
                s = neat.0.register_new_species(child_key);
                stats.schisms += 1;
                schism = true;
            }
        }

        let generation = neat
            .0
            .agents
            .get(&child_key)
            .map(|a| a.generation)
            .unwrap_or(0);
        let child_traits = Traits::crossover_mutate(&ptrait, mate_traits.as_ref(), schism, &mut rng);

        ensure_faction_assets(s, &mut handlers, &mut materials);
        stats.births += 1;

        let angle = rng.random_range(0.0..2.0 * PI);
        let dir = Vec2::new(angle.cos(), angle.sin());
        let dist = if schism {
            rng.random_range(76.0..120.0)
        } else {
            rng.random_range(52.0..96.0)
        };
        let spawn_pos = ppos + Vec3::new(dir.x, dir.y, 0.0) * dist;
        let mut tr = Transform::from_translation(spawn_pos);
        tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
        spawn_sectarian_ext(
            &mut commands,
            &handlers,
            child_key,
            s,
            generation,
            tr,
            0.85,
            0.62,
            0.95,
            dir * if schism { 34.0 } else { 20.0 },
            child_traits,
        );
    }
}

fn rebuild_spatial_grid(
    params: Res<SimParams>,
    mut grid: ResMut<SpatialGrid>,
    foods: Query<(Entity, &Transform, &FoodKind), With<Food>>,
    sectarii: Query<(Entity, &Transform, &Species), With<Sectarian>>,
    structs: Query<(Entity, &Transform, &Structure), With<Structure>>,
) {
    grid.reset(params.world_half_size);

    for (e, tf, kind) in &foods {
        let pos = tf.translation.truncate();
        if !pos.x.is_finite() || !pos.y.is_finite() {
            continue;
        }
        let cell = grid.cell_idx(pos);
        let idx = grid.foods.len() as u32;
        grid.foods.push((e, pos, kind.morph_cue()));
        let prev = grid.food_head[cell];
        grid.food_next.push(prev);
        grid.food_head[cell] = idx;
    }

    for (e, tf, sp) in &sectarii {
        let pos = tf.translation.truncate();
        if !pos.x.is_finite() || !pos.y.is_finite() {
            continue;
        }
        let cell = grid.cell_idx(pos);
        let idx = grid.sects.len() as u32;
        grid.sects.push((e, pos, sp.0));
        let prev = grid.sect_head[cell];
        grid.sect_next.push(prev);
        grid.sect_head[cell] = idx;
    }

    for (e, tf, st) in &structs {
        let pos = tf.translation.truncate();
        if !pos.x.is_finite() || !pos.y.is_finite() {
            continue;
        }
        let cell = grid.cell_idx(pos);
        let idx = grid.structs.len() as u32;
        grid.structs.push((e, pos, st.species, st.kind));
        let prev = grid.struct_head[cell];
        grid.struct_next.push(prev);
        grid.struct_head[cell] = idx;
    }
}

#[inline]
fn in_sight_cone_or_circle(delta: Vec2, fwd: Vec2, mult: f32) -> Option<f32> {
    let eff_circle = SIGHT_CIRCLE_R * mult;
    let eff_len = SIGHT_CONE_LEN * mult;
    let eff_half_w = SIGHT_CONE_HALF_W * mult;
    let d_sq = delta.length_squared();
    if d_sq <= eff_circle * eff_circle {
        return Some(d_sq.sqrt());
    }
    let fwd_dist = fwd.dot(delta);
    if fwd_dist > 0.0 && fwd_dist <= eff_len {
        let side = fwd.perp_dot(delta).abs();
        if side * eff_len <= eff_half_w * fwd_dist {
            return Some(d_sq.sqrt());
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn sensor_steal(
    time: Res<Time>,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    grid: Res<SpatialGrid>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut effects: ResMut<VisualEffects>,
    mut sectarii: Query<
        (
            &mut Hp,
            &mut Satiety,
            &mut Stamina,
            &mut Brain,
            &Species,
            &Traits,
            &SensorSight,
            &AbilityState,
        ),
        (With<Sectarian>, Without<Food>, Without<Structure>),
    >,
    mut foods: Query<(&mut Hp, &FoodKind), (With<Food>, Without<Sectarian>, Without<Structure>)>,
    mut structures: Query<
        (&mut Hp, &Structure),
        (With<Structure>, Without<Sectarian>, Without<Food>),
    >,
) {
    if grid.dims == 0 {
        return;
    }
    let dt = time.delta_secs() * params.sim_speed;
    let atk = params.attack_power;
    let allow_share = params.kin_sharing;
    let polarity = world_map.spore_polarity();
    let interact_margin = 54.0f32;

    for si in 0..grid.sects.len() {
        let (parent_entity, ppos, _) = grid.sects[si];
        let cx_min = grid.cell_1d(ppos.x - interact_margin) as usize;
        let cx_max = grid.cell_1d(ppos.x + interact_margin) as usize;
        let cy_min = grid.cell_1d(ppos.y - interact_margin) as usize;
        let cy_max = grid.cell_1d(ppos.y + interact_margin) as usize;

        for cy in cy_min..=cy_max {
            let row = cy * grid.dims;
            for cx in cx_min..=cx_max {
                let cell = row + cx;

                let mut f_idx = grid.food_head[cell];
                while f_idx != u32::MAX {
                    let (fe, fpos, _) = grid.foods[f_idx as usize];
                    f_idx = grid.food_next[f_idx as usize];
                    if ppos.distance_squared(fpos) > FOOD_TOUCH_R2 {
                        continue;
                    }
                    if let Ok((mut food_hp, kind)) = foods.get_mut(fe) {
                        if food_hp.0 <= 0.0 {
                            continue;
                        }
                        if let Ok((mut hp, mut satiety, mut stamina, mut brain, _, traits, _, _)) =
                            sectarii.get_mut(parent_entity)
                        {
                            let rate = match kind {
                                FoodKind::Flora | FoodKind::SporeB => 1.8,
                                FoodKind::Nectar => 2.2,
                                FoodKind::Carrion => 2.0,
                            };
                            let take = (dt * rate).min(food_hp.0.max(0.0));
                            food_hp.0 -= take;
                            match *kind {
                                FoodKind::Carrion => {
                                    let meat_eff = traits.meat_efficiency();
                                    satiety.0 = (satiety.0 + take * 0.95 * meat_eff).min(2.0);
                                    hp.0 = (hp.0 + take * 0.25 * meat_eff).clamp(0.0, 2.0);
                                    brain.food_eaten += take;
                                    brain.fitness.0 += take * 0.7;
                                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                        a.fitness += take * meat_eff;
                                    }
                                }
                                FoodKind::Nectar => {
                                    let n_eff = traits.nectar_efficiency();
                                    satiety.0 = (satiety.0 + take * n_eff).min(2.0);
                                    stamina.0 = (stamina.0 + take * 0.65 * n_eff).clamp(0.0, 2.0);
                                    hp.0 = (hp.0 + take * 0.16 * n_eff).clamp(0.0, 2.0);
                                    brain.food_eaten += take;
                                    brain.fitness.0 += take * 0.8;
                                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                        a.fitness += take * n_eff;
                                    }
                                }
                                FoodKind::Flora | FoodKind::SporeB => {
                                    let alignment = -kind.morph_cue() * polarity;
                                    if alignment >= -0.15 {
                                        let f_eff = traits.flora_digest_efficiency();
                                        let gain = take * f_eff * (0.95 + 0.35 * alignment.max(0.0));
                                        satiety.0 = (satiety.0 + gain).min(2.0);
                                        hp.0 = (hp.0 + take * 0.10).clamp(0.0, 2.0);
                                        brain.food_eaten += take;
                                        brain.fitness.0 += take * 0.65;
                                        if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                            a.fitness += gain;
                                        }
                                    } else {
                                        let tox = traits.toxin_multiplier();
                                        satiety.0 = (satiety.0 - take * 0.14 * tox).max(0.0);
                                        stamina.0 = (stamina.0 - take * 0.18 * tox).max(0.0);
                                        hp.0 = (hp.0 - take * 0.04 * tox).max(0.0);
                                        brain.coop_bonus -= 0.45;
                                    }
                                }
                            }
                        }
                    }
                }

                let mut s_idx = grid.sect_head[cell];
                while s_idx != u32::MAX {
                    let (other_e, opos, _) = grid.sects[s_idx as usize];
                    s_idx = grid.sect_next[s_idx as usize];
                    let d_sq = ppos.distance_squared(opos);
                    if other_e == parent_entity || d_sq > KIN_SHARE_R2 {
                        continue;
                    }
                    if let Ok([mut other, mut parent]) =
                        sectarii.get_many_mut([other_e, parent_entity])
                    {
                        let same_faction = other.4.0 == parent.4.0;
                        let social_drive = parent.3.last_outputs[2];

                        if same_faction {
                            let on_repro_cd = parent.7.repro_cd > 0.0;
                            let passive_thresh = (params.reproduction_threshold + 0.06).min(1.90);
                            let min_donor_sat = if on_repro_cd || social_drive < -0.15 {
                                1.08
                            } else {
                                passive_thresh
                            };
                            let wants_share = social_drive < -0.15
                                || (social_drive < 0.05 && (parent.5.social > 0.45 || on_repro_cd));
                            if allow_share
                                && wants_share
                                && parent.1.0 > min_donor_sat
                                && parent.1.0 > other.1.0 + 0.22
                                && (other.1.0 < 0.85 || other.0.0 < 0.85)
                            {
                                let psoc = parent.5.social;
                                let eff_drive = (-social_drive).max(0.35);
                                let share = (dt * (0.42 + 0.25 * psoc) * eff_drive)
                                    .min(parent.1.0 - 0.98)
                                    .max(0.0);
                                if share > 0.0 {
                                    parent.1.0 -= share;
                                    other.1.0 =
                                        (other.1.0 + (0.74 + 0.20 * psoc) * share).min(2.0);
                                    other.0.0 =
                                        (other.0.0 + (0.22 + 0.25 * psoc) * share).min(2.0);
                                    parent.3.kin_shared += share;
                                    parent.3.fitness.1 += share * 0.5;
                                    parent.3.coop_bonus += 0.22;
                                    stats.kin_shares += 1;
                                    if share > 0.004 && stats.kin_shares % 3 == 0 {
                                        effects.push(
                                            (ppos + opos) * 0.5,
                                            18.0,
                                            Color::srgba(0.32, 0.95, 0.82, 0.72),
                                            0.24,
                                        );
                                    }
                                    if let Some(a) = neat.0.agents.get_mut(&parent.3.key) {
                                        a.fitness += share * (0.50 + 0.28 * psoc);
                                    }
                                }
                            }
                        } else if d_sq <= SECT_TOUCH_R2 && social_drive > 0.25 && parent.2.0 > 0.15
                        {
                            let pack_atk =
                                1.0 + 0.16 * (parent.6.kin_nearby.min(4) as f32) * parent.5.social;
                            let def_mul = other.5.armor_multiplier(other.6.kin_nearby);
                            let raw_dmg = dt
                                * (0.55 + social_drive.max(0.0) * 0.85)
                                * atk
                                * pack_atk
                                * def_mul;
                            parent.2.0 = (parent.2.0 - raw_dmg * 0.65).max(0.0);
                            let dmg = raw_dmg.min(other.0.0.max(0.0));
                            if dmg <= 0.0 {
                                continue;
                            }
                            let was_alive = other.0.0 > 0.0;
                            other.0.0 -= dmg;
                            if was_alive && other.0.0 <= 0.0 {
                                parent.3.kills += 1;
                                stats.predation_kills += 1;
                            }
                            let meat_eff = parent.5.meat_efficiency();
                            parent.1.0 = (parent.1.0 + dmg * 0.42 * meat_eff).min(2.0);
                            parent.0.0 = (parent.0.0 + dmg * 0.22 * meat_eff).min(2.0);
                            parent.3.damage_dealt += dmg;
                            parent.3.fitness.1 += dmg * 0.45;
                            if let Some(a) = neat.0.agents.get_mut(&parent.3.key) {
                                a.fitness += dmg * 0.45;
                            }
                        }
                    }
                }

                let mut st_idx = grid.struct_head[cell];
                while st_idx != u32::MAX {
                    let (ste, spos, _, _) = grid.structs[st_idx as usize];
                    st_idx = grid.struct_next[st_idx as usize];
                    if ppos.distance_squared(spos) > STRUCT_TOUCH_R2 {
                        continue;
                    }
                    if let Ok((mut st_hp, st)) = structures.get_mut(ste) {
                        if st_hp.0 <= 0.0 {
                            continue;
                        }
                        if let Ok((_, mut satiety, mut stamina, mut brain, psp, _, _, _)) =
                            sectarii.get_mut(parent_entity)
                        {
                            let social_drive = brain.last_outputs[2];
                            if st.species != psp.0 && social_drive > 0.25 && stamina.0 > 0.15 {
                                let dmg = (dt * 0.65 * atk).min(st_hp.0.max(0.0));
                                st_hp.0 -= dmg;
                                stamina.0 = (stamina.0 - dmg * 0.35).max(0.0);
                                brain.damage_dealt += dmg;
                                brain.fitness.1 += dmg * 0.25;
                            } else if st.species == psp.0 && allow_share && social_drive < -0.25 {
                                let max_st_hp = match st.kind {
                                    StructureKind::Wall => 2.6,
                                    StructureKind::Farm => 1.6,
                                    StructureKind::Hive => 1.8,
                                };
                                if satiety.0 > 1.15 && st_hp.0 < max_st_hp * 0.80 {
                                    let need = ((max_st_hp - st_hp.0) / 1.4).max(0.0);
                                    let rep = (dt * 0.18).min(satiety.0 - 1.05).min(need).max(0.0);
                                    if rep > 0.0 {
                                        satiety.0 -= rep;
                                        st_hp.0 = (st_hp.0 + rep * 1.4).min(max_st_hp);
                                        brain.kin_shared += rep;
                                        brain.coop_bonus += 0.10;
                                        if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                            a.fitness += rep * 0.35;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn sensor_sight(
    grid: Res<SpatialGrid>,
    mut sectarii: Query<(Entity, &Transform, &Species, &Traits, &mut SensorSight), With<Sectarian>>,
) {
    if grid.dims == 0 {
        return;
    }
    let dims = grid.dims as isize;
    sectarii
        .par_iter_mut()
        .for_each(|(my_e, tf, sp, traits, mut sensor)| {
            let pos = tf.translation.truncate();
            let fwd = tf.local_y().truncate().normalize_or_zero();
            if !pos.x.is_finite() || !pos.y.is_finite() || fwd.length_squared() < 0.5 {
                return;
            }
            let cx = grid.cell_1d(pos.x);
            let cy = grid.cell_1d(pos.y);

            let sight_mul = traits.sight_multiplier();
            let eff_len = SIGHT_CONE_LEN * sight_mul;
            let struct_r2 = (eff_len * 1.35) * (eff_len * 1.35);

            let mut best_food: Option<(f32, Vec2, f32)> = None;
            let mut best_kin: Option<(f32, Vec2)> = None;
            let mut best_rival: Option<(f32, Vec2)> = None;
            let mut best_struct: Option<(f32, Vec2)> = None;
            let mut local_crowd: u16 = 0;
            let mut kin_nearby: u16 = 0;
            let mut rival_nearby: u16 = 0;
            let crowd_r2 = CROWD_RADIUS * CROWD_RADIUS;
            let pack_r2 = PACK_RADIUS * PACK_RADIUS;

            for dy in -1..=1 {
                let ny = cy + dy;
                if ny < 0 || ny >= dims {
                    continue;
                }
                let row = (ny as usize) * grid.dims;
                for dx in -1..=1 {
                    let nx = cx + dx;
                    if nx < 0 || nx >= dims {
                        continue;
                    }
                    let cell = row + (nx as usize);

                    let mut f_idx = grid.food_head[cell];
                    while f_idx != u32::MAX {
                        let (_, fpos, fcue) = grid.foods[f_idx as usize];
                        f_idx = grid.food_next[f_idx as usize];
                        let delta = fpos - pos;
                        if let Some(d) = in_sight_cone_or_circle(delta, fwd, sight_mul)
                            && best_food.is_none_or(|(bd, _, _)| d < bd)
                        {
                            best_food = Some((d, fpos, fcue));
                        }
                    }

                    let mut s_idx = grid.sect_head[cell];
                    while s_idx != u32::MAX {
                        let (other_e, opos, osp) = grid.sects[s_idx as usize];
                        s_idx = grid.sect_next[s_idx as usize];
                        if other_e == my_e {
                            continue;
                        }
                        let delta = opos - pos;
                        let d_sq = delta.length_squared();
                        if d_sq <= crowd_r2 {
                            local_crowd = local_crowd.saturating_add(1);
                        }
                        if d_sq <= pack_r2 {
                            if osp == sp.0 {
                                kin_nearby = kin_nearby.saturating_add(1);
                            } else {
                                rival_nearby = rival_nearby.saturating_add(1);
                            }
                        }
                        if let Some(d) = in_sight_cone_or_circle(delta, fwd, sight_mul) {
                            if osp == sp.0 {
                                if best_kin.is_none_or(|(bd, _)| d < bd) {
                                    best_kin = Some((d, opos));
                                }
                            } else if best_rival.is_none_or(|(bd, _)| d < bd) {
                                best_rival = Some((d, opos));
                            }
                        }
                    }

                    let mut st_idx = grid.struct_head[cell];
                    while st_idx != u32::MAX {
                        let (_, spos, ssp, _) = grid.structs[st_idx as usize];
                        st_idx = grid.struct_next[st_idx as usize];
                        if ssp != sp.0 {
                            continue;
                        }
                        let d_sq = (spos - pos).length_squared();
                        if d_sq <= struct_r2 {
                            let d = d_sq.sqrt();
                            if best_struct.is_none_or(|(bd, _)| d < bd) {
                                best_struct = Some((d, spos));
                            }
                        }
                    }
                }
            }

            let encode = |best: Option<(f32, Vec2)>, max_d: f32| -> (f32, f32) {
                match best {
                    None => (0.0, 0.0),
                    Some((d, tpos)) => {
                        let delta = tpos - pos;
                        let angle = fwd.perp_dot(delta).atan2(fwd.dot(delta));
                        (
                            (1.0 - (d / max_d.max(1.0))).clamp(0.0, 1.0),
                            (angle / (PI * 0.5)).clamp(-1.0, 1.0),
                        )
                    }
                }
            };

            sensor.food = encode(best_food.map(|(d, p, _)| (d, p)), eff_len);
            sensor.food_target = best_food.map(|(_, p, _)| p);
            sensor.food_cue = best_food.map(|(_, _, c)| c).unwrap_or(0.0);
            sensor.kin = encode(best_kin, eff_len);
            sensor.kin_target = best_kin.map(|(_, p)| p);
            sensor.rival = encode(best_rival, eff_len);
            sensor.rival_target = best_rival.map(|(_, p)| p);
            sensor.allied_struct = encode(best_struct, eff_len * 1.35);
            sensor.struct_target = best_struct.map(|(_, p)| p);
            sensor.local_crowd = local_crowd;
            sensor.kin_nearby = kin_nearby;
            sensor.rival_nearby = rival_nearby;
        });
}

fn evaluate_neat(
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    mut neat: ResMut<Neat>,
    mut sectarii: Query<
        (
            &mut Brain,
            &SensorSight,
            &Traits,
            &mut ConstantForce,
            &mut ConstantTorque,
            &mut Transform,
            &LinearVelocity,
            &AngularVelocity,
            &Hp,
            &Satiety,
            &Stamina,
        ),
        With<Sectarian>,
    >,
) {
    let patchiness = params.noise_patchiness;
    let inputs: std::collections::HashMap<usize, Vec<f32>> = sectarii
        .iter()
        .map(
            |(brain, sensor, _, _, _, tf, _, _, hp, satiety, stamina)| {
                let pos = tf.translation.truncate();
                let pack_bal = ((sensor.kin_nearby as f32 - sensor.rival_nearby as f32) / 4.0)
                    .clamp(-1.0, 1.0);
                let fert = world_map.fertility_at(pos, patchiness) * 2.0 - 1.0;
                let ins = vec![
                    sensor.food.0,
                    sensor.food.1,
                    sensor.kin.0,
                    sensor.kin.1,
                    sensor.rival.0,
                    sensor.rival.1,
                    (hp.0 * 0.5).clamp(0.0, 1.0),
                    (satiety.0 * 0.5).clamp(0.0, 1.0),
                    (stamina.0 * 0.5).clamp(0.0, 1.0),
                    (brain.linvel / 40.0).min(1.5),
                    sensor.food_cue,
                    brain.reward_signal,
                    sensor.allied_struct.0,
                    sensor.allied_struct.1,
                    pack_bal,
                    fert,
                ];
                (brain.key, ins)
            },
        )
        .collect();

    neat.0.check_integrity(&inputs);
    neat.0.forward(&inputs);

    let bound = params.world_half_size - 60.0;
    sectarii.par_iter_mut().for_each(
        |(mut brain, _, traits, mut force, mut torque, mut transform, lv, av, hp, satiety, _)| {
            if let Some(a) = neat.0.agents.get(&brain.key) {
                let o = a.get_outputs();
                let clamp_o = |idx: usize| -> f32 {
                    let v = o.get(idx).copied().unwrap_or(0.0);
                    if v.is_finite() { v.clamp(-2.0, 2.0) } else { 0.0 }
                };
                let thrust = clamp_o(0);
                let steer = clamp_o(1);
                let social = clamp_o(2);
                let ability = clamp_o(3);
                let build = clamp_o(4);

                let mut f = transform.local_y().truncate().normalize_or_zero()
                    * thrust
                    * 3.8
                    * traits.thrust_multiplier();
                let pos = transform.translation.truncate();
                if pos.x.abs() > bound || pos.y.abs() > bound {
                    f += (-pos.normalize_or_zero()) * 6.0;
                }
                if !f.x.is_finite() || !f.y.is_finite() {
                    f = Vec2::ZERO;
                }
                *force = ConstantForce(f);
                *torque = ConstantTorque(steer * 4.0);

                let base = (0.85 + (satiety.0 + hp.0) * 0.11).clamp(0.78, 1.25);
                let sx = base * (0.86 + 0.30 * traits.physique);
                let sy = base * (1.12 - 0.20 * traits.physique);
                if (sx - transform.scale.x).abs() >= 0.04 || (sy - transform.scale.y).abs() >= 0.04
                {
                    transform.scale = Vec3::new(sx, sy, 1.0);
                }

                brain.linvel = lv.length();
                brain.angvel = av.0;
                brain.last_outputs = [thrust, steer, social, ability, build];

                let cur_vital = hp.0 + satiety.0;
                let bonus = std::mem::take(&mut brain.coop_bonus);
                brain.reward_signal =
                    ((cur_vital - brain.prev_vital) * 20.0 + bonus).clamp(-1.0, 1.0);
                brain.prev_vital = cur_vital;
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_sectarian_ext(
    commands: &mut Commands,
    handlers: &Handlers,
    key: usize,
    species: usize,
    generation: usize,
    transform: Transform,
    hp: f32,
    satiety: f32,
    stamina: f32,
    linvel: Vec2,
    traits: Traits,
) {
    commands.spawn((
        (
            WorldEntity,
            Sectarian,
            Brain::new(key, generation),
            SensorSight::default(),
            traits,
            AbilityState::default(),
            TranslationInterpolation,
            RotationInterpolation,
        ),
        (
            Age(0.0),
            Hp(hp),
            Stamina(stamina),
            Satiety(satiety),
            Species(species),
            transform,
            Mesh2d(handlers.mesh_sectarian.clone().unwrap()),
            MeshMaterial2d(handlers.material_sectarii.get(&species).unwrap().clone()),
        ),
        (
            RigidBody::Dynamic,
            Collider::triangle_unchecked(
                Vec2::Y * 8.2,
                Vec2::new(5.5, -5.2),
                Vec2::new(-5.5, -5.2),
            ),
            CollisionLayers::new(
                [GameLayer::Default, GameLayer::Sectarii],
                [
                    GameLayer::Default,
                    GameLayer::Sectarii,
                    GameLayer::Obstacles,
                ],
            ),
            ColliderDensity(0.001),
            Friction::new(0.4),
            LinearDamping(2.0),
            AngularDamping(1.0),
            ConstantForce(Vec2::ZERO),
            ConstantTorque(0.0),
            LinearVelocity(linvel),
            AngularVelocity::ZERO,
        ),
    ));
}

fn setup_sectarii(
    mut commands: Commands,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    launch: Res<LaunchConfig>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    let mut rng = rand::rng();
    let template = build_template_nn(params.plasticity);
    let bound = (params.world_half_size - 600.0).max(500.0);

    match &*launch {
        LaunchConfig::Fresh {
            seed_factions,
            only_seeded,
        } => {
            neat.0 = NeatContinous::new(&template, 0, params.target_factions.max(2));

            if seed_factions.is_empty() || !only_seeded {
                let fresh_count = if seed_factions.is_empty() {
                    params.initial_population
                } else {
                    params.initial_population / 2
                };
                let k_clans = params.target_factions.clamp(2, 12);
                let per_clan = (fresh_count / k_clans).max(6);
                let mut chosen_pts: Vec<Vec2> = Vec::new();

                for idx in 0..k_clans {
                    let sid = idx + 1;
                    ensure_faction_assets(sid, &mut handlers, &mut materials);
                    let base_traits = Traits::for_founder_species(sid, &mut rng);
                    let is_mineral_niche = base_traits.structure_kind() == StructureKind::Wall;

                    let mut best_pt = Vec2::ZERO;
                    let mut best_score = -1.0f32;
                    for _ in 0..10 {
                        let cand = Vec2::new(
                            rng.random_range(-bound * 0.78..bound * 0.78),
                            rng.random_range(-bound * 0.78..bound * 0.78),
                        );
                        let too_close = chosen_pts
                            .iter()
                            .any(|p| p.distance_squared(cand) < 1100.0 * 1100.0);
                        let biome_score = if is_mineral_niche {
                            world_map.mineral_at(cand) * 0.65
                                + world_map.fertility_at(cand, params.noise_patchiness) * 0.35
                        } else {
                            world_map.fertility_at(cand, params.noise_patchiness)
                        };
                        let score = if too_close {
                            biome_score * 0.30
                        } else {
                            biome_score
                        };
                        if score > best_score {
                            best_score = score;
                            best_pt = cand;
                        }
                    }
                    chosen_pts.push(best_pt);

                    // Build a shared 4-connection clan stem, then diversify each founder independently
                    // so every clan has distinct ancestry while exploring rich initial I/O wirings.
                    let mut founder_nn = template.clone();
                    {
                        let bias_k = rusty_neat::NodeKey::new(0, 0);
                        let thrust_k = rusty_neat::NodeKey::new(17, 0);
                        let inner = &mut neat.0;
                        let innov_table = &mut inner.innov_table;
                        let innov_id = &mut inner.innov_id;
                        let id = *innov_table
                            .entry((bias_k, thrust_k, false))
                            .or_insert_with(|| {
                                let id = *innov_id;
                                *innov_id += 1;
                                id
                            });
                        let mut c = rusty_neat::Connection::new(bias_k, thrust_k, false);
                        c.assign_weight(rng.random_range(0.35..0.85));
                        founder_nn.connections.push((id, c));
                        founder_nn.connections.sort_by_key(|(k, _)| *k);
                        founder_nn.sort_layers();
                    }
                    let mut init_chances = [0usize; rusty_neat::MUTATION_COUNT];
                    init_chances[1] = 1;
                    founder_nn.set_chances(&init_chances);
                    let add_init_conns = |nn: &mut NN, count: usize, neat_inner: &mut NeatContinous| {
                        let innov_table = &mut neat_inner.innov_table;
                        let innov_id = &mut neat_inner.innov_id;
                        let mut alloc_innov = |from, to, recurrent| {
                            *innov_table
                                .entry((from, to, recurrent))
                                .or_insert_with(|| {
                                    let id = *innov_id;
                                    *innov_id += 1;
                                    id
                                })
                        };
                        for _ in 0..count {
                            let (nc, nn_pair) = nn.mutate();
                            if let Some(c) = nc {
                                let id = alloc_innov(c.from, c.to, c.recurrent);
                                let _ = nn.correct_keys(id, 0);
                            } else if let Some((c0, c1)) = nn_pair {
                                let id0 = alloc_innov(c0.from, c0.to, c0.recurrent);
                                let id1 = alloc_innov(c1.from, c1.to, c1.recurrent);
                                let _ = nn.correct_keys(id0, id1);
                            }
                        }
                    };
                    add_init_conns(&mut founder_nn, 4, &mut neat.0);

                    let mut sp_entry = NeatSpecies::new(0.0);
                    sp_entry.size = 0;
                    neat.0.species_table.insert(sid, sp_entry);

                    for m in 0..per_clan {
                        let mut nn = founder_nn.clone();
                        add_init_conns(&mut nn, 6, &mut neat.0);
                        nn.set_chances(template.get_chances());
                        nn.recurrence = template.recurrence;
                        nn.set_plasticity(params.plasticity);
                        nn.set_pruning(params.pruning, 0.2);
                        nn.species = sid;
                        nn.fitness = 0.0;
                        nn.active = true;
                        nn.reset_state();
                        let id = neat.0.insert_agent(nn);
                        neat.0.assign_fixed_species(id, sid);
                        neat.0.mutate(&id);
                        if let Some(a) = neat.0.agents.get_mut(&id) {
                            a.species = sid;
                        }
                        let traits = if m == 0 {
                            base_traits
                        } else {
                            Traits::crossover_mutate(&base_traits, None, false, &mut rng)
                        };
                        let p = Vec2::new(
                            (best_pt.x + rng.random_range(-420.0..420.0)).clamp(-bound, bound),
                            (best_pt.y + rng.random_range(-420.0..420.0)).clamp(-bound, bound),
                        );
                        let mut tr = Transform::from_xyz(p.x, p.y, 0.0);
                        tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
                        let generation = neat.0.agents.get(&id).map(|a| a.generation).unwrap_or(0);
                        spawn_sectarian_ext(
                            &mut commands,
                            &handlers,
                            id,
                            sid,
                            generation,
                            tr,
                            1.0,
                            rng.random_range(0.90..1.30),
                            1.0,
                            Vec2::ZERO,
                            traits,
                        );
                    }
                }
            }

            // Inject any user-selected pre-saved factions into the fresh world
            if !seed_factions.is_empty() {
                let per_faction = (params.initial_population / seed_factions.len().max(1)).max(24);
                let mut next_sid = neat
                    .0
                    .species_table
                    .keys()
                    .max()
                    .map(|s| s + 1)
                    .unwrap_or(1);

                for sf in seed_factions {
                    if sf.champions.is_empty() {
                        continue;
                    }
                    let sid = next_sid;
                    next_sid += 1;
                    handlers.color_sectarii.insert(sid, sf.color);
                    let mut sp = NeatSpecies::new(sf.best_fitness);
                    sp.size = 0;
                    neat.0.species_table.insert(sid, sp);

                    let cluster_center = Vec2::new(
                        rng.random_range(-bound * 0.7..bound * 0.7),
                        rng.random_range(-bound * 0.7..bound * 0.7),
                    );
                    for i in 0..per_faction {
                        let mut nn = sf.champions[i % sf.champions.len()].clone();
                        upgrade_nn_io(&mut nn);
                        nn.species = sid;
                        nn.fitness = 0.0;
                        nn.active = true;
                        nn.reset_state();
                        nn.set_plasticity(params.plasticity);
                        let id = neat.0.insert_agent(nn);
                        neat.0.assign_fixed_species(id, sid);
                        if i > 0 {
                            neat.0.mutate(&id);
                            if let Some(a) = neat.0.agents.get_mut(&id) {
                                a.species = sid;
                            }
                        }

                        ensure_faction_assets(sid, &mut handlers, &mut materials);
                        let base_t = sf
                            .champion_traits
                            .get(i % sf.champion_traits.len().max(1))
                            .copied()
                            .unwrap_or_else(|| Traits::for_founder_species(sid, &mut rng));
                        let traits = if i == 0 {
                            base_t
                        } else {
                            Traits::crossover_mutate(&base_t, None, false, &mut rng)
                        };
                        let p = cluster_center
                            + Vec2::new(
                                rng.random_range(-420.0..420.0),
                                rng.random_range(-420.0..420.0),
                            );
                        let mut tr = Transform::from_xyz(p.x, p.y, 0.0);
                        tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
                        let generation = neat.0.agents.get(&id).map(|a| a.generation).unwrap_or(0);
                        spawn_sectarian_ext(
                            &mut commands,
                            &handlers,
                            id,
                            sid,
                            generation,
                            tr,
                            1.0,
                            1.0,
                            1.0,
                            Vec2::ZERO,
                            traits,
                        );
                    }
                }
            }
        }
        LaunchConfig::LoadedEcosystem(eco) => {
            neat.0 = NeatContinous::new(&template, 0, params.target_factions);

            for sf in &eco.factions {
                if sf.champions.is_empty() {
                    continue;
                }
                let sid = sf.origin_species.max(1);
                handlers.color_sectarii.insert(sid, sf.color);
                ensure_faction_assets(sid, &mut handlers, &mut materials);

                let count = sf.total_pop.max(8);
                let mut sp = NeatSpecies::new(sf.best_fitness);
                sp.size = count;
                neat.0.species_table.insert(sid, sp);

                let cluster_center = Vec2::new(
                    rng.random_range(-bound * 0.7..bound * 0.7),
                    rng.random_range(-bound * 0.7..bound * 0.7),
                );
                for i in 0..count {
                    let mut nn = sf.champions[i % sf.champions.len()].clone();
                    upgrade_nn_io(&mut nn);
                    nn.species = sid;
                    nn.fitness = 0.0;
                    nn.active = true;
                    nn.reset_state();
                    nn.set_plasticity(params.plasticity);
                    let id = neat.0.insert_agent(nn);
                    if i == 0 {
                        if let Some(st) = neat.0.species_table.get_mut(&sid) {
                            st.rep_key = Some(id);
                        }
                    } else if i >= sf.champions.len() {
                        neat.0.mutate(&id);
                        if let Some(a) = neat.0.agents.get_mut(&id) {
                            a.species = sid;
                        }
                    }

                    let base_t = sf
                        .champion_traits
                        .get(i % sf.champion_traits.len().max(1))
                        .copied()
                        .unwrap_or_else(|| Traits::for_founder_species(sid, &mut rng));
                    let traits = if i < sf.champion_traits.len() {
                        base_t
                    } else {
                        Traits::crossover_mutate(&base_t, None, false, &mut rng)
                    };
                    let p = cluster_center
                        + Vec2::new(
                            rng.random_range(-520.0..520.0),
                            rng.random_range(-520.0..520.0),
                        );
                    let mut tr = Transform::from_xyz(p.x, p.y, 0.0);
                    tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
                    let generation = neat.0.agents.get(&id).map(|a| a.generation).unwrap_or(0);
                    spawn_sectarian_ext(
                        &mut commands,
                        &handlers,
                        id,
                        sid,
                        generation,
                        tr,
                        1.0,
                        1.0,
                        1.0,
                        Vec2::ZERO,
                        traits,
                    );
                }
            }
        }
    }
}
