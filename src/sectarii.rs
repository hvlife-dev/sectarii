use std::f32::consts::PI;

use avian2d::prelude::*;
use bevy::{prelude::*, tasks::ComputeTaskPool};
use rand::RngExt;
use rustc_hash::FxHashMap;
use rusty_neat::{ActFunc, NN, NeatContinous, NodeKey, Species as NeatSpecies};

use crate::{
    AppState, GameLayer, Handlers, Hp, Satiety, SimParams, Stamina, WorldEntity, WorldStats,
    faction::{AbilityState, Structure, StructureKind, Traits, VisualEffects},
    food::{Food, FoodKind},
    pheromone::{PheromoneGrid, diffuse_pheromones_system},
    save::LaunchConfig,
    sim_active,
    world::{WorldMap, torus_delta, torus_dist_sq, wrap_pos},
};

pub const NN_INPUTS: usize = 22;
pub const NN_OUTPUTS: usize = 7;
pub const NN_FREE_IN: usize = 4;
pub const NN_FREE_OUT: usize = 4;
pub const NN_OUT_START: usize = NN_INPUTS + 1 + NN_FREE_IN; // 27

/// Human-readable metadata for neural network input/output pins (single source of truth for UI).
#[derive(Clone, Copy, Debug)]
pub struct IoPinMeta {
    pub short: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
}

pub const NN_INPUT_META: [IoPinMeta; NN_INPUTS + 1] = [
    IoPinMeta { short: "Bias", name: "Bias (1.0)", desc: "Constant +1.0 drive for baseline reflexes." },
    IoPinMeta { short: "FdDist", name: "Food Proximity", desc: "1.0 when touching nearest visible food/egg, 0.0 when none seen." },
    IoPinMeta { short: "FdAng", name: "Food Angle", desc: "Relative bearing to nearest food (-1 right .. +1 left)." },
    IoPinMeta { short: "KinDst", name: "Kin Proximity", desc: "Proximity to nearest visible clanmate (0..1)." },
    IoPinMeta { short: "KinAng", name: "Kin Angle", desc: "Relative bearing to nearest clanmate (-1 right .. +1 left)." },
    IoPinMeta { short: "RivDst", name: "Rival Proximity", desc: "Proximity to nearest visible rival organism (0..1)." },
    IoPinMeta { short: "RivAng", name: "Rival Angle", desc: "Relative bearing to nearest rival (-1 right .. +1 left)." },
    IoPinMeta { short: "HP", name: "Health", desc: "Normalized vitality (HP * 0.5, clamped 0..1)." },
    IoPinMeta { short: "Sat", name: "Satiety", desc: "Normalized digested energy (Satiety * 0.5, clamped 0..1)." },
    IoPinMeta { short: "Stam", name: "Stamina", desc: "Normalized sprint/action stamina (Stamina * 0.5, clamped 0..1)." },
    IoPinMeta { short: "Speed", name: "Linear Speed", desc: "Current swimming speed scaled by 1/40." },
    IoPinMeta { short: "FdCue", name: "Trophic Cue", desc: "-1 emerald Flora, 0 mineral Nectar, +0.75 rival Egg, +1 meat Carrion." },
    IoPinMeta { short: "Reward", name: "Reward Signal", desc: "Recent delta of HP+Satiety plus social/combat bonus (-1..1)." },
    IoPinMeta { short: "StDist", name: "Structure Proximity", desc: "Proximity to nearest allied Wall/Farm/Hive (0..1)." },
    IoPinMeta { short: "StAng", name: "Structure Angle", desc: "Relative bearing to nearest allied structure (-1..1)." },
    IoPinMeta { short: "Pack", name: "Pack Balance", desc: "(kin_nearby - rival_nearby) / 4 clamped to -1..1." },
    IoPinMeta { short: "Fert", name: "Biome Fertility", desc: "Local island fertility mapped to -1 (void) .. +1 (lush)." },
    IoPinMeta { short: "Stom", name: "Stomach Load", desc: "Fraction of stomach capacity currently digesting (0..1)." },
    IoPinMeta { short: "Fat", name: "Fat Reserve", desc: "Fraction of fat storage capacity currently filled (0..1)." },
    IoPinMeta { short: "Mature", name: "Maturity", desc: "Growth stage from hatchling toward full adult (0..1)." },
    IoPinMeta { short: "Grab", name: "Grab State", desc: "+1 holding target, -1 grappled by rival, 0 free." },
    IoPinMeta { short: "OwnPhr", name: "Own Pheromone", desc: "Bilateral antenna gradient of own scent channel (+ left)." },
    IoPinMeta { short: "ForPhr", name: "Foreign Pheromone", desc: "Bilateral antenna gradient of foreign/alarm scent (+ left)." },
];

pub const NN_OUTPUT_META: [IoPinMeta; NN_OUTPUTS] = [
    IoPinMeta { short: "Thrust", name: "Forward Thrust", desc: "Propulsion along facing axis (-reverse .. +forward)." },
    IoPinMeta { short: "Steer", name: "Steering Torque", desc: "Turning torque (+CCW left, -CW right)." },
    IoPinMeta { short: "Social", name: "Social Drive", desc: "<-0.15 share energy with kin; >0.25 bite rivals/rival eggs." },
    IoPinMeta { short: "Abil", name: "Weapon Ability", desc: ">0.45 fires evolved Mandible Lunge / Venom / Shock Pulse." },
    IoPinMeta { short: "Build", name: "Construct", desc: ">0.55 builds clan Wall / Farm / Hive when well-fed." },
    IoPinMeta { short: "Grab", name: "Grab / Latch", desc: ">0.35 grabs nearby food, egg, or rival organism." },
    IoPinMeta { short: "Phero", name: "Emit Pheromone", desc: ">0.15 releases clan scent channel onto the pheromone grid." },
];

pub fn describe_node_key(key: NodeKey) -> Option<(&'static str, &'static str, &'static str)> {
    if key.dup == 0 && key.sconn <= NN_INPUTS {
        let m = NN_INPUT_META[key.sconn];
        return Some((m.short, m.name, m.desc));
    }
    if key.dup == 0 && key.sconn >= NN_OUT_START && key.sconn < NN_OUT_START + NN_OUTPUTS {
        let m = NN_OUTPUT_META[key.sconn - NN_OUT_START];
        return Some((m.short, m.name, m.desc));
    }
    None
}

#[inline]
pub fn complexity_cost_from_nn(nn: &NN) -> f32 {
    let (hidden, active_conns) = nn.complexity_counts();
    1.0 + 0.0025 * (hidden as f32) + 0.0008 * (active_conns as f32)
}

pub const SIGHT_CONE_LEN: f32 = 185.0;
pub const SIGHT_CONE_HALF_W: f32 = 92.0;
pub const SIGHT_CIRCLE_R: f32 = 42.0;
pub const CROWD_RADIUS: f32 = 44.0;
pub const PACK_RADIUS: f32 = 115.0;
pub const TOUCH_RADIUS: f32 = 7.5;
const GRID_CELL: f32 = 215.0;
const FOOD_TOUCH_R2: f32 = (TOUCH_RADIUS + 6.5) * (TOUCH_RADIUS + 6.5);
const KIN_SHARE_R2: f32 = 52.0 * 52.0;
const STRUCT_TOUCH_R2: f32 = 22.0 * 22.0;

pub struct GridBucket<T> {
    head: Vec<u32>,
    next: Vec<u32>,
    pub items: Vec<T>,
}

impl<T> Default for GridBucket<T> {
    fn default() -> Self {
        Self {
            head: Vec::new(),
            next: Vec::new(),
            items: Vec::new(),
        }
    }
}

impl<T> GridBucket<T> {
    pub fn reset(&mut self, cells: usize, resize: bool) {
        if resize || self.head.len() != cells {
            self.head.resize(cells, u32::MAX);
        }
        self.head.fill(u32::MAX);
        self.next.clear();
        self.items.clear();
    }

    #[inline]
    pub fn insert(&mut self, cell: usize, item: T) {
        let idx = self.items.len() as u32;
        self.items.push(item);
        let prev = self.head[cell];
        self.next.push(prev);
        self.head[cell] = idx;
    }

    #[inline]
    pub fn cell_iter(&self, cell: usize) -> GridCellIter<'_, T> {
        GridCellIter {
            idx: self.head[cell],
            next: &self.next,
            items: &self.items,
        }
    }
}

pub struct GridCellIter<'a, T> {
    idx: u32,
    next: &'a [u32],
    items: &'a [T],
}

impl<'a, T> Iterator for GridCellIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx == u32::MAX {
            return None;
        }
        let i = self.idx as usize;
        self.idx = self.next[i];
        Some(&self.items[i])
    }
}

#[derive(Resource, Default)]
pub struct SpatialGrid {
    origin: f32,
    inv_cell: f32,
    pub dims: usize,
    pub foods: GridBucket<(Entity, Vec2, f32)>,
    pub sects: GridBucket<(Entity, Vec2, usize)>,
    pub structs: GridBucket<(Entity, Vec2, usize, StructureKind)>,
    pub eggs: GridBucket<(Entity, Vec2, usize)>,
}

impl SpatialGrid {
    fn reset(&mut self, world_half_size: f32) {
        let half = world_half_size.max(500.0);
        let span = half * 2.0;
        let dims = ((span / GRID_CELL).ceil() as usize).max(4);
        let cell_size = span / dims as f32;
        let origin = -half;
        let cells = dims * dims;
        let resize = self.dims != dims || (self.origin - origin).abs() > 1.0;
        if resize {
            self.origin = origin;
            self.inv_cell = 1.0 / cell_size;
            self.dims = dims;
        }
        self.foods.reset(cells, resize);
        self.sects.reset(cells, resize);
        self.structs.reset(cells, resize);
        self.eggs.reset(cells, resize);
    }

    #[inline]
    pub fn raw_cell_1d(&self, v: f32) -> isize {
        ((v - self.origin) * self.inv_cell).floor() as isize
    }

    #[inline]
    pub fn wrap_cell(&self, idx: isize) -> usize {
        idx.rem_euclid(self.dims as isize) as usize
    }

    #[inline]
    fn cell_idx_raw(origin: f32, inv_cell: f32, dims: usize, pos: Vec2) -> usize {
        let cx = (((pos.x - origin) * inv_cell).floor() as isize).rem_euclid(dims as isize) as usize;
        let cy = (((pos.y - origin) * inv_cell).floor() as isize).rem_euclid(dims as isize) as usize;
        cy * dims + cx
    }

    #[inline]
    pub fn for_each_cell_in_radius(&self, pos: Vec2, radius: f32, mut f: impl FnMut(usize)) {
        if self.dims == 0 {
            return;
        }
        let cx_min = self.raw_cell_1d(pos.x - radius);
        let cx_max = self.raw_cell_1d(pos.x + radius);
        let cy_min = self.raw_cell_1d(pos.y - radius);
        let cy_max = self.raw_cell_1d(pos.y + radius);
        for icy in cy_min..=cy_max {
            let row = self.wrap_cell(icy) * self.dims;
            for icx in cx_min..=cx_max {
                f(row + self.wrap_cell(icx));
            }
        }
    }
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SectariiSimSet;

pub struct SectariiPlugin;

impl Plugin for SectariiPlugin {
    fn build(&self, app: &mut App) {
        let template = build_template_nn(true);
        let neat = NeatContinous::new(&template, 0, 8);

        app.insert_resource(Neat(neat))
            .insert_resource(SpatialGrid::default())
            .insert_resource(VisualEffects::default())
            .insert_resource(UpdateTimer(Timer::from_seconds(10.0, TimerMode::Repeating)))
            .add_systems(
                OnEnter(AppState::Running),
                setup_sectarii.after(crate::world::WorldEnvReady),
            )
            .add_systems(
                bevy::app::FixedFirst,
                wrap_toroidal_positions_system
                    .after(TransformEasingSystems::Reset)
                    .before(TransformEasingSystems::UpdateStart)
                    .run_if(in_state(AppState::Running)),
            )
            .add_systems(
                FixedUpdate,
                (
                    rebuild_spatial_grid,
                    sensor_sight,
                    sensor_steal,
                    grab_and_pheromone_system,
                    diffuse_pheromones_system,
                    crate::faction::ability_and_build_system,
                    crate::faction::structure_tick_system,
                    crate::faction::venom_tick_system,
                    crate::faction::tick_visual_effects_system,
                    reproduction_system,
                    egg_incubation_system,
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
        NN_INPUTS,
        NN_OUTPUTS,
        Some((NN_FREE_IN, NN_FREE_OUT)),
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

pub fn upgrade_nn_io(nn: &mut NN) {
    nn.expand_io(
        NN_INPUTS,
        NN_OUTPUTS,
        (NN_FREE_IN, NN_FREE_OUT),
        &ActFunc::HyperbolicTangent,
    );
    let _ = nn.optimize_structure(0.015);
    nn.compile();
}

#[derive(Component, Clone, Debug)]
pub struct Body {
    pub maturity: f32,
    pub stomach_load: f32,
    pub stomach_meat_share: f32,
    pub fat: f32,
    pub grabbed: Option<Entity>,
    pub grabbed_by_rival: bool,
}

impl Body {
    pub fn new_adult(traits: &Traits) -> Self {
        Self {
            maturity: 1.0,
            stomach_load: 0.25 * traits.max_stomach(1.0),
            stomach_meat_share: traits.diet,
            fat: 0.30 * traits.max_fat(1.0),
            grabbed: None,
            grabbed_by_rival: false,
        }
    }

    pub fn new_hatchling(maturity: f32) -> Self {
        Self {
            maturity: maturity.clamp(0.22, 0.85),
            stomach_load: 0.0,
            stomach_meat_share: 0.0,
            fat: 0.08,
            grabbed: None,
            grabbed_by_rival: false,
        }
    }

    #[inline]
    pub fn ingest(&mut self, amount: f32, meat_kind: f32, max_stomach: f32) -> f32 {
        let room = (max_stomach - self.stomach_load).max(0.0);
        let actual = amount.max(0.0).min(room);
        if actual > 0.0 {
            let new_load = self.stomach_load + actual;
            self.stomach_meat_share =
                ((self.stomach_meat_share * self.stomach_load) + actual * meat_kind) / new_load;
            self.stomach_load = new_load;
        }
        actual
    }
}

#[derive(Component, Clone)]
pub struct Egg {
    pub brain_nn: NN,
    pub species: usize,
    pub generation: usize,
    pub traits: Traits,
    pub hatch_timer: f32,
    pub max_timer: f32,
    pub hatch_maturity: f32,
}

#[derive(Component)]
pub struct Brain {
    pub key: usize,
    pub food_eaten: f32,
    pub damage_dealt: f32,
    pub kin_shared: f32,
    pub kills: usize,
    pub linvel: f32,
    pub angvel: f32,
    pub inputs: [f32; NN_INPUTS],
    pub last_outputs: [f32; NN_OUTPUTS],
    pub complexity_cost: f32,
    pub prev_vital: f32,
    pub coop_bonus: f32,
    pub reward_signal: f32,
    pub generation: usize,
}

impl Brain {
    pub fn new(key: usize, generation: usize) -> Self {
        Self {
            key,
            food_eaten: 0.0,
            damage_dealt: 0.0,
            kin_shared: 0.0,
            kills: 0,
            linvel: 0.0,
            angvel: 0.0,
            inputs: [0.0; NN_INPUTS],
            last_outputs: [0.0; NN_OUTPUTS],
            complexity_cost: 1.0,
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

pub(crate) fn seed_minimal_founder_nn(
    template: &NN,
    traits: &Traits,
    neat: &mut NeatContinous,
    rng: &mut impl RngExt,
) -> NN {
    let mut nn = template.clone();
    let mut add_link = |from_s: usize, to_s: usize, weight: f32| {
        let from_k = rusty_neat::NodeKey::new(from_s, 0);
        let to_k = rusty_neat::NodeKey::new(to_s, 0);
        let id = *neat
            .innov_table
            .entry((from_k, to_k, false))
            .or_insert_with(|| {
                let id = neat.innov_id;
                neat.innov_id += 1;
                id
            });
        let mut c = rusty_neat::Connection::new(from_k, to_k, false);
        c.assign_weight(weight);
        nn.connections.push((id, c));
    };

    // Minimal survival reflex stratified by trophic niche.
    if traits.diet >= 0.55 {
        add_link(0, NN_OUT_START, rng.random_range(0.68..0.88));
        add_link(6, NN_OUT_START + 1, rng.random_range(1.35..1.80));
        add_link(5, NN_OUT_START + 2, rng.random_range(1.15..1.55));
        add_link(5, NN_OUT_START, rng.random_range(0.55..0.85));
        add_link(5, NN_OUT_START + 5, rng.random_range(0.75..1.10));
        add_link(22, NN_OUT_START + 1, rng.random_range(0.45..0.75));
        add_link(2, NN_OUT_START + 1, rng.random_range(0.80..1.15));
    } else if traits.diet >= 0.30 {
        add_link(0, NN_OUT_START, rng.random_range(0.48..0.76));
        add_link(2, NN_OUT_START + 1, rng.random_range(1.10..1.45));
        add_link(6, NN_OUT_START + 1, rng.random_range(0.70..1.05));
        add_link(5, NN_OUT_START + 2, rng.random_range(0.85..1.20));
    } else {
        add_link(0, NN_OUT_START, rng.random_range(0.48..0.76));
        add_link(2, NN_OUT_START + 1, rng.random_range(1.15..1.65));
    }

    nn.connections.sort_by_key(|(k, _)| *k);
    nn.sort_layers();
    nn.compile();
    nn
}

fn inject_predator_reflexes(nn: &mut NN, neat: &mut NeatContinous, rng: &mut impl RngExt) {
    let mut ensure_link = |from_s: usize, to_s: usize, weight: f32| {
        let from_k = rusty_neat::NodeKey::new(from_s, 0);
        let to_k = rusty_neat::NodeKey::new(to_s, 0);
        if let Some((_, existing)) = nn
            .connections
            .iter_mut()
            .find(|(_, c)| !c.recurrent && c.from == from_k && c.to == to_k)
        {
            existing.active = true;
            if existing.weight.abs() < weight * 0.7 {
                existing.assign_weight(weight);
            }
            return;
        }
        let id = *neat
            .innov_table
            .entry((from_k, to_k, false))
            .or_insert_with(|| {
                let id = neat.innov_id;
                neat.innov_id += 1;
                id
            });
        let mut c = rusty_neat::Connection::new(from_k, to_k, false);
        c.assign_weight(weight);
        nn.connections.push((id, c));
    };

    ensure_link(6, NN_OUT_START + 1, rng.random_range(1.35..1.80));
    ensure_link(5, NN_OUT_START + 2, rng.random_range(1.15..1.55));
    nn.connections.sort_by_key(|(k, _)| *k);
    nn.sort_layers();
    nn.compile();
}

#[allow(clippy::too_many_arguments)]
fn spawn_egg_colored(
    commands: &mut Commands,
    handlers: &Handlers,
    pos: Vec2,
    egg: Egg,
) {
    let sp = egg.species;
    let hp = (0.45 + 0.95 * egg.traits.w_womb).clamp(0.45, 1.45);
    let mat = handlers
        .mat_struct_sectarii
        .get(&sp)
        .or_else(|| handlers.material_sectarii.get(&sp))
        .unwrap()
        .clone();
    commands.spawn((
        WorldEntity,
        egg,
        Hp(hp),
        Mesh2d(handlers.mesh_egg.clone().unwrap()),
        MeshMaterial2d(mat),
        Transform::from_xyz(pos.x, pos.y, -1.0).with_scale(Vec3::splat(0.75)),
    ));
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

    let mut immigrate_now = false;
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
        immigrate_now = true;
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

    if neat.0.auto_prune.0 != params.auto_prune {
        neat.0.set_auto_prune(params.auto_prune, 0.14);
    }

    let pop = sectarii.iter().len();
    if neat.0.agents.len() != pop {
        let mut live_keys: FxHashMap<usize, [f32; 0]> =
            FxHashMap::with_capacity_and_hasher(pop, Default::default());
        for (b, _, _, _) in &sectarii {
            live_keys.insert(b.key, []);
        }
        neat.0.check_integrity(&live_keys);
    }
    let mut rng = rand::rng();
    let half = params.world_half_size;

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
                let spawn_p = wrap_pos(ppos.truncate() + offset, half);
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

    // Periodic pioneer immigration into the least-populated biome niche if diversity drops low
    let min_diverse_clans = (params.target_factions / 2).clamp(2, 4);
    let max_clans = (params.target_factions.max(2) * 2).min(18);
    let has_predators = sectarii.iter().any(|(_, _, t, _)| t.diet >= 0.50);
    if immigrate_now && neat.0.species_table.len() < min_diverse_clans && pop + 8 <= params.max_population
    {
        let existing_positions: Vec<Vec2> =
            sectarii.iter().map(|(_, _, _, tf)| tf.translation.truncate()).collect();
        let mut best_pt = Vec2::ZERO;
        let mut best_score = -1.0f32;
        let mut best_is_mineral = false;
        for _ in 0..10 {
            let cand = Vec2::new(rng.random_range(-half..half), rng.random_range(-half..half));
            let fert = world_map.fertility_at(cand, params.noise_patchiness);
            let minr = world_map.mineral_at(cand);
            let min_dist = existing_positions
                .iter()
                .map(|&ep| torus_dist_sq(cand, ep, half))
                .fold(f32::INFINITY, f32::min)
                .sqrt();
            let isolation = if min_dist.is_finite() {
                (min_dist / 1200.0).clamp(0.2, 1.5)
            } else {
                1.0
            };
            let score = fert.max(minr) * isolation;
            if score > best_score {
                best_score = score;
                best_pt = cand;
                best_is_mineral = minr > fert;
            }
        }
        let template = build_template_nn(params.plasticity);
        let new_sid = neat.0.species_table.keys().max().copied().unwrap_or(0) + 1;
        let mut base_traits = Traits::for_founder_species(new_sid, &mut rng);
        if best_is_mineral {
            base_traits.physique = rng.random_range(0.62..0.88);
            base_traits.craft = rng.random_range(0.08..0.30); // Bio-Wall mineral condenser niche
        } else {
            base_traits.social = rng.random_range(0.60..0.88);
            base_traits.craft = rng.random_range(0.38..0.62); // Mycelium Farm grove niche
        }
        base_traits.normalize_budget();
        let mut founder_nn = seed_minimal_founder_nn(&template, &base_traits, &mut neat.0, &mut rng);
        founder_nn.set_plasticity(params.plasticity);
        founder_nn.set_pruning(params.pruning, 0.2);
        let mut sp_rec = NeatSpecies::new(0.0);
        sp_rec.size = 0;
        neat.0.species_table.insert(new_sid, sp_rec);
        ensure_faction_assets(new_sid, &mut handlers, &mut materials);
        for _ in 0..6 {
            let mut nn = founder_nn.clone();
            nn.species = new_sid;
            nn.reset_state();
            let key = neat.0.insert_agent(nn);
            neat.0.assign_fixed_species(key, new_sid);
            neat.0.mutate(&key);
            if let Some(a) = neat.0.agents.get_mut(&key) {
                a.species = new_sid;
            }
            let traits = Traits::crossover_mutate(&base_traits, None, false, &mut rng);
            let p = wrap_pos(
                best_pt
                    + Vec2::new(
                        rng.random_range(-180.0..180.0),
                        rng.random_range(-180.0..180.0),
                    ),
                half,
            );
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
    } else if immigrate_now
        && !has_predators
        && pop >= 180
        && pop + 6 <= params.max_population
        && neat.0.species_table.len() < max_clans
    {
        let prey_pts: Vec<Vec2> = sectarii
            .iter()
            .filter(|(_, _, t, _)| t.diet < 0.50)
            .map(|(_, _, _, tf)| tf.translation.truncate())
            .collect();
        if !prey_pts.is_empty() {
            let hunter_home = pick_predator_hunting_home(
                &mut rng,
                &world_map,
                half,
                params.noise_patchiness,
                &prey_pts,
            );
            let template = build_template_nn(params.plasticity);
            let new_sid = neat.0.species_table.keys().max().copied().unwrap_or(0) + 1;
            let mut base_traits = Traits::for_founder_species(3, &mut rng);
            base_traits.diet = base_traits.diet.max(0.80);
            base_traits.normalize_budget();
            let mut founder_nn =
                seed_minimal_founder_nn(&template, &base_traits, &mut neat.0, &mut rng);
            founder_nn.set_plasticity(params.plasticity);
            founder_nn.set_pruning(params.pruning, 0.2);
            let mut sp_rec = NeatSpecies::new(0.0);
            sp_rec.size = 0;
            neat.0.species_table.insert(new_sid, sp_rec);
            ensure_faction_assets(new_sid, &mut handlers, &mut materials);
            for _ in 0..6 {
                let mut nn = founder_nn.clone();
                nn.species = new_sid;
                nn.reset_state();
                let key = neat.0.insert_agent(nn);
                neat.0.assign_fixed_species(key, new_sid);
                neat.0.mutate(&key);
                if let Some(a) = neat.0.agents.get_mut(&key) {
                    a.species = new_sid;
                }
                let traits = Traits::crossover_mutate(&base_traits, None, false, &mut rng);
                let p = wrap_pos(
                    hunter_home
                        + Vec2::new(
                            rng.random_range(-140.0..140.0),
                            rng.random_range(-140.0..140.0),
                        ),
                    half,
                );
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
                    1.15,
                    1.0,
                    Vec2::ZERO,
                    traits,
                );
            }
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
            &mut Body,
            &Transform,
        ),
        (With<Sectarian>, Without<Egg>),
    >,
    eggs_q: Query<&Egg, (With<Egg>, Without<Sectarian>)>,
) {
    let cur_eggs = eggs_q.iter().len();
    let cur_pop = entities.iter().len() + cur_eggs;
    if cur_pop >= params.max_population {
        return;
    }

    let mut max_egg_sid = 0usize;
    for eg in &eggs_q {
        if eg.species > max_egg_sid {
            max_egg_sid = eg.species;
        }
    }

    let mut clan_counts: FxHashMap<usize, usize> = FxHashMap::default();
    for (_, _, _, sp, _, _, _, _) in &entities {
        *clan_counts.entry(sp.0).or_insert(0) += 1;
    }
    let multi_clan = clan_counts.len() >= 2;
    let clan_niche_cap = ((params.max_population * 58) / 100).max(24);

    let mut ready_parents: Vec<(usize, usize, Traits, Vec3)> = Vec::new();
    let mut potential_mates: Vec<(usize, usize, Traits, Vec3, f32)> = Vec::new();
    let mut clan_trait_sum: FxHashMap<usize, ([f32; 7], usize)> = FxHashMap::default();

    for (mut satiety, hp, brain, species, traits, mut abil, mut body, transform) in &mut entities {
        let entry = clan_trait_sum
            .entry(species.0)
            .or_insert(([0.0; 7], 0));
        entry.0[0] += traits.physique;
        entry.0[1] += traits.weapon;
        entry.0[2] += traits.craft;
        entry.0[3] += traits.social;
        entry.0[4] += traits.sense;
        entry.0[5] += traits.diet;
        entry.0[6] += traits.adult_size;
        entry.1 += 1;

        let clan_pop = clan_counts.get(&species.0).copied().unwrap_or(0);
        let under_niche_cap = !multi_clan || clan_pop < clan_niche_cap;

        let min_hp = 0.55 * traits.max_hp(body.maturity);
        if under_niche_cap
            && body.maturity >= 0.85
            && satiety.0 > params.reproduction_threshold
            && hp.0 > min_hp
            && abil.repro_cd <= 0.0
        {
            let mut cost = 0.74 + 0.20 * traits.w_womb;
            if body.fat > 0.10 {
                let from_fat = (body.fat - 0.06).min(0.22).min(cost * 0.35);
                body.fat -= from_fat;
                cost -= from_fat;
            }
            satiety.0 = (satiety.0 - cost).max(0.0);
            abil.repro_cd = traits.repro_cooldown_secs();
            ready_parents.push((brain.key, species.0, *traits, transform.translation));
        } else if body.maturity >= 0.70 && satiety.0 > 0.7 {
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
    let half = params.world_half_size;
    let mate_r2 = params.local_mating_radius * params.local_mating_radius;
    let max_clans = (params.target_factions.max(2) * 2).min(18);
    let mut spawned = 0usize;

    for (pkey, psid, ptrait, ppos) in ready_parents {
        if spawned >= room {
            break;
        }
        if !neat.0.agents.contains_key(&pkey) {
            continue;
        }
        let local_mate = potential_mates
            .iter()
            .filter(|&&(mk, msid, _, mpos, _)| {
                mk != pkey
                    && msid == psid
                    && torus_dist_sq(mpos.truncate(), ppos.truncate(), half) <= mate_r2
                    && neat.0.agents.contains_key(&mk)
            })
            .min_by(|a, b| {
                torus_dist_sq(a.3.truncate(), ppos.truncate(), half)
                    .partial_cmp(&torus_dist_sq(b.3.truncate(), ppos.truncate(), half))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|&(mk, _, mtrait, _, _)| (mk, mtrait));

        let (child_key, mate_traits) = match local_mate {
            Some((mk, mt)) => (neat.0.offspring_with(&pkey, &mk), Some(mt)),
            None => (neat.0.offspring(&pkey), None),
        };

        // Birth-locked faction inheritance; only rare organic schisms spawn a viable pioneer egg clutch.
        let mut s = psid;
        neat.0.assign_fixed_species(child_key, psid);

        let clan_size = neat
            .0
            .species_table
            .get(&psid)
            .map(|sp| sp.size)
            .unwrap_or(1);
        let mut schism = false;
        if neat.0.species_table.len() < max_clans && clan_size >= 36 && spawned + 3 <= room {
            let genetic_dist = neat.0.species_distance_to_rep(child_key, psid);
            let trait_dist = clan_trait_sum
                .get(&psid)
                .map(|&(sums, cnt)| {
                    let n = cnt.max(1) as f32;
                    let mut avg = Traits {
                        physique: sums[0] / n,
                        weapon: sums[1] / n,
                        craft: sums[2] / n,
                        social: sums[3] / n,
                        sense: sums[4] / n,
                        diet: sums[5] / n,
                        adult_size: sums[6] / n,
                        ..ptrait
                    };
                    avg.normalize_budget();
                    ptrait.distance(&avg)
                })
                .unwrap_or(0.0);
            if genetic_dist + 2.2 * trait_dist > params.schism_threshold * 0.85
                && rng.random_bool(0.22)
            {
                let next_sid = neat
                    .0
                    .species_table
                    .keys()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(max_egg_sid)
                    + 1;
                max_egg_sid = next_sid;
                s = next_sid;
                stats.schisms += 1;
                schism = true;
            }
        }

        if params.auto_prune {
            neat.0.optimize_agent(&child_key);
        }

        let Some(mut child_nn) = neat.0.remove(&child_key) else {
            continue;
        };
        child_nn.species = s;
        child_nn.fitness = 0.0;
        child_nn.active = true;
        child_nn.reset_state();
        let generation = child_nn.generation;
        let mut child_traits =
            Traits::crossover_mutate(&ptrait, mate_traits.as_ref(), schism, &mut rng);
        let mut trophic_shift = false;
        if schism && ptrait.diet < 0.45 {
            let any_pred_clan = clan_trait_sum
                .values()
                .any(|&(sums, cnt)| cnt > 0 && (sums[5] / cnt as f32) >= 0.50);
            if !any_pred_clan || rng.random_bool(0.35) {
                child_traits.diet = (ptrait.diet + rng.random_range(0.42..0.70)).clamp(0.52, 0.92);
                child_traits.w_throat += 0.14;
                child_traits.w_muscle += 0.12;
                child_traits.adult_size = (ptrait.adult_size + 0.22).clamp(0.95, 1.45);
                child_traits.normalize_budget();
                inject_predator_reflexes(&mut child_nn, &mut neat.0, &mut rng);
                trophic_shift = true;
            }
        }

        ensure_faction_assets(s, &mut handlers, &mut materials);
        let angle = rng.random_range(0.0..2.0 * PI);
        let dir = Vec2::new(angle.cos(), angle.sin());
        let dist = if trophic_shift {
            rng.random_range(95.0..165.0)
        } else if schism {
            rng.random_range(220.0..320.0)
        } else {
            rng.random_range(22.0..44.0)
        };
        let egg_pos = wrap_pos(ppos.truncate() + dir * dist, half);
        let inc_secs = child_traits.egg_incubation_secs();
        let hatch_mat = child_traits.hatch_maturity();

        spawn_egg_colored(
            &mut commands,
            &handlers,
            egg_pos,
            Egg {
                brain_nn: child_nn.clone(),
                species: s,
                generation,
                traits: child_traits,
                hatch_timer: inc_secs,
                max_timer: inc_secs,
                hatch_maturity: hatch_mat,
            },
        );
        stats.eggs_laid += 1;
        spawned += 1;

        if schism {
            for _ in 0..2 {
                let mut sib_nn = child_nn.clone();
                sib_nn.reset_state();
                sib_nn.species = s;
                let sib_traits = Traits::crossover_mutate(&child_traits, None, false, &mut rng);
                let sib_off = Vec2::new(
                    rng.random_range(-34.0..34.0),
                    rng.random_range(-34.0..34.0),
                );
                let sib_pos = wrap_pos(egg_pos + sib_off, half);
                let sib_inc = sib_traits.egg_incubation_secs();
                spawn_egg_colored(
                    &mut commands,
                    &handlers,
                    sib_pos,
                    Egg {
                        brain_nn: sib_nn,
                        species: s,
                        generation,
                        traits: sib_traits,
                        hatch_timer: sib_inc,
                        max_timer: sib_inc,
                        hatch_maturity: sib_traits.hatch_maturity(),
                    },
                );
                stats.eggs_laid += 1;
                spawned += 1;
            }
        }
    }
}

fn egg_incubation_system(
    mut commands: Commands,
    time: Res<Time>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut handlers: ResMut<Handlers>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut eggs: Query<(Entity, &Hp, &mut Transform, &mut Egg), With<Egg>>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    let mut rng = rand::rng();
    for (e, hp, mut tr, mut egg) in &mut eggs {
        if hp.0 <= 0.0 {
            continue;
        }
        egg.hatch_timer -= dt;
        let progress = (1.0 - (egg.hatch_timer / egg.max_timer.max(0.1))).clamp(0.0, 1.0);
        let s = 0.75 + 0.30 * progress + 0.05 * (progress * 16.0).sin();
        tr.scale = Vec3::splat(s);

        if egg.hatch_timer <= 0.0 {
            let mut nn = egg.brain_nn.clone();
            nn.species = egg.species;
            nn.fitness = 0.0;
            nn.active = true;
            nn.reset_state();
            let key = neat.0.insert_agent(nn);
            neat.0.assign_fixed_species(key, egg.species);
            ensure_faction_assets(egg.species, &mut handlers, &mut materials);
            let mut spawn_tr = Transform::from_xyz(tr.translation.x, tr.translation.y, 0.0);
            spawn_tr.rotation = Quat::from_rotation_z(rng.random_range(0.0..2.0 * PI));
            let hatch_mat = egg.hatch_maturity;
            let body = Body::new_hatchling(hatch_mat);
            let init_hp = (0.70 * egg.traits.max_hp(hatch_mat)).max(0.45);
            let init_sat = 0.85 + 0.35 * egg.traits.w_womb;
            spawn_sectarian_with_body(
                &mut commands,
                &handlers,
                key,
                egg.species,
                egg.generation,
                spawn_tr,
                init_hp,
                init_sat,
                0.95,
                Vec2::ZERO,
                egg.traits,
                body,
            );
            stats.births += 1;
            commands.entity(e).despawn();
        }
    }
}

fn wrap_toroidal_positions_system(
    params: Res<SimParams>,
    mut movers: Query<(&mut Position, &mut Transform), With<Sectarian>>,
) {
    let half = params.world_half_size;
    movers.par_iter_mut().for_each(|(mut pos, mut tf)| {
        if pos.0.x < -half || pos.0.x >= half || pos.0.y < -half || pos.0.y >= half {
            let wrapped = wrap_pos(pos.0, half);
            pos.0 = wrapped;
            tf.translation.x = wrapped.x;
            tf.translation.y = wrapped.y;
        }
    });
}

fn rebuild_spatial_grid(
    params: Res<SimParams>,
    mut grid: ResMut<SpatialGrid>,
    foods: Query<(Entity, &Transform, &FoodKind), With<Food>>,
    sectarii: Query<(Entity, &Transform, &Species), With<Sectarian>>,
    structs: Query<(Entity, &Transform, &Structure), With<Structure>>,
    eggs: Query<(Entity, &Transform, &Egg), With<Egg>>,
) {
    let half = params.world_half_size;
    grid.reset(half);
    let origin = grid.origin;
    let inv_cell = grid.inv_cell;
    let dims = grid.dims;

    let g = &mut *grid;
    let g_foods = &mut g.foods;
    let g_sects = &mut g.sects;
    let g_structs = &mut g.structs;
    let g_eggs = &mut g.eggs;

    ComputeTaskPool::get().scope(|s| {
        s.spawn(async move {
            for (e, tf, kind) in &foods {
                let raw = tf.translation.truncate();
                if !raw.x.is_finite() || !raw.y.is_finite() {
                    continue;
                }
                let pos = wrap_pos(raw, half);
                let cell = SpatialGrid::cell_idx_raw(origin, inv_cell, dims, pos);
                g_foods.insert(cell, (e, pos, kind.morph_cue()));
            }
        });
        s.spawn(async move {
            for (e, tf, sp) in &sectarii {
                let raw = tf.translation.truncate();
                if !raw.x.is_finite() || !raw.y.is_finite() {
                    continue;
                }
                let pos = wrap_pos(raw, half);
                let cell = SpatialGrid::cell_idx_raw(origin, inv_cell, dims, pos);
                g_sects.insert(cell, (e, pos, sp.0));
            }
            for (e, tf, st) in &structs {
                let raw = tf.translation.truncate();
                if !raw.x.is_finite() || !raw.y.is_finite() {
                    continue;
                }
                let pos = wrap_pos(raw, half);
                let cell = SpatialGrid::cell_idx_raw(origin, inv_cell, dims, pos);
                g_structs.insert(cell, (e, pos, st.species, st.kind));
            }
            for (e, tf, egg) in &eggs {
                let raw = tf.translation.truncate();
                if !raw.x.is_finite() || !raw.y.is_finite() {
                    continue;
                }
                let pos = wrap_pos(raw, half);
                let cell = SpatialGrid::cell_idx_raw(origin, inv_cell, dims, pos);
                g_eggs.insert(cell, (e, pos, egg.species));
            }
        });
    });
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
    grid: Res<SpatialGrid>,
    mut stats: ResMut<WorldStats>,
    mut neat: ResMut<Neat>,
    mut effects: ResMut<VisualEffects>,
    mut phero: ResMut<PheromoneGrid>,
    mut sectarii: Query<
        (
            &mut Hp,
            &mut Satiety,
            &mut Stamina,
            &mut Brain,
            &Species,
            &Traits,
            &SensorSight,
            &mut AbilityState,
            &mut Body,
        ),
        (With<Sectarian>, Without<Food>, Without<Structure>, Without<Egg>),
    >,
    mut foods: Query<
        (&mut Hp, &FoodKind),
        (With<Food>, Without<Sectarian>, Without<Structure>, Without<Egg>),
    >,
    mut structures: Query<
        (&mut Hp, &Structure),
        (With<Structure>, Without<Sectarian>, Without<Food>, Without<Egg>),
    >,
    mut eggs: Query<
        (&mut Hp, &Egg),
        (With<Egg>, Without<Sectarian>, Without<Food>, Without<Structure>),
    >,
) {
    if grid.dims == 0 {
        return;
    }
    let dt = time.delta_secs();
    let atk = params.attack_power;
    let allow_share = params.kin_sharing;
    let half = params.world_half_size;
    let grid_ref: &SpatialGrid = &grid;
    let n_sects = grid_ref.sects.items.len();
    if n_sects == 0 {
        return;
    }

    #[derive(Clone)]
    enum Contact {
        Food(Entity),
        Egg(Entity, Vec2, usize),
        Sect(Entity, Vec2, f32),
        Struct(Entity),
    }

    // Phase 1: Parallel broad-phase contact discovery using tight per-kind radii
    let chunk_size = 64usize;
    let n_chunks = n_sects.div_ceil(chunk_size);
    let mut chunk_contacts: Vec<Vec<(usize, Contact)>> = vec![Vec::new(); n_chunks];
    ComputeTaskPool::get().scope(|s| {
        for (ci, out) in chunk_contacts.iter_mut().enumerate() {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(n_sects);
            s.spawn(async move {
                for si in start..end {
                    let (parent_entity, ppos, _) = grid_ref.sects.items[si];
                    grid_ref.for_each_cell_in_radius(ppos, 14.5, |cell| {
                        for &(fe, fpos, _) in grid_ref.foods.cell_iter(cell) {
                            if torus_dist_sq(ppos, fpos, half) <= FOOD_TOUCH_R2 {
                                out.push((si, Contact::Food(fe)));
                            }
                        }
                        for &(ege, epos, egg_sp) in grid_ref.eggs.cell_iter(cell) {
                            if torus_dist_sq(ppos, epos, half) <= FOOD_TOUCH_R2 {
                                out.push((si, Contact::Egg(ege, epos, egg_sp)));
                            }
                        }
                    });
                    grid_ref.for_each_cell_in_radius(ppos, 22.5, |cell| {
                        for &(ste, spos, _, _) in grid_ref.structs.cell_iter(cell) {
                            if torus_dist_sq(ppos, spos, half) <= STRUCT_TOUCH_R2 {
                                out.push((si, Contact::Struct(ste)));
                            }
                        }
                    });
                    grid_ref.for_each_cell_in_radius(ppos, 52.5, |cell| {
                        for &(other_e, opos, _) in grid_ref.sects.cell_iter(cell) {
                            if other_e == parent_entity {
                                continue;
                            }
                            let d_sq = torus_dist_sq(ppos, opos, half);
                            if d_sq <= KIN_SHARE_R2 {
                                out.push((si, Contact::Sect(other_e, opos, d_sq)));
                            }
                        }
                    });
                }
            });
        }
    });

    // Phase 2: Sequential deterministic interaction apply on actual contacts only
    for batch in chunk_contacts {
        for (si, contact) in batch {
            let (parent_entity, ppos, _) = grid.sects.items[si];
            match contact {
                Contact::Food(fe) => {
                    if let Ok((mut food_hp, kind)) = foods.get_mut(fe) {
                        if food_hp.0 <= 0.0 {
                            continue;
                        }
                        if let Ok((
                            _hp,
                            mut satiety,
                            mut stamina,
                            mut brain,
                            _,
                            traits,
                            _,
                            _,
                            mut body,
                        )) = sectarii.get_mut(parent_entity)
                        {
                            if *kind == FoodKind::Flora && traits.diet > 0.72 {
                                continue;
                            }
                            let max_st = traits.max_stomach(body.maturity);
                            // Full carriers can hoard/transport grabbed food without consuming it.
                            if body.grabbed == Some(fe) && body.stomach_load >= max_st * 0.88 {
                                continue;
                            }
                            let bite_mul = traits.bite_rate_mul();
                            let rate = match kind {
                                FoodKind::Flora => 1.8 * bite_mul,
                                FoodKind::Nectar => 2.2 * bite_mul,
                                FoodKind::Carrion => 2.0 * bite_mul,
                            };
                            let room = (max_st - body.stomach_load).max(0.0);
                            if *kind != FoodKind::Nectar && room <= 0.001 {
                                continue;
                            }
                            let max_take = if *kind == FoodKind::Nectar {
                                (dt * rate).min(food_hp.0.max(0.0))
                            } else {
                                (dt * rate).min(food_hp.0.max(0.0)).min(room)
                            };
                            if max_take <= 0.0 {
                                continue;
                            }
                            food_hp.0 -= max_take;
                            match *kind {
                                FoodKind::Carrion => {
                                    let ing = body.ingest(max_take, 1.0, max_st);
                                    let eff = traits.meat_digest_efficiency();
                                    brain.food_eaten += ing;
                                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                        a.fitness += ing * eff;
                                    }
                                }
                                FoodKind::Nectar => {
                                    let n_eff = traits.nectar_efficiency();
                                    let quick = max_take * 0.35;
                                    satiety.0 = (satiety.0 + quick * n_eff).min(2.0);
                                    stamina.0 = (stamina.0 + max_take * 0.65 * n_eff).clamp(0.0, 2.0);
                                    let ing = body.ingest(max_take * 0.65, 0.15, max_st);
                                    brain.food_eaten += max_take;
                                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                        a.fitness += (quick + ing) * n_eff;
                                    }
                                }
                                FoodKind::Flora => {
                                    let ing = body.ingest(max_take, 0.0, max_st);
                                    let eff = traits.plant_digest_efficiency();
                                    brain.food_eaten += ing;
                                    if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                        a.fitness += ing * eff;
                                    }
                                }
                            }
                        }
                    }
                }
                Contact::Egg(ege, epos, egg_sp) => {
                    if let Ok((mut egg_hp, _)) = eggs.get_mut(ege) {
                        if egg_hp.0 <= 0.0 {
                            continue;
                        }
                        if let Ok((
                            _,
                            _,
                            _,
                            mut brain,
                            psp,
                            traits,
                            _,
                            _,
                            mut body,
                        )) = sectarii.get_mut(parent_entity)
                            && egg_sp != psp.0
                            && traits.diet > 0.25
                            && brain.last_outputs[2] > 0.10
                        {
                            let max_st = traits.max_stomach(body.maturity);
                            let room = (max_st - body.stomach_load).max(0.0);
                            let take = (dt * 1.4 * traits.bite_rate_mul())
                                .min(egg_hp.0)
                                .min(room);
                            if take > 0.0 {
                                egg_hp.0 -= take;
                                body.ingest(take, 1.0, max_st);
                                phero.deposit(epos, half, [1.0, 0.1, 0.1], take * 1.1);
                                brain.food_eaten += take;
                                if let Some(a) = neat.0.agents.get_mut(&brain.key) {
                                    a.fitness += take * traits.meat_digest_efficiency();
                                }
                            }
                        }
                    }
                }
                Contact::Sect(other_e, opos, d_sq) => {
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
                            let other_max_hp = other.5.max_hp(other.8.maturity);
                            if allow_share
                                && wants_share
                                && parent.1.0 > min_donor_sat
                                && parent.1.0 > other.1.0 + 0.22
                                && (other.1.0 < 0.85 || other.0.0 < other_max_hp * 0.72)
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
                                        (other.0.0 + (0.22 + 0.25 * psoc) * share).min(other_max_hp);
                                    parent.3.kin_shared += share;
                                    parent.3.coop_bonus += 0.22;
                                    stats.kin_shares += 1;
                                    if share > 0.002 && stats.kin_shares % 3 == 0 {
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
                        } else {
                            let p_scale = parent.5.effective_scale(parent.8.maturity);
                            let o_scale = other.5.effective_scale(other.8.maturity);
                            let bite_r = 11.5 + 6.8 * 0.5 * (p_scale + o_scale);
                            if d_sq <= bite_r * bite_r
                                && parent.2.0 > 0.08
                                && (social_drive > 0.15
                                    || (parent.8.grabbed == Some(other_e) && parent.5.diet > 0.40))
                            {
                                let size_adv = (p_scale / o_scale.max(0.35)).clamp(0.65, 1.95);
                                let pred_jaw = 0.68 + 0.90 * parent.5.diet;
                                let pack_atk = 1.0
                                    + 0.16 * (parent.6.kin_nearby.min(4) as f32) * parent.5.social;
                                let def_mul = other.5.armor_multiplier(other.6.kin_nearby);
                                let raw_dmg = dt
                                    * (0.95 + social_drive.max(0.0) * 1.15)
                                    * parent.5.bite_rate_mul()
                                    * size_adv
                                    * pred_jaw
                                    * (0.60 + 0.40 * parent.8.maturity)
                                    * atk
                                    * pack_atk
                                    * def_mul;
                                parent.2.0 = (parent.2.0 - raw_dmg * 0.22).max(0.0);
                                let dmg = raw_dmg.min(other.0.0.max(0.0));
                                if dmg <= 0.0 {
                                    continue;
                                }
                                let was_alive = other.0.0 > 0.0;
                                other.0.0 -= dmg;
                                other.7.bite_slow_timer = 0.32;
                                phero.deposit(opos, half, [1.0, 0.1, 0.1], dmg * 1.6);
                                let meat_eff = parent.5.meat_efficiency();
                                let max_st = parent.5.max_stomach(parent.8.maturity);
                                parent.8.ingest(dmg * 1.05, 1.0, max_st);
                                parent.1.0 = (parent.1.0 + dmg * 0.20 * meat_eff).min(2.0);
                                parent.3.damage_dealt += dmg;
                                let mut fit_bonus = dmg * 0.85 * meat_eff;
                                if was_alive && other.0.0 <= 0.0 {
                                    parent.3.kills += 1;
                                    stats.predation_kills += 1;
                                    parent.8.ingest(0.42 * o_scale, 1.0, max_st);
                                    parent.1.0 = (parent.1.0 + 0.22 * meat_eff).min(2.0);
                                    parent.3.coop_bonus += 0.65;
                                    fit_bonus += 1.15;
                                }
                                if let Some(a) = neat.0.agents.get_mut(&parent.3.key) {
                                    a.fitness += fit_bonus;
                                }
                            }
                        }
                    }
                }
                Contact::Struct(ste) => {
                    if let Ok((mut st_hp, st)) = structures.get_mut(ste) {
                        if st_hp.0 <= 0.0 {
                            continue;
                        }
                        if let Ok((_, mut satiety, mut stamina, mut brain, psp, _, _, _, _)) =
                            sectarii.get_mut(parent_entity)
                        {
                            let social_drive = brain.last_outputs[2];
                            if st.species != psp.0 && social_drive > 0.25 && stamina.0 > 0.15 {
                                let dmg = (dt * 0.65 * atk).min(st_hp.0.max(0.0));
                                st_hp.0 -= dmg;
                                stamina.0 = (stamina.0 - dmg * 0.35).max(0.0);
                                brain.damage_dealt += dmg;
                            } else if st.species == psp.0 && allow_share && social_drive < -0.25 {
                                let max_st_hp = st.kind.max_hp();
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

#[allow(clippy::too_many_arguments)]
fn grab_and_pheromone_system(
    time: Res<Time>,
    params: Res<SimParams>,
    grid: Res<SpatialGrid>,
    mut phero: ResMut<PheromoneGrid>,
    mut sectarii: Query<
        (
            &Transform,
            &mut LinearVelocity,
            &mut Satiety,
            &mut Stamina,
            &Brain,
            &Species,
            &Traits,
            &mut Body,
        ),
        (With<Sectarian>, Without<Food>, Without<Egg>, Without<Structure>),
    >,
    mut foods: Query<
        &mut Transform,
        (With<Food>, Without<Sectarian>, Without<Egg>, Without<Structure>),
    >,
    mut eggs: Query<
        &mut Transform,
        (With<Egg>, Without<Sectarian>, Without<Food>, Without<Structure>),
    >,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 || grid.dims == 0 {
        return;
    }
    let half = params.world_half_size;

    for (_, _, _, _, _, _, _, mut body) in &mut sectarii {
        body.grabbed_by_rival = false;
    }

    for si in 0..grid.sects.items.len() {
        let (parent_e, _, psp) = grid.sects.items[si];
        let (ppos, fwd, eff_scale, diet, grab_out, mut grabbed_opt, can_grab, carry_ok) =
            if let Ok((tf, _, mut satiety, stamina, brain, _, traits, body)) =
                sectarii.get_mut(parent_e)
            {
                let ppos = wrap_pos(tf.translation.truncate(), half);
                let fwd = tf.local_y().truncate().normalize_or_zero();
                let emit_out = brain.last_outputs[6];
                let ch_rgb = PheromoneGrid::channel_rgb(traits.phero_channel);
                // Passive low-cost body scent trace lets predators track moving prey.
                phero.deposit(ppos, half, ch_rgb, 0.09 * dt);
                if emit_out > 0.15 {
                    let emit = (emit_out - 0.15).clamp(0.0, 1.5);
                    phero.deposit(ppos, half, ch_rgb, emit * dt * 1.4);
                    satiety.0 = (satiety.0 - emit * dt * 0.004).max(0.0);
                }
                (
                    ppos,
                    fwd,
                    traits.effective_scale(body.maturity),
                    traits.diet,
                    brain.last_outputs[5],
                    body.grabbed,
                    stamina.0 > 0.15,
                    stamina.0 > 0.05,
                )
            } else {
                continue;
            };

        if grab_out <= 0.20 || !carry_ok {
            if grabbed_opt.is_some()
                && let Ok((_, _, _, _, _, _, _, mut body)) = sectarii.get_mut(parent_e)
            {
                body.grabbed = None;
            }
            continue;
        }

        if grabbed_opt.is_none() && grab_out > 0.35 && can_grab && fwd.length_squared() > 0.5 {
            let reach = 22.0 * eff_scale.max(0.8);
            let reach_sq = reach * reach;
            let mouth = wrap_pos(ppos + fwd * (10.0 * eff_scale), half);
            let mut best: Option<(f32, Entity)> = None;
            grid.for_each_cell_in_radius(mouth, reach, |cell| {
                for &(ege, epos, _) in grid.eggs.cell_iter(cell) {
                    let delta = torus_delta(ppos, epos, half);
                    let d_sq = delta.length_squared();
                    if d_sq <= reach_sq && d_sq > 1e-4 {
                        let d = d_sq.sqrt();
                        if fwd.dot(delta / d) > 0.10 && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, ege));
                        }
                    }
                }
                for &(fe, fpos, fcue) in grid.foods.cell_iter(cell) {
                    if fcue < -0.5 && diet > 0.72 {
                        continue;
                    }
                    let delta = torus_delta(ppos, fpos, half);
                    let d_sq = delta.length_squared();
                    if d_sq <= reach_sq && d_sq > 1e-4 {
                        let d = d_sq.sqrt();
                        if fwd.dot(delta / d) > 0.10 && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, fe));
                        }
                    }
                }
                for &(oe, opos, _) in grid.sects.cell_iter(cell) {
                    if oe == parent_e {
                        continue;
                    }
                    let delta = torus_delta(ppos, opos, half);
                    let d_sq = delta.length_squared();
                    if d_sq <= reach_sq && d_sq > 1e-4 {
                        let d = d_sq.sqrt();
                        if fwd.dot(delta / d) > 0.10 && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, oe));
                        }
                    }
                }
            });

            if let Some((_, target)) = best {
                grabbed_opt = Some(target);
                if let Ok((_, _, _, _, _, _, _, mut body)) = sectarii.get_mut(parent_e) {
                    body.grabbed = Some(target);
                }
            }
        }

        let Some(target) = grabbed_opt else {
            continue;
        };
        if let Ok((_, _, _, mut stamina, _, _, _, _)) = sectarii.get_mut(parent_e) {
            stamina.0 = (stamina.0 - dt * 0.10).max(0.0);
        }
        let carry_pos = wrap_pos(ppos + fwd * (12.0 * eff_scale), half);
        let mut valid = false;

        if let Ok(mut ftf) = foods.get_mut(target) {
            if torus_delta(ppos, ftf.translation.truncate(), half).length() <= 64.0 {
                ftf.translation.x = carry_pos.x;
                ftf.translation.y = carry_pos.y;
                valid = true;
            }
        } else if let Ok(mut etf) = eggs.get_mut(target) {
            if torus_delta(ppos, etf.translation.truncate(), half).length() <= 64.0 {
                etf.translation.x = carry_pos.x;
                etf.translation.y = carry_pos.y;
                valid = true;
            }
        } else if target != parent_e
            && let Ok([mut holder, mut prey]) = sectarii.get_many_mut([parent_e, target])
        {
            let delta = torus_delta(ppos, prey.0.translation.truncate(), half);
            let dist = delta.length();
            if dist <= 64.0 {
                valid = true;
                let h_scale = holder.6.effective_scale(holder.7.maturity);
                let p_scale = prey.6.effective_scale(prey.7.maturity);
                let contact = 13.0 * 0.5 * (h_scale + p_scale);
                let grip = holder.6.grab_strength(holder.7.maturity);
                let pmass = prey.6.body_mass(prey.7.maturity, prey.7.fat);
                let ratio_p = grip / (grip + pmass).max(0.05);
                let ratio_h = pmass / (grip + pmass).max(0.05);
                if dist > contact && dist > 1e-4 {
                    let dir = delta / dist;
                    let stretch = dist - contact;
                    prey.1.0 += -dir * stretch * (3.2 * ratio_p);
                    holder.1.0 += dir * stretch * (3.2 * ratio_h);
                }
                let drag = (1.0 - 1.4 * dt * ratio_p).clamp(0.70, 1.0);
                prey.1.0 *= drag;
                if prey.5.0 != psp {
                    prey.7.grabbed_by_rival = true;
                }
            }
        }

        if !valid
            && let Ok((_, _, _, _, _, _, _, mut body)) = sectarii.get_mut(parent_e)
        {
            body.grabbed = None;
        }
    }
}

fn sensor_sight(
    params: Res<SimParams>,
    grid: Res<SpatialGrid>,
    mut sectarii: Query<(Entity, &Transform, &Species, &Traits, &mut SensorSight), With<Sectarian>>,
) {
    if grid.dims == 0 {
        return;
    }
    #[inline]
    fn for_each_box_cell(
        grid: &SpatialGrid,
        min_p: Vec2,
        max_p: Vec2,
        max_span: isize,
        mut f: impl FnMut(usize),
    ) {
        let x0 = grid.raw_cell_1d(min_p.x);
        let x1 = x0 + (grid.raw_cell_1d(max_p.x) - x0).min(max_span);
        let y0 = grid.raw_cell_1d(min_p.y);
        let y1 = y0 + (grid.raw_cell_1d(max_p.y) - y0).min(max_span);
        for icy in y0..=y1 {
            let row = grid.wrap_cell(icy) * grid.dims;
            for icx in x0..=x1 {
                f(row + grid.wrap_cell(icx));
            }
        }
    }
    let half = params.world_half_size;
    let max_span = (grid.dims as isize - 1).max(0);
    sectarii
        .par_iter_mut()
        .for_each(|(my_e, tf, sp, traits, mut sensor)| {
            let raw_pos = tf.translation.truncate();
            let fwd = tf.local_y().truncate().normalize_or_zero();
            if !raw_pos.x.is_finite() || !raw_pos.y.is_finite() || fwd.length_squared() < 0.5 {
                return;
            }
            let pos = wrap_pos(raw_pos, half);

            let sight_mul = traits.sight_multiplier();
            let eff_len = SIGHT_CONE_LEN * sight_mul;
            let rival_sight_mul = sight_mul * (1.0 + 0.48 * traits.diet);
            let rival_len = SIGHT_CONE_LEN * rival_sight_mul;
            let struct_r2 = (eff_len * 1.35) * (eff_len * 1.35);

            // (score_dist, actual_dist, delta, cue)
            let mut best_food: Option<(f32, f32, Vec2, f32)> = None;
            let mut best_kin: Option<(f32, Vec2)> = None;
            let mut best_rival: Option<(f32, Vec2)> = None;
            let mut best_struct: Option<(f32, Vec2)> = None;
            let mut local_crowd: u16 = 0;
            let mut kin_nearby: u16 = 0;
            let mut rival_nearby: u16 = 0;
            let crowd_r2 = CROWD_RADIUS * CROWD_RADIUS;
            let pack_r2 = PACK_RADIUS * PACK_RADIUS;
            let perp = Vec2::new(-fwd.y, fwd.x);

            // 1. Food & rival Eggs AABB (sight_mul only)
            let fr = SIGHT_CIRCLE_R * sight_mul;
            let fl = SIGHT_CONE_LEN * sight_mul;
            let fw = SIGHT_CONE_HALF_W * sight_mul;
            let fc1 = fwd * fl + perp * fw;
            let fc2 = fwd * fl - perp * fw;
            let f_min = pos + Vec2::new((-fr).min(fc1.x).min(fc2.x), (-fr).min(fc1.y).min(fc2.y));
            let f_max = pos + Vec2::new(fr.max(fc1.x).max(fc2.x), fr.max(fc1.y).max(fc2.y));
            for_each_box_cell(&grid, f_min, f_max, max_span, |cell| {
                for &(_, fpos, fcue) in grid.foods.cell_iter(cell) {
                    let is_flora = fcue < -0.5;
                    if is_flora && traits.diet > 0.68 {
                        continue;
                    }
                    let appetite = if is_flora {
                        (1.15 - 1.05 * traits.diet).clamp(0.15, 1.15)
                    } else if fcue > 0.8 {
                        (0.28 + 1.40 * traits.diet).clamp(0.28, 1.68)
                    } else {
                        0.85
                    };
                    let delta = torus_delta(pos, fpos, half);
                    if let Some(d) = in_sight_cone_or_circle(delta, fwd, sight_mul) {
                        let score_d = d / appetite;
                        if best_food.is_none_or(|(bs, _, _, _)| score_d < bs) {
                            best_food = Some((score_d, d, delta, fcue));
                        }
                    }
                }

                if traits.diet > 0.22 {
                    let egg_appetite = (0.28 + 1.40 * traits.diet).clamp(0.28, 1.68);
                    for &(_, epos, esp) in grid.eggs.cell_iter(cell) {
                        if esp == sp.0 {
                            continue;
                        }
                        let delta = torus_delta(pos, epos, half);
                        if let Some(d) = in_sight_cone_or_circle(delta, fwd, sight_mul) {
                            let score_d = d / egg_appetite;
                            if best_food.is_none_or(|(bs, _, _, _)| score_d < bs) {
                                best_food = Some((score_d, d, delta, 0.75));
                            }
                        }
                    }
                }
            });

            // 2. Sectarians AABB (union of PACK_RADIUS and rival_sight_mul cone/circle)
            let sr = (SIGHT_CIRCLE_R * rival_sight_mul).max(PACK_RADIUS);
            let sl = SIGHT_CONE_LEN * rival_sight_mul;
            let sw = SIGHT_CONE_HALF_W * rival_sight_mul;
            let sc1 = fwd * sl + perp * sw;
            let sc2 = fwd * sl - perp * sw;
            let s_min = pos + Vec2::new((-sr).min(sc1.x).min(sc2.x), (-sr).min(sc1.y).min(sc2.y));
            let s_max = pos + Vec2::new(sr.max(sc1.x).max(sc2.x), sr.max(sc1.y).max(sc2.y));
            for_each_box_cell(&grid, s_min, s_max, max_span, |cell| {
                for &(other_e, opos, osp) in grid.sects.cell_iter(cell) {
                    if other_e == my_e {
                        continue;
                    }
                    let delta = torus_delta(pos, opos, half);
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
                    if osp == sp.0 {
                        if let Some(d) = in_sight_cone_or_circle(delta, fwd, sight_mul)
                            && best_kin.is_none_or(|(bd, _)| d < bd)
                        {
                            best_kin = Some((d, delta));
                        }
                    } else if let Some(d) = in_sight_cone_or_circle(delta, fwd, rival_sight_mul)
                        && best_rival.is_none_or(|(bd, _)| d < bd)
                    {
                        best_rival = Some((d, delta));
                    }
                }
            });

            // 3. Structures lookup (skip when empty, slice scan when <= 16, else box scan)
            if !grid.structs.items.is_empty() {
                if grid.structs.items.len() <= 16 {
                    for &(_, spos, ssp, _) in &grid.structs.items {
                        if ssp != sp.0 {
                            continue;
                        }
                        let delta = torus_delta(pos, spos, half);
                        let d_sq = delta.length_squared();
                        if d_sq <= struct_r2 {
                            let d = d_sq.sqrt();
                            if best_struct.is_none_or(|(bd, _)| d < bd) {
                                best_struct = Some((d, delta));
                            }
                        }
                    }
                } else {
                    let st_r = eff_len * 1.35;
                    for_each_box_cell(
                        &grid,
                        pos - Vec2::splat(st_r),
                        pos + Vec2::splat(st_r),
                        max_span,
                        |cell| {
                            for &(_, spos, ssp, _) in grid.structs.cell_iter(cell) {
                                if ssp != sp.0 {
                                    continue;
                                }
                                let delta = torus_delta(pos, spos, half);
                                let d_sq = delta.length_squared();
                                if d_sq <= struct_r2 {
                                    let d = d_sq.sqrt();
                                    if best_struct.is_none_or(|(bd, _)| d < bd) {
                                        best_struct = Some((d, delta));
                                    }
                                }
                            }
                        },
                    );
                }
            }

            let encode = |best: Option<(f32, Vec2)>, max_d: f32| -> (f32, f32) {
                match best {
                    None => (0.0, 0.0),
                    Some((d, delta)) => {
                        let angle = fwd.perp_dot(delta).atan2(fwd.dot(delta));
                        (
                            (1.0 - (d / max_d.max(1.0))).clamp(0.0, 1.0),
                            (angle / (PI * 0.5)).clamp(-1.0, 1.0),
                        )
                    }
                }
            };

            sensor.food = encode(best_food.map(|(_, d, delta, _)| (d, delta)), eff_len);
            sensor.food_target = best_food.map(|(_, _, delta, _)| raw_pos + delta);
            sensor.food_cue = best_food.map(|(_, _, _, c)| c).unwrap_or(0.0);
            sensor.kin = encode(best_kin, eff_len);
            sensor.kin_target = best_kin.map(|(_, delta)| raw_pos + delta);
            sensor.rival = encode(best_rival, rival_len);
            sensor.rival_target = best_rival.map(|(_, delta)| raw_pos + delta);
            sensor.allied_struct = encode(best_struct, eff_len * 1.35);
            sensor.struct_target = best_struct.map(|(_, delta)| raw_pos + delta);
            sensor.local_crowd = local_crowd;
            sensor.kin_nearby = kin_nearby;
            sensor.rival_nearby = rival_nearby;
        });
}

fn evaluate_neat(
    time: Res<Time>,
    params: Res<SimParams>,
    world_map: Res<WorldMap>,
    phero: Res<PheromoneGrid>,
    mut neat: ResMut<Neat>,
    mut input_buf: Local<FxHashMap<usize, [f32; NN_INPUTS]>>,
    mut sectarii: Query<
        (
            &mut Brain,
            &SensorSight,
            &Traits,
            &Body,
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
    let half = params.world_half_size;

    // 1. Parallel sensor & pheromone antenna encoding on Bevy's ComputeTaskPool
    sectarii.par_iter_mut().for_each(
        |(mut brain, sensor, traits, body, _, _, tf, _, _, hp, satiety, stamina)| {
            let pos = tf.translation.truncate();
            let fwd = tf.local_y().truncate().normalize_or_zero();
            let pack_bal =
                ((sensor.kin_nearby as f32 - sensor.rival_nearby as f32) / 4.0).clamp(-1.0, 1.0);
            let fert = world_map.fertility_at(pos, patchiness) * 2.0 - 1.0;
            let max_st = traits.max_stomach(body.maturity).max(0.05);
            let max_ft = traits.max_fat(body.maturity).max(0.05);
            let grab_state = if body.grabbed_by_rival {
                -1.0
            } else if body.grabbed.is_some() {
                1.0
            } else {
                0.0
            };
            let (own_phero, for_phero) = phero.sense_antennas(
                pos,
                fwd,
                half,
                PheromoneGrid::channel_rgb(traits.phero_channel),
            );
            brain.inputs = [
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
                (body.stomach_load / max_st).clamp(0.0, 1.0),
                (body.fat / max_ft).clamp(0.0, 1.0),
                body.maturity.clamp(0.0, 1.0),
                grab_state,
                own_phero,
                for_phero,
            ];
        },
    );

    // 2. Gather FxHashMap & run NN forward pass exclusively on Bevy's ComputeTaskPool (no Rayon handoff)
    input_buf.clear();
    for (brain, _, _, _, _, _, _, _, _, _, _, _) in &sectarii {
        input_buf.insert(brain.key, brain.inputs);
    }
    let inp_ref: &FxHashMap<usize, [f32; NN_INPUTS]> = &*input_buf;
    let mut agent_refs: Vec<(usize, &mut NN)> =
        neat.0.agents.iter_mut().map(|(&k, a)| (k, a)).collect();
    let chunk_size = (agent_refs.len() / 8).clamp(32, 128);
    ComputeTaskPool::get().scope(|s| {
        for chunk in agent_refs.chunks_mut(chunk_size) {
            s.spawn(async move {
                for (k, a) in chunk {
                    if a.active
                        && let Some(inp) = inp_ref.get(k)
                    {
                        a.process_network(inp.as_slice());
                    }
                }
            });
        }
    });
    drop(agent_refs);

    // 3. Parallel actuator & complexity-cost writeback
    let inv_dt = 1.0 / time.delta_secs().max(0.001);
    sectarii.par_iter_mut().for_each(
        |(
            mut brain,
            _,
            traits,
            body,
            mut force,
            mut torque,
            mut transform,
            lv,
            av,
            hp,
            satiety,
            _,
        )| {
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
                let grab = clamp_o(5);
                let emit = clamp_o(6);

                let mut f = transform.local_y().truncate().normalize_or_zero()
                    * thrust
                    * 3.8
                    * traits.thrust_multiplier();
                if !f.x.is_finite() || !f.y.is_finite() {
                    f = Vec2::ZERO;
                }
                *force = ConstantForce(f);
                *torque = ConstantTorque(steer * 4.0);

                let eff_scale = traits.effective_scale(body.maturity);
                let max_ft = traits.max_fat(body.maturity).max(0.1);
                let fat_frac = (body.fat / max_ft).clamp(0.0, 1.0);
                let sx = eff_scale * (0.84 + 0.38 * traits.w_armor + 0.28 * fat_frac);
                let sy = eff_scale * (1.14 - 0.16 * traits.w_armor + 0.14 * traits.w_muscle);
                if (sx - transform.scale.x).abs() >= 0.03 || (sy - transform.scale.y).abs() >= 0.03
                {
                    transform.scale = Vec3::new(sx, sy, 1.0);
                }

                brain.linvel = lv.length();
                brain.angvel = av.0;
                brain.last_outputs = [thrust, steer, social, ability, build, grab, emit];
                brain.complexity_cost = complexity_cost_from_nn(a);

                let cur_vital = hp.0 + satiety.0;
                let bonus = std::mem::take(&mut brain.coop_bonus);
                brain.reward_signal =
                    ((cur_vital - brain.prev_vital) * inv_dt * 0.80 + bonus).clamp(-1.0, 1.0);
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
    let body = Body::new_adult(&traits);
    spawn_sectarian_with_body(
        commands,
        handlers,
        key,
        species,
        generation,
        transform,
        hp,
        satiety,
        stamina,
        linvel,
        traits,
        body,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_sectarian_with_body(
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
    body: Body,
) {
    commands.spawn((
        (
            WorldEntity,
            Sectarian,
            Brain::new(key, generation),
            SensorSight::default(),
            traits,
            body,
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

fn pick_isolated_island_home(
    rng: &mut impl RngExt,
    world_map: &WorldMap,
    half: f32,
    patchiness: f32,
    is_mineral_niche: bool,
    chosen_pts: &[Vec2],
) -> Vec2 {
    let sep_scale = (half * 0.40).max(900.0);
    let mut best_pt = Vec2::ZERO;
    let mut best_score = -1.0f32;
    for _ in 0..24 {
        let cand = Vec2::new(rng.random_range(-half..half), rng.random_range(-half..half));
        let min_dist = chosen_pts
            .iter()
            .map(|&p| torus_dist_sq(p, cand, half))
            .fold(f32::INFINITY, f32::min)
            .sqrt();
        let isolation = if min_dist.is_finite() {
            (min_dist / sep_scale).clamp(0.15, 1.6)
        } else {
            1.0
        };
        let fert = world_map.fertility_at(cand, patchiness);
        let biome_score = if is_mineral_niche {
            world_map.mineral_at(cand) * 0.65 + fert * 0.35
        } else {
            fert
        };
        let score = if biome_score < 0.08 {
            biome_score * 0.1 * isolation
        } else {
            biome_score * isolation
        };
        if score > best_score {
            best_score = score;
            best_pt = cand;
        }
    }
    best_pt
}

fn pick_predator_hunting_home(
    rng: &mut impl RngExt,
    world_map: &WorldMap,
    half: f32,
    patchiness: f32,
    prey_pts: &[Vec2],
) -> Vec2 {
    if prey_pts.is_empty() {
        return pick_isolated_island_home(rng, world_map, half, patchiness, false, &[]);
    }
    let anchor = prey_pts[rng.random_range(0..prey_pts.len())];
    let mut best_pt = anchor;
    let mut best_fert = -1.0f32;
    for _ in 0..16 {
        let ang = rng.random_range(0.0..2.0 * PI);
        let dist = rng.random_range(420.0..900.0);
        let cand = wrap_pos(anchor + Vec2::new(ang.cos(), ang.sin()) * dist, half);
        let fert = world_map.fertility_at(cand, patchiness);
        if fert > best_fert {
            best_fert = fert;
            best_pt = cand;
        }
    }
    best_pt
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
    let half = params.world_half_size;
    let mut chosen_pts: Vec<Vec2> = Vec::new();
    let mut prey_pts: Vec<Vec2> = Vec::new();

    match &*launch {
        LaunchConfig::Fresh {
            seed_factions,
            only_seeded,
        } => {
            neat.0 = NeatContinous::new(&template, 0, params.target_factions.max(2));
            neat.0.set_auto_prune(params.auto_prune, 0.14);

            if seed_factions.is_empty() || !only_seeded {
                let fresh_count = if seed_factions.is_empty() {
                    params.initial_population
                } else {
                    params.initial_population / 2
                };
                let k_clans = params.target_factions.clamp(2, 12);
                let per_clan = (fresh_count / k_clans).max(6);

                let mut clan_specs: Vec<(usize, Traits)> = (0..k_clans)
                    .map(|idx| {
                        let sid = idx + 1;
                        (sid, Traits::for_founder_species(sid, &mut rng))
                    })
                    .collect();
                // Spawn prey clans first so predator clans settle within hunting range.
                clan_specs.sort_by_key(|(_, t)| if t.diet >= 0.50 { 1 } else { 0 });

                for (sid, base_traits) in clan_specs {
                    ensure_faction_assets(sid, &mut handlers, &mut materials);
                    let is_mineral_niche = base_traits.structure_kind() == StructureKind::Wall;
                    let best_pt = if base_traits.diet >= 0.50 && !prey_pts.is_empty() {
                        pick_predator_hunting_home(
                            &mut rng,
                            &world_map,
                            half,
                            params.noise_patchiness,
                            &prey_pts,
                        )
                    } else {
                        pick_isolated_island_home(
                            &mut rng,
                            &world_map,
                            half,
                            params.noise_patchiness,
                            is_mineral_niche,
                            &chosen_pts,
                        )
                    };
                    chosen_pts.push(best_pt);
                    if base_traits.diet < 0.50 {
                        prey_pts.push(best_pt);
                    }

                    // Minimal starting brain (2-7 reflex links) stratified by diet.
                    let mut founder_nn =
                        seed_minimal_founder_nn(&template, &base_traits, &mut neat.0, &mut rng);
                    founder_nn.set_plasticity(params.plasticity);
                    founder_nn.set_pruning(params.pruning, 0.2);

                    let mut sp_entry = NeatSpecies::new(0.0);
                    sp_entry.size = 0;
                    neat.0.species_table.insert(sid, sp_entry);

                    for m in 0..per_clan {
                        let mut nn = founder_nn.clone();
                        nn.species = sid;
                        nn.fitness = 0.0;
                        nn.active = true;
                        nn.reset_state();
                        let id = neat.0.insert_agent(nn);
                        neat.0.assign_fixed_species(id, sid);
                        if m > 0 {
                            neat.0.mutate(&id);
                            if m % 2 == 0 {
                                neat.0.mutate(&id);
                            }
                            if let Some(a) = neat.0.agents.get_mut(&id) {
                                a.species = sid;
                            }
                        }
                        let traits = if m == 0 {
                            base_traits
                        } else {
                            Traits::crossover_mutate(&base_traits, None, false, &mut rng)
                        };
                        let p = wrap_pos(
                            best_pt
                                + Vec2::new(
                                    rng.random_range(-420.0..420.0),
                                    rng.random_range(-420.0..420.0),
                                ),
                            half,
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

                    let is_mineral_niche = sf
                        .champion_traits
                        .first()
                        .is_some_and(|t| t.structure_kind() == StructureKind::Wall);
                    let cluster_center = pick_isolated_island_home(
                        &mut rng,
                        &world_map,
                        half,
                        params.noise_patchiness,
                        is_mineral_niche,
                        &chosen_pts,
                    );
                    chosen_pts.push(cluster_center);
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
                        let p = wrap_pos(
                            cluster_center
                                + Vec2::new(
                                    rng.random_range(-420.0..420.0),
                                    rng.random_range(-420.0..420.0),
                                ),
                            half,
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
            neat.0.set_auto_prune(params.auto_prune, 0.14);

            let mut ordered_factions: Vec<&crate::save::SavedFaction> = eco.factions.iter().collect();
            ordered_factions.sort_by_key(|sf| {
                let is_pred = sf
                    .champion_traits
                    .first()
                    .is_some_and(|t| t.diet >= 0.50);
                if is_pred { 1 } else { 0 }
            });
            for sf in ordered_factions {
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

                let is_mineral_niche = sf
                    .champion_traits
                    .first()
                    .is_some_and(|t| t.structure_kind() == StructureKind::Wall);
                let is_pred = sf
                    .champion_traits
                    .first()
                    .is_some_and(|t| t.diet >= 0.50);
                let cluster_center = if is_pred && !prey_pts.is_empty() {
                    pick_predator_hunting_home(
                        &mut rng,
                        &world_map,
                        half,
                        params.noise_patchiness,
                        &prey_pts,
                    )
                } else {
                    pick_isolated_island_home(
                        &mut rng,
                        &world_map,
                        half,
                        params.noise_patchiness,
                        is_mineral_niche,
                        &chosen_pts,
                    )
                };
                chosen_pts.push(cluster_center);
                if !is_pred {
                    prey_pts.push(cluster_center);
                }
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
                    let p = wrap_pos(
                        cluster_center
                            + Vec2::new(
                                rng.random_range(-520.0..520.0),
                                rng.random_range(-520.0..520.0),
                            ),
                        half,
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
