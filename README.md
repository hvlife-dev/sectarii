# Sectarii

Artificial-life ecosystem running on **Bevy 0.20**, **Avian2D 0.8**, **bevy_egui**, and [`rusty_neat`](../rusty_neat/README.md). Each organism ("Sectarian") is controlled in continuous real time by an evolving NEAT neural network with optional neuromodulated Hebbian plasticity and multi-timescale gated memory, while species IDs form competing and cooperating genetic factions across Perlin-noise biomes.

---

## Quick Start & Controls

```bash
cd sectarii
cargo run --release
```

With overrides via environment variables:

```bash
SECTARII_SEED=77 SECTARII_INITIAL_POP=300 SECTARII_MAX_FOOD=1400 cargo run --release
```

Run release integration & 5400-tick stress/equilibrium tests:

```bash
cargo test --release -- --nocapture
```

### Controls

| Input | Action |
| :--- | :--- |
| `W` `A` `S` `D` / Arrow keys | Pan camera (`Free` mode) or nudge leash offset (`FollowBest` / `FollowSelected` modes) |
| Left / Middle Mouse Drag | Momentum pan (`Free`) or pull leash offset (`Follow*` modes) |
| Left Click (without drag) | Select hovered Sectarian (inspect brain, stats, sight & touch gizmos) |
| Mouse Wheel / `+` `-` | Smooth spring-damped zoom in all camera modes |
| `C` | Recenter camera leash onto the followed organism |
| `Space` / `P` | Toggle simulation pause (camera & inspector stay active) |
| `.` (Period) | Advance exactly 1 optimal `1/45 s` simulation step while paused |

---

## Environment Variables

`SimParams::from_env()` parses `SECTARII_*` overrides on startup (applied in the Start Menu and interactive runs; test harnesses reset to `SimParams::default()` for determinism). All numeric variables are clamped to safe bounds.

### Simulation Variables (`SECTARII_*`)

| Variable | Type | Default | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `SECTARII_SEED` | `u32` | `420` | any `u32` | Seed for Perlin fertility/mineral maps and reef obstacles |
| `SECTARII_WORLD_HALF_SIZE` | `f32` | `10400.0` | `1500.0..=30000.0` | Half-width/height of toroidal arena (`[-H, H]^2`; default is `20,800 x 20,800`, 4× legacy area) |
| `SECTARII_SPEED` | `f32` | `1.0` | `0.0..=1024.0` | Optimal `1/45 s` steps per rendered frame (displays `1/x` frames without lowering accuracy; `0` pauses) |
| `SECTARII_STATIC_FRAME_TIME` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Deterministic static frame time mode (advances exact `sim_speed` fixed steps per frame independent of CPU speed) |
| `SECTARII_MAX_FOOD` | `usize` | `3000` | `100..=20000` | Maximum concurrent food items (`Flora`, `Nectar`, `Carrion`) |
| `SECTARII_FOOD_REGROWTH` | `usize` | `6` | `1..=100` | Food regrowth rate setting (`food_spawn_per_tick`; spawns at `rate * 2.15 * dt` sim-time units) |
| `SECTARII_PATCHINESS` | `f32` | `1.2` | `0.1..=3.0` | Contrast multiplier around `0.5` for Perlin fertility clustering |
| `SECTARII_ISLAND_SEPARATION` | `f32` | `0.55` | `0.0..=0.85` | Sea-level threshold separating fertile archipelago islands & mineral atolls with barren abyssal void |
| `SECTARII_OBSTACLES` | `usize` | `56` | `0..=200` | Number of static circular basalt reef obstacles |
| `SECTARII_INITIAL_POP` | `usize` | `360` | `16..=5000` | Starting organism count on a fresh run |
| `SECTARII_MIN_POP` | `usize` | `80` | `0..=2000` | Minimum population floor (top agents reproduce asexually below this) |
| `SECTARII_MAX_POP` | `usize` | `900` | `50..=5000` | Hard population ceiling for reproduction |
| `SECTARII_FACTIONS` | `usize` | `8` | `1..=50` | Initial founder clan count (and half of the organic schism ceiling `min(2*N, 18)`) |
| `SECTARII_METABOLISM` | `f32` | `1.0` | `0.1..=5.0` | Global satiety & starvation drain multiplier |
| `SECTARII_ATTACK` | `f32` | `1.0` | `0.0..=5.0` | Inter-faction bite damage multiplier (`0.0` disables predation damage) |
| `SECTARII_REPRO_THRESHOLD` | `f32` | `1.38` | `1.05..=2.0` | Minimum `Satiety` required to reproduce (`Hp > 0.65` and `repro_cd <= 0` also required) |
| `SECTARII_SCHISM_THRESHOLD` | `f32` | `2.65` | `1.0..=6.0` | Combined genetic + trait divergence distance required for a rare organic clan schism |
| `SECTARII_PLASTICITY` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Enable Hebbian lifetime plasticity in agent brains |
| `SECTARII_AUTO_PRUNE` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Automatically optimize away disabled fossils, dead branches, and redundant relays (no hard brain-size ceiling) |
| `SECTARII_KIN_SHARING` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Allow same-faction Satiety/HP sharing |
| `SECTARII_CARRION` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Drop decaying `Carrion` on non-starved deaths (`Satiety > 0.08`) |
| `SECTARII_PAUSED` | `bool` | `false` | `1/true/yes/on`, `0/false/no/off` | Start with simulation paused |
| `SECTARII_STRUCTURES` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Allow factions to build `Wall`, `Farm`, and `Hive` structures |
| `SECTARII_MAX_STRUCTURES` | `usize` | `180` | `0..=1000` | Maximum concurrent faction structures world-wide |

### Graphics & Runtime Variables (Bevy / wgpu / Wayland)

| Variable | Example | Effect |
| :--- | :--- | :--- |
| `WGPU_BACKEND` | `vulkan` / `gl` | Force graphics backend (Linux defaults to Vulkan) |
| `WINIT_UNIX_BACKEND` | `wayland` / `x11` | Select Linux windowing backend |
| `RUST_LOG` | `info,sectarii=debug,wgpu=warn` | Override runtime log verbosity (`release_max_level_warn` is enabled in `Cargo.toml`) |
| `RUST_BACKTRACE` | `1` | Print stack traces on panics |

---

## Code Structure & Architecture

```text
sectarii/src/
├── main.rs      # App assembly, SimParams (+ from_env), pause hotkey, vitality/HP/stamina loops, stress tests
├── world.rs     # Perlin/FBM fertility & mineral noise maps, backdrop sprite, meshes, basalt reefs
├── food.rs      # Flora/Nectar/Carrion spawning on islands, sim-time regrowth, biomass carrion
├── pheromone.rs # 256x256 toroidal 3-channel diffusing chemical grid (parallel diffusion), antenna sensing, plumes
├── faction.rs   # Zero-sum WAGG organs, diet, WeaponKind, StructureKind (Wall/Farm/Hive), egg mesh
├── sectarii.rs  # 22->7 minimal NEAT brains, Body/Egg lifecycle, grabbing, parallel SpatialGrid & contacts
├── camera.rs    # Weighted momentum Free camera, leashed FollowBest/FollowSelected, smooth zoom (up to 24x)
├── save.rs      # SaveVault scanning + TOML serialization for saves/ecosystems/ and saves/factions/
└── ui.rs        # StartMenu, introspective HUD tooltips, interactive Brain Explorer, history plots
```

### App States & Schedule Pipeline

- **States (`AppState`)**: `StartMenu` -> `Running` (all spawned world objects carry `WorldEntity`, despawned cleanly on `OnEnter(AppState::StartMenu)` by `cleanup_world_on_menu`).
- **Timebases**: `FixedUpdate` always runs with an exact optimal `1/45 s` quantum (`SIM_STEP_HZ = 45.0`) and Avian2D `Time<Physics>` runs at a constant `relative_speed = 1.5` (`PHYSICS_RELATIVE_SPEED`, `SubstepCount(2)`). Presentation uses `PresentMode::AutoNoVsync` to avoid Wayland swapchain stalls. `Time<Virtual>` is paused at startup and driven explicitly by `drive_sim_clock_system` in `RunFixedMainLoopSystems::BeforeFixedMainLoop`: in **static frame time** mode (default), each rendered frame advances exact `sim_speed` fixed steps (`1/x` displayed frames, independent of CPU speed and immune to frame-drop death spirals); in wall-clock mode, clamped `Time<Real>::delta()` (`<= 50 ms`) is scaled by `sim_speed` (capped at `64` steps/frame). Camera smoothing still reads wall-clock `Time<Real>` so pan/zoom stay responsive at any speed or while paused.
- **Parallel ComputeTaskPool pipeline**: `rebuild_spatial_grid` (food vs sect/struct/egg buckets), `sensor_sight`, `sensor_steal` (parallel contact discovery + deterministic apply), `diffuse_pheromones_system` (row-banded parallel diffusion), `metabolism_system` (merged satiety/digestion/growth/fat/NFDS/stamina pass with brain complexity cost), and `evaluate_neat` (sensor encoding, `FxHashMap` neural forward pass, and actuator writeback) all run on Bevy's `ComputeTaskPool` without Rayon pool ping-pong.
- **Brain optimization & Explorer**: `rusty_neat` automatically removes disabled fossils, dead-end branches, invalid `-> Input` recurrent targets, and redundant `Identity`/memoryless relays via `NN::optimize_structure` & `auto_prune_step` with **no ceiling on network growth**. Click **Brain Explorer** in the Inspector (or click any neuron) to pan/zoom, isolate pathways, inspect live synapses/gates/modulators/memory half-lives, and jump across neighbors.
- **Toroidal topology**: The arena `[-H, H)^2` wraps seamlessly across opposite edges for organisms (`FixedFirst` `wrap_toroidal_positions_system` between `TransformEasingSystems::Reset` and `UpdateStart` so interpolation never streaks), `SpatialGrid` / sight / touch / structures / mating, picking, camera tracking, and 4D Clifford-torus periodic Perlin biomes rendered across a `3x3` grid of `BackdropTile` sprites.

| Schedule | Systems / Order |
| :--- | :--- |
| `PreStartup` | `setup_camera_prestartup` (runs before `EguiStartupSet::InitContexts`) |
| `Startup` | `world::init_shared_meshes` (shared Sectarian, Food, Wall, Farm, Hive meshes, materials, backdrop) |
| `OnEnter(Running)` | `reset_sim_clock_system`, `world::setup_world_environment` (`WorldEnvReady`) -> `food::setup_food` & `sectarii::setup_sectarii`, `ui::reset_ui_on_enter` |
| `RunFixedMainLoop` (`BeforeFixedMainLoop`) | `main::toggle_pause_input_system` -> `main::drive_sim_clock_system` |
| `Update` | `ui`: (`hover_and_pick_system` -> `draw_sensor_ranges_gizmos` -> `faction::draw_effects_gizmos`) |
| `FixedFirst` | `sectarii::wrap_toroidal_positions_system` (between `TransformEasingSystems::Reset` and `UpdateStart`) |
| `FixedUpdate` (when `Running`, `!paused` & `sim_speed > 0`, or single-stepping via `.`) | `main` (`.chain().before(SectariiSimSet)`): `sync_world_params` -> `metabolism_system`<br>`food` (`.before(SectariiSimSet)`): `regrow_system`, `carrion_decay_system`<br>`sectarii` (`SectariiSimSet`, `.chain()`): `rebuild_spatial_grid` -> `sensor_sight` -> `sensor_steal` -> `grab_and_pheromone_system` -> `diffuse_pheromones_system` -> `faction::ability_and_build_system` -> `faction::structure_tick_system` -> `faction::venom_tick_system` -> `faction::tick_visual_effects_system` -> `reproduction_system` -> `egg_incubation_system` -> `update_system` -> `evaluate_neat`<br>`main` (`.chain().after(SectariiSimSet)`): `hp_system` -> `food_hp_system` -> `egg_hp_system`<br>`ui` (`.after(SectariiSimSet)`): `sample_history` |
| `PostUpdate` | `camera::camera_control_system` (before `TransformSystems::Propagate`) |
| `EguiPrimaryContextPass` | `ui::start_menu_ui` (`StartMenu`) / `ui::running_ui` (`Running`) |

### Saves & Persistence (`save.rs`)

- **Ecosystem saves**: `saves/ecosystems/<name>.toml` (`SavedEcosystem` containing `SimParams` + top `4` champions per active faction).
- **Faction saves**: `saves/factions/<name>.toml` (`SavedFaction` storing faction color, origin species, best fitness, pop size, champion `NN` structs, and `champion_traits`).
- Legacy `12 -> 3` saved brains are upgraded on load via `sectarii::upgrade_nn_io` (using reserved I/O slot space). Both ecosystem and faction saves can be loaded or mixed in the Start Menu.

---

## Tuning Mechanics (Where to Edit Values)

### 1. Food Growth & Biomes (`world.rs`, `food.rs`)

- **Food values, trophic cues & decay** (`food.rs`, `world.rs`, `main.rs`):
  - Seasonal emerald/violet (`SporeB`) toxicity phases were removed so biomes stay aligned with `BackdropTile` islands and `FdCue` acts strictly as a stable trophic signal (`-1.0` `Flora`, `0.0` `Nectar`, `+0.75` rival `Egg`, `+1.0` `Carrion`).
  - `Flora`: initial HP `0.65..1.05` (cap `1.2`). Intake `1.8x`; eaten when `diet <= 0.72` (pure carnivores ignore `Flora`), digested via `plant_digest_efficiency = 1.24 * (1 - diet)^1.30 + 0.12`.
  - `Nectar`: initial HP `1.25..1.75` (cap `2.0`). Intake `2.2x`, gives `nectar_efficiency` scaled quick Satiety, Stamina (`0.65x`), and stomach load.
  - `Carrion`: spawned from organism biomass (`0.36 * scale^2 + 0.95 * fat + 0.65 * stomach + 0.35 * satiety`), split into 2 chunks above `1.30`, decays at `0.015/sec`, intake `2.0x`, digested via `meat_digest_efficiency = 2.25 * diet^1.10 + 0.24` (with `1.0 + 0.85 * meat_share` faster digestion rate).
  - `regrow_system` uses an accumulator (`dt * food_spawn_per_tick * 2.15`, capped at `32` spawns/step) spawning `22%` `Nectar` and `78%` `Flora`.

### 2. Organism Metabolism, Longevity & Birth-Locked Clans (`main.rs`, `sectarii.rs`)

- **Pack warmth, longevity & anti-crowding drain** (`main.rs::satiety_system`):
  - Neighbors within `PACK_RADIUS = 115.0` give a mild warmth discount (`pack_mul = 1.0 - 0.045 * kin_nearby.min(4)`, up to `-18%`) when `local_crowd <= 5`.
  - Tight stacking beyond `4` neighbors within `CROWD_RADIUS = 44.0` and regional density beyond `6` neighbors within `PACK_RADIUS = 115.0` apply `crowd_mul = 1.0 + ((local_crowd - 4) * 0.28 + (total_nearby - 6) * 0.09).min(2.5)`.
  - Gentle senescence after `age > 175s` (`age_mul = 1.0 + ((age - 175) * 0.010).min(1.6)`) and **Negative Frequency-Dependent Selection (NFDS)** `eco_load = (0.62 * clan_load + 0.38 * global_load).clamp(0.48, 4.2)`, so overgrown mega-clans face stronger intraspecific competition while rare specialist clans retain ecological refuge.
  - Drain: `satiety -= (dt / 88.0) * metabolism * traits.metabolic_multiplier() * pack_mul * crowd_mul * age_mul * eco_load`. When `satiety <= 0`, HP drains at `(dt / 18.0) * metabolism`.
- **Movement stamina** (`main.rs::stamina_system`):
  - Recovers `+dt * 0.45` below `cruise = 16.5 + 3.5 * (1.0 - physique)`; drains `(linvel - (cruise - 1.0))^2 * dt * 0.00045` when sprinting faster (`< 0` overflows at `0.35x` into Satiety, then `0.25x` into HP).
- **Reproduction & Birth-Locked Clans** (`sectarii.rs::reproduction_system`):
  - Requires `satiety > reproduction_threshold` (default `1.38`), `hp > 0.65`, and `repro_cd <= 0.0`.
  - Deducts `0.80` Satiety, sets `repro_cd = 10.0s`, and spawns the child `52..96` units away (`linvel = 20.0` outward) with `Hp(0.85)`, `Satiety(0.62)`, `Stamina(0.95)`.
  - Offspring strictly inherit their parent's clan (`NeatContinous::assign_fixed_species`); living entities **never** switch factions. Only populous clans (`size >= 28`) below `max_clans = min(2 * target_factions, 18)` can bud a new clan via rare organic schism (`genetic_dist + 1.8 * trait_dist > schism_threshold`, `18%` roll).

### 3. Combat, Kin Sharing & Sensors (`sectarii.rs`)

- **Sensors & Spatial Grid (`GRID_CELL = 215.0`)**:
  - Sight checks a `42.0 * sight_mul` close circle plus forward cone (`(185.0, 92.0) * sight_mul`), and detects nearest allied structure within `eff_len * 1.35`.
  - Touch (`sensor_steal`) uses `FOOD_TOUCH_R2` (`(TOUCH_RADIUS + 6.5)^2`, `TOUCH_RADIUS = 7.5`), `SECT_TOUCH_R2` (`(TOUCH_RADIUS + 6.0)^2`), `KIN_SHARE_R2` (`34.0^2`), and `STRUCT_TOUCH_R2` (`22.0^2`).
- **Kin sharing (`same_faction`)**:
  - When `kin_sharing` is enabled, (`social_drive < -0.15` or `repro_cd > 0.0` with `parent.satiety > 1.08`, or passive `social_drive < 0.05 && social > 0.45` with `parent.satiety > repro_threshold + 0.06`), `parent.satiety > other.satiety + 0.22`, and needy kin (`satiety < 0.85 || hp < 0.85`) within `KIN_SHARE_R2` (`52.0^2`): transfers Satiety at `(74% + 20%*social)` Satiety + `(22% + 25%*social)` HP conversion with a subtle cyan pulse, `coop_bonus = +0.22`, and inclusive fitness. Same-faction cannibalism is disabled.
  - Kin also repair damaged allied structures (`hp < 80% max_hp`, `satiety > 1.15`, `social_drive < -0.25`) up to each structure's `max_hp` at `1.4x` efficiency.
- **Inter-faction predation (`!same_faction`)**:
  - Size-scaled bite reach (`bite_r = 11.5 + 6.8 * avg_scale`), low stamina gate (`stamina > 0.08`), and trigger on `social_drive > 0.15` (or while grabbing a rival with `diet > 0.40`).
  - Predator damage scales with `size_adv` (`p_scale / o_scale`, `0.65..1.95`), `pred_jaw = 0.68 + 0.90 * diet`, `bite_rate_mul()`, `pack_atk`, and `armor_multiplier()`. Bites briefly slow prey (`bite_slow_timer = 0.32s`; `MandibleLunge` grabs and slows `0.45s`), yield instant meat satiety + stomach load + NEAT fitness, and award a lethal kill bonus.
  - Predators spawn within hunting range (`420..900 px`) of prey colonies, get expanded rival vision (`1 + 0.48 * diet`), diet-filtered food appetite, passive prey scent tracking (`0.09 * dt`), trophic-shift schisms, and apex hunter immigration if predators go extinct.
  - Rivals gnaw enemy structures when `social_drive > 0.25`.

### 4. Evolvable Faction Traits, Special Attacks & Structures (`faction.rs`)

- **Heritable Morphology (`Traits`)**:
  - **Budgeted power genes** (`physique + social + sense <= 1.85`): higher `physique` trades top speed (`thrust_multiplier = 1.18 - 0.28 * physique`) for melee armor & mass; `social` strengthens kin healing, pack attack/defense, and farm/hive specialization; `sense` expands sight distance (`0.78 + 0.34 * sense`) at a mild metabolic cost (`0.92 + 0.16 * sense`).
  - **Modal specialization genes**: `weapon` selects `MandibleLunge` (`< 0.34`), `VenomStrike` (`< 0.67`), or `ShockPulse` (`>= 0.67`); `craft` selects `Wall` (`< 0.34`), `Farm` (`< 0.67`), or `Hive` (`>= 0.67`). Founders start in distinct ecological colonies by `species % 6` and diverge further on speciation.
- **Special Attacks (`output[3] > 0.45`, `cd = 2.8s`, `-0.22` Stamina)**:
  - `MandibleLunge`: forward velocity surge (`+18.0`) + heavy bite (`range = 30.0`, `36%` Satiety + `18%` HP leech).
  - `VenomStrike`: toxic strike (`range = 38.0`) applying `3.5s` DoT via `AbilityState.venom_timer`/`venom_dps` (`0.085 * atk/s` HP drain + stamina drain + movement slow).
  - `ShockPulse`: wide cone blast (`range = 64.0`, up to 3 rivals) with knockback (`+22.0` velocity).
- **Structures (`output[4] > 0.55`, `cd = 9.0s`, `satiety > 1.16`, `-0.50` Stamina, `-0.14..0.18` Satiety)**:
  - Spending mostly Stamina + immediate `coop_bonus = +0.30` and ongoing owner fitness lets NEAT discover and reinforce building without starving builders:
  - `Bio-Wall` (`hp = 2.6`): static defensive barrier placed behind/flanking the builder (`-22 * fwd`), condenses golden `Nectar` on `Mineral Ridges` (`mineral > 0.42`) with reduced decay, and restores `+0.14 * dt` Stamina to nearby kin (`78 px`).
  - `Mycelium Farm` (`hp = 1.6`): periodically sprouts `Nectar` (`28%`) and `Flora` (`72%`, rate `(0.040 + 0.046 * soil_fertility) * food_saturation`), crediting `+0.30` owner fitness per bloom.
  - `Pheromone Hive` (`hp = 1.8`): acts as a clan granary (surplus deposits `0.04*dt` when `satiety > repro_threshold + 0.06`, hungry members draw `0.14*dt` at `92%` efficiency when `satiety < 0.85`), and heals nearby kin within `115.0 px` only when `satiety > 0.18` with crowd-diluted scaling (`4 / (4 + kin_in_range)` * `0.09*dt` HP, `0.24*dt` Stamina), crediting `+0.08*dt` owner fitness.

### 5. Neural Network I/O & Mutation Weights (`sectarii.rs::build_template_nn`)

- **22 Inputs** (`size_free = (4, 4)`, outputs start at node `27`):
  - `0..1`: closest visible food or rival egg `(proximity [0..1], normalized angle [-1..1])`
  - `2..3`: closest visible same-faction kin `(proximity, angle)`
  - `4..5`: closest visible rival `(proximity, angle)`
  - `6..8`: internal vitals `hp * 0.5`, `satiety * 0.5`, `stamina * 0.5` (`[0..1]`)
  - `9..10`: normalized speed `(linvel / 40.0).min(1.5)`, closest visible trophic cue (`-1.0` `Flora`, `0.0` `Nectar`/none, `+0.75` rival `Egg`, `+1.0` `Carrion`)
  - `11`: `reward_signal = clamp((cur_vital - prev_vital) * inv_dt * 0.80 + coop_bonus, -1, 1)` (feeds Hebbian neuromodulation)
  - `12..13`: nearest allied structure `(proximity, angle)`
  - `14`: local pack balance `clamp((kin_nearby - rival_nearby) / 4.0, -1, 1)` (`PACK_RADIUS = 115.0`)
  - `15`: local Perlin soil fertility (`fertility * 2.0 - 1.0`)
  - `16..18`: `stomach_fullness` (`[0..1]`), `fat_reserve` (`[0..1]`), `maturity` (`[0.22..1.0]`)
  - `19`: `grab_state` (`+1.0` holding, `-1.0` grabbed by rival, `0.0` free)
  - `20..21`: bilateral antenna pheromone gradients `(own_grad, foreign_blood_grad)` (`[-1..1]`, positive = stronger on left)
- **7 Outputs (`[-2, 2]`)**:
  - `0`: forward thrust (`thrust * 3.8 * thrust_multiplier`)
  - `1`: steering torque (`steer * 4.0`)
  - `2`: `social_drive` (`< -0.15` shares/repairs with kin, `> 0.25` attacks rivals/eggs/enemy structures)
  - `3`: `ability_trigger` (`> 0.45` triggers faction `WeaponKind` special attack)
  - `4`: `build_trigger` (`> 0.55` builds faction `StructureKind`)
  - `5`: `grab_drive` (`> 0.35` grabs food/eggs/sectarians; `<= 0.20` releases)
  - `6`: `pheromone_emit` (`> 0.15` deposits faction-channel chemical scent into `PheromoneGrid`)
- **Topology**: `22 -> 7` (`size_free = (4, 4)`), minimal 2–4 link starting reflex brains, `recurrence = true`, initial link prob `0.65`, allowed activations `[HyperbolicTangent, SigmoidBipolar, SELU, Identity, Sinusoid]`, and mutation weights `[180, 24, 10, 14, 4, 2, 2, 10, 18, 12, 3, 8, 6]` (legacy `16 -> 5` saves upgrade losslessly via `NN::expand_io`).
