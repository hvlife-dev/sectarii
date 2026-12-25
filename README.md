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

---

## Environment Variables

`SimParams::from_env()` parses `SECTARII_*` overrides on startup (applied in the Start Menu and interactive runs; test harnesses reset to `SimParams::default()` for determinism). All numeric variables are clamped to safe bounds.

### Simulation Variables (`SECTARII_*`)

| Variable | Type | Default | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `SECTARII_SEED` | `u32` | `42` | any `u32` | Seed for Perlin fertility/mineral maps and reef obstacles |
| `SECTARII_WORLD_HALF_SIZE` | `f32` | `5200.0` | `1500.0..=15000.0` | Half-width/height of square arena (`[-H, H]^2`) |
| `SECTARII_SPEED` | `f32` | `2.0` | `0.0..=20.0` | Initial simulation time multiplier (`0` pauses) |
| `SECTARII_MAX_FOOD` | `usize` | `2500` | `100..=20000` | Maximum concurrent food items (`Flora`, `SporeB`, `Nectar`, `Carrion`) |
| `SECTARII_FOOD_REGROWTH` | `usize` | `5` | `1..=100` | Food regrowth rate setting (`food_spawn_per_tick`; spawns at `rate * 2.15 * dt` sim-time units) |
| `SECTARII_PATCHINESS` | `f32` | `1.2` | `0.1..=3.0` | Contrast multiplier around `0.5` for Perlin fertility clustering |
| `SECTARII_OBSTACLES` | `usize` | `34` | `0..=200` | Number of static circular basalt reef obstacles |
| `SECTARII_INITIAL_POP` | `usize` | `360` | `16..=5000` | Starting organism count on a fresh run |
| `SECTARII_MIN_POP` | `usize` | `80` | `0..=2000` | Minimum population floor (top agents reproduce asexually below this) |
| `SECTARII_MAX_POP` | `usize` | `900` | `50..=5000` | Hard population ceiling for reproduction |
| `SECTARII_FACTIONS` | `usize` | `8` | `1..=50` | Initial founder clan count (and half of the organic schism ceiling `min(2*N, 18)`) |
| `SECTARII_METABOLISM` | `f32` | `1.0` | `0.1..=5.0` | Global satiety & starvation drain multiplier |
| `SECTARII_ATTACK` | `f32` | `1.0` | `0.0..=5.0` | Inter-faction bite damage multiplier (`0.0` disables predation damage) |
| `SECTARII_REPRO_THRESHOLD` | `f32` | `1.38` | `1.05..=2.0` | Minimum `Satiety` required to reproduce (`Hp > 0.65` and `repro_cd <= 0` also required) |
| `SECTARII_SCHISM_THRESHOLD` | `f32` | `2.65` | `1.0..=6.0` | Combined genetic + trait divergence distance required for a rare organic clan schism |
| `SECTARII_PLASTICITY` | `bool` | `true` | `1/true/yes/on`, `0/false/no/off` | Enable Hebbian lifetime plasticity in agent brains |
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
├── food.rs      # Flora/Nectar/Carrion spawning, sim-time normalized regrowth, carrion decay
├── faction.rs   # Evolvable Traits, WeaponKind attacks, StructureKind (Wall/Farm/Hive), Venom & pulses
├── sectarii.rs  # 16->5 NEAT template, SpatialGrid, sight/touch/pack sensors, combat/kin share, reproduction
├── camera.rs    # Weighted momentum Free camera, leashed FollowBest/FollowSelected, smooth zoom
├── save.rs      # SaveVault scanning + TOML serialization for saves/ecosystems/ and saves/factions/
└── ui.rs        # StartMenu, telemetry HUD, faction traits leaderboard, bezier brain & history plots
```

### App States & Schedule Pipeline

- **States (`AppState`)**: `StartMenu` -> `Running` (all spawned world objects carry `WorldEntity`, despawned cleanly on `OnEnter(AppState::StartMenu)` by `cleanup_world_on_menu`).
- **Timebases**: `FixedUpdate` runs at `45 Hz` scaled by `Virtual` (`max_delta = 100 ms`), Avian2D `Time<Physics>` syncs to `params.sim_speed * 1.5` (or `0.0` when `params.paused`), while camera smoothing reads wall-clock `Time<Real>` so camera feel stays independent of sim speed or pause state.

| Schedule | Systems / Order |
| :--- | :--- |
| `PreStartup` | `setup_camera_prestartup` (runs before `EguiStartupSet::InitContexts`) |
| `Startup` | `world::init_shared_meshes` (shared Sectarian, Food, Wall, Farm, Hive meshes, materials, backdrop) |
| `OnEnter(Running)` | `world::setup_world_environment` (`WorldEnvReady`) -> `food::setup_food` & `sectarii::setup_sectarii`, `ui::reset_ui_on_enter` |
| `Update` | `main::toggle_pause_input_system` -> `main::sync_physics_speed`, `ui`: (`sample_history` -> `hover_and_pick_system` -> `draw_sensor_ranges_gizmos` -> `faction::draw_effects_gizmos`) |
| `FixedUpdate` (when `Running`, `!paused` & `sim_speed > 0`) | `main` (`.chain().before(SectariiSimSet)`): `drift_seasons` -> `satiety_system` -> `stamina_system`<br>`food` (`.before(SectariiSimSet)`): `regrow_system`, `carrion_decay_system`<br>`sectarii` (`SectariiSimSet`, `.chain()`): `rebuild_spatial_grid` -> `sensor_sight` -> `sensor_steal` -> `faction::ability_and_build_system` -> `faction::structure_tick_system` -> `faction::venom_tick_system` -> `reproduction_system` -> `update_system` -> `evaluate_neat`<br>`main` (`.chain().after(SectariiSimSet)`): `hp_system` -> `food_hp_system` |
| `PostUpdate` | `camera::camera_control_system` (before `TransformSystems::Propagate`) |
| `EguiPrimaryContextPass` | `ui::start_menu_ui` (`StartMenu`) / `ui::running_ui` (`Running`) |

### Saves & Persistence (`save.rs`)

- **Ecosystem saves**: `saves/ecosystems/<name>.toml` (`SavedEcosystem` containing `SimParams` + top `4` champions per active faction).
- **Faction saves**: `saves/factions/<name>.toml` (`SavedFaction` storing faction color, origin species, best fitness, pop size, champion `NN` structs, and `champion_traits`).
- Legacy `12 -> 3` saved brains are upgraded on load via `sectarii::upgrade_nn_io` (using reserved I/O slot space). Both ecosystem and faction saves can be loaded or mixed in the Start Menu.

---

## Tuning Mechanics (Where to Edit Values)

### 1. Food Growth & Biomes (`world.rs`, `food.rs`)

- **Biome noise** (`world.rs`):
  - `WorldMap::fertility_at`: 3-octave FBM Perlin (`scale = 0.00052`), contrast-adjusted around `0.5` by `noise_patchiness`. Drives green/teal groves and `Flora` placement (`fertility + jitter(0..0.32)`, best of `4` samples).
  - `WorldMap::mineral_at`: ridged 2-octave FBM Perlin (`scale = 0.00078`). Drives warm mineral ridges and `Nectar` placement (`15%` spawn ratio; `mineral^2 + jitter(0..0.16)`).
  - `drift_seasons` advances `season_phase` at `dt * 0.008` so fertile regions slowly migrate over time.
- **Food values, seasonal spore polymorphism & decay** (`food.rs`, `world.rs`, `main.rs`):
  - `WorldMap::spore_polarity()` oscillates as `(season_phase * 14.0).sin()` (flipping sign every `~28` sim-seconds so a veteran organism experiences multiple reversals in one lifetime):
  - `Flora` (emerald Morph A, cue `-1.0`) & `SporeB` (violet Morph B, cue `+1.0`): initial HP `0.65..1.05` (cap `1.2`). Intake `1.8x`; nutritious when aligned with `spore_polarity()` (`flora_digest_efficiency * (0.95 + 0.35 * alignment)` Satiety + `0.10` HP), bitter/nauseating when opposite (`-0.14 * toxin_multiplier` Satiety, `-0.18 * toxin_multiplier` Stamina, `-0.04 * toxin_multiplier` HP, `coop_bonus -= 0.45`).
  - `Nectar` (cue `0.0`): initial HP `1.25..1.75` (cap `2.0`). Intake `2.2x`, gives `nectar_efficiency` (`0.80 + 0.65 * physique`) scaled Satiety, Stamina (`0.65x`), and HP (`0.16x`).
  - `Carrion` (cue `0.0`): spawned on non-starved deaths (`satiety > 0.08`) with HP `(0.18 + satiety * 0.35).clamp(0.18, 0.60)`. Decays at `0.035/sec`, intake `2.0x`, yields `0.95 * meat_efficiency` Satiety + `0.25 * meat_efficiency` HP.
  - `regrow_system` uses an accumulator (`dt * food_spawn_per_tick * 2.15`, capped at `32` spawns/step) so food supply scales cleanly with `sim_speed`.

### 2. Organism Metabolism, Longevity & Birth-Locked Clans (`main.rs`, `sectarii.rs`)

- **Pack warmth, longevity & anti-crowding drain** (`main.rs::satiety_system`):
  - Neighbors within `PACK_RADIUS = 115.0` give a mild warmth discount (`pack_mul = 1.0 - 0.045 * kin_nearby.min(4)`, up to `-18%`) when `local_crowd <= 5`.
  - Tight stacking beyond `4` neighbors within `CROWD_RADIUS = 44.0` and regional density beyond `6` neighbors within `PACK_RADIUS = 115.0` apply `crowd_mul = 1.0 + ((local_crowd - 4) * 0.28 + (total_nearby - 6) * 0.09).min(2.5)`.
  - Gentle senescence after `age > 175s` (`age_mul = 1.0 + ((age - 175) * 0.010).min(1.6)`) and logistic load damping `eco_load` (`clamp(ratio, 0.50, 1.0)` below `0.44 * max_population`, quadratic `(1.15 * ratio^2).min(4.0)` above).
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
  - Requires active intent (`social_drive > 0.25`) and `stamina > 0.15`.
  - `raw_dmg = dt * (0.55 + social_drive * 0.85) * attack_power * pack_atk * armor_mul`, where `pack_atk = 1 + 0.16 * kin_nearby.min(4) * social` and `armor_mul = clamp(1 - 0.28 * physique - 0.05 * kin_nearby.min(3) * social, 0.45, 1.0)`. Clamps `dmg` to target HP and scales energy recovery by `traits.meat_efficiency()`. Rivals gnaw enemy structures when `social_drive > 0.25`.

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
  - `Bio-Wall` (`hp = 2.6`): static defensive barrier placed behind/flanking the builder (`-22 * fwd`).
  - `Mycelium Farm` (`hp = 1.6`): periodically sprouts `Flora`/`Nectar` (rate `(0.030 + 0.036 * soil_fertility) * food_saturation`), crediting `+0.30` owner fitness per bloom.
  - `Pheromone Hive` (`hp = 1.8`): heals nearby kin within `115.0 px` (`+0.11*dt` HP, `+0.26*dt` Stamina), acts as a clan granary (surplus deposits `0.04*dt` when `satiety > repro_threshold + 0.06`, hungry members draw `0.14*dt` when `satiety < 0.85`), crediting `+0.08*dt` owner fitness.

### 5. Neural Network I/O & Mutation Weights (`sectarii.rs::build_template_nn`)

- **16 Inputs**:
  - `0..1`: closest visible food `(proximity [0..1], normalized angle [-1..1])`
  - `2..3`: closest visible same-faction kin `(proximity, angle)`
  - `4..5`: closest visible rival `(proximity, angle)`
  - `6..8`: internal vitals `hp * 0.5`, `satiety * 0.5`, `stamina * 0.5` (`[0..1]`)
  - `9..10`: normalized speed `(linvel / 40.0).min(1.5)`, closest visible food morph cue (`-1.0` Emerald `Flora`, `+1.0` Violet `SporeB`, `0.0` `Nectar`/`Carrion`/none)
  - `11`: `reward_signal = clamp((cur_vital - prev_vital) * 20.0 + coop_bonus, -1, 1)` (feeds Hebbian neuromodulation)
  - `12..13`: nearest allied structure `(proximity, angle)`
  - `14`: local pack balance `clamp((kin_nearby - rival_nearby) / 4.0, -1, 1)` (`PACK_RADIUS = 115.0`)
  - `15`: local Perlin soil fertility (`fertility * 2.0 - 1.0`)
- **5 Outputs (`[-2, 2]`)**:
  - `0`: forward thrust (`thrust * 3.8 * thrust_multiplier`)
  - `1`: steering torque (`steer * 4.0`)
  - `2`: `social_drive` (`< -0.15` shares/repairs with kin, `> 0.25` attacks rivals/enemy structures)
  - `3`: `ability_trigger` (`> 0.45` triggers faction `WeaponKind` special attack)
  - `4`: `build_trigger` (`> 0.55` builds faction `StructureKind`)
- **Topology**: `16 -> 5` (`size_free = (0, 0)`), `recurrence = true`, initial link prob `0.65`, allowed activations `[HyperbolicTangent, SigmoidBipolar, SELU, Identity, Sinusoid]`, and mutation weights `[180, 24, 10, 14, 4, 2, 2, 10, 18, 12, 3, 8, 6]` (documented in [`rusty_neat/README.md`](../rusty_neat/README.md)).
