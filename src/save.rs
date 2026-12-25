use std::{fs, path::PathBuf};

use bevy::prelude::*;
use rusty_neat::NN;
use serde::{Deserialize, Serialize};

use crate::{SimParams, faction::Traits, sectarii::Neat};

#[derive(Clone, Serialize, Deserialize)]
pub struct SavedFaction {
    pub name: String,
    pub origin_species: usize,
    pub color: [u8; 3],
    pub best_fitness: f32,
    pub total_pop: usize,
    pub champions: Vec<NN>,
    #[serde(default)]
    pub champion_traits: Vec<Traits>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SavedEcosystem {
    pub name: String,
    pub params: SimParams,
    pub factions: Vec<SavedFaction>,
}

#[derive(Resource, Clone)]
pub enum LaunchConfig {
    Fresh {
        seed_factions: Vec<SavedFaction>,
        only_seeded: bool,
    },
    LoadedEcosystem(SavedEcosystem),
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self::Fresh {
            seed_factions: Vec::new(),
            only_seeded: false,
        }
    }
}

#[derive(Resource, Default)]
pub struct SaveVault {
    pub ecosystems: Vec<(String, PathBuf, SavedEcosystem)>,
    pub factions: Vec<(String, PathBuf, SavedFaction)>,
    pub status_msg: String,
}

impl SaveVault {
    pub fn scan() -> Self {
        let mut vault = Self::default();
        vault.refresh();
        vault
    }

    pub fn refresh(&mut self) {
        self.ecosystems.clear();
        self.factions.clear();

        let _ = fs::create_dir_all("saves/ecosystems");
        let _ = fs::create_dir_all("saves/factions");

        if let Ok(entries) = fs::read_dir("saves/ecosystems") {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("toml")
                    && let Ok(raw) = fs::read_to_string(&path)
                    && let Ok(eco) = toml::from_str::<SavedEcosystem>(&raw)
                {
                    let label = eco.name.clone();
                    self.ecosystems.push((label, path, eco));
                }
            }
        }
        self.ecosystems.sort_by(|a, b| a.0.cmp(&b.0));

        if let Ok(entries) = fs::read_dir("saves/factions") {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("toml")
                    && let Ok(raw) = fs::read_to_string(&path)
                    && let Ok(fac) = toml::from_str::<SavedFaction>(&raw)
                {
                    let label = fac.name.clone();
                    self.factions.push((label, path, fac));
                }
            }
        }
        self.factions.sort_by(|a, b| a.0.cmp(&b.0));
    }
}

fn sanitize_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "unnamed".to_string()
    } else {
        clean
    }
}

pub fn build_saved_faction(
    species_id: usize,
    name: String,
    color: [u8; 3],
    neat: &Neat,
    trait_map: &std::collections::HashMap<usize, Traits>,
    top_n: usize,
) -> Option<SavedFaction> {
    let mut members: Vec<(usize, &NN)> = neat
        .0
        .agents
        .iter()
        .filter(|(_, a)| a.species == species_id)
        .map(|(&k, a)| (k, a))
        .collect();
    if members.is_empty() {
        return None;
    }
    members.sort_by(|a, b| {
        b.1.fitness
            .partial_cmp(&a.1.fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let best_fitness = members[0].1.fitness;
    let total_pop = members.len();
    let mut champion_traits = Vec::with_capacity(top_n.max(1));
    let champions: Vec<NN> = members
        .into_iter()
        .take(top_n.max(1))
        .map(|(k, a)| {
            if let Some(&tr) = trait_map.get(&k) {
                champion_traits.push(tr);
            } else {
                champion_traits.push(Traits::default());
            }
            let mut c = a.clone();
            c.reset_state();
            c
        })
        .collect();

    Some(SavedFaction {
        name,
        origin_species: species_id,
        color,
        best_fitness,
        total_pop,
        champions,
        champion_traits,
    })
}

pub fn save_faction_to_disk(
    faction: &SavedFaction,
    vault: &mut SaveVault,
) -> Result<PathBuf, String> {
    let _ = fs::create_dir_all("saves/factions");
    let fname = format!("{}.toml", sanitize_filename(&faction.name));
    let path = PathBuf::from("saves/factions").join(fname);
    let data = toml::to_string(faction).map_err(|e| e.to_string())?;
    fs::write(&path, data).map_err(|e| e.to_string())?;
    vault.refresh();
    vault.status_msg = format!("Saved faction '{}'", faction.name);
    Ok(path)
}

pub fn save_ecosystem_to_disk(
    name: &str,
    params: &SimParams,
    neat: &Neat,
    trait_map: &std::collections::HashMap<usize, Traits>,
    colors: &std::collections::HashMap<usize, [u8; 3]>,
    fallback_color: fn(usize) -> [u8; 3],
    vault: &mut SaveVault,
) -> Result<PathBuf, String> {
    let _ = fs::create_dir_all("saves/ecosystems");
    let mut sids: Vec<usize> = neat.0.species_table.keys().copied().collect();
    sids.sort_unstable();

    let mut factions = Vec::new();
    for sid in sids {
        let col = colors
            .get(&sid)
            .copied()
            .unwrap_or_else(|| fallback_color(sid));
        if let Some(fac) = build_saved_faction(
            sid,
            format!("{}_F{}", name, sid),
            col,
            neat,
            trait_map,
            4,
        ) {
            factions.push(fac);
        }
    }

    let eco = SavedEcosystem {
        name: name.to_string(),
        params: params.clone(),
        factions,
    };
    let fname = format!("{}.toml", sanitize_filename(name));
    let path = PathBuf::from("saves/ecosystems").join(fname);
    let data = toml::to_string(&eco).map_err(|e| e.to_string())?;
    fs::write(&path, data).map_err(|e| e.to_string())?;
    vault.refresh();
    vault.status_msg = format!(
        "Saved ecosystem '{}' ({} factions)",
        name,
        eco.factions.len()
    );
    Ok(path)
}
