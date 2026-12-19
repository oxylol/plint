//! Reading ATG's documents for what the schedule needs. Never trusts the shape: anything missing is skipped,
//! and the body itself is saved whatever happens here.

use crate::schedule::PER_RACE;
use crate::timeutil::atg_to_epoch;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone)]
pub struct CalRace {
    pub id: String,
    pub start: Option<i64>,
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct CalGame {
    pub id: String,
    pub typ: String,
    /// For a per-race game the race it belongs to; for a round its first leg.
    pub race_id: String,
    pub start: Option<i64>,
    pub status: String,
}

#[derive(Debug, Clone, Default)]
pub struct Cal {
    pub date: String,
    /// Trot races only.
    pub races: Vec<CalRace>,
    /// Games on trot tracks only.
    pub games: Vec<CalGame>,
}

impl Cal {
    pub fn per_race(&self) -> BTreeMap<&str, Vec<&CalGame>> {
        let mut m: BTreeMap<&str, Vec<&CalGame>> = BTreeMap::new();
        for g in &self.games {
            if PER_RACE.contains(&g.typ.as_str()) {
                m.entry(g.race_id.as_str()).or_default().push(g);
            }
        }
        m
    }
    pub fn rounds(&self) -> impl Iterator<Item = &CalGame> {
        self.games.iter().filter(|g| !PER_RACE.contains(&g.typ.as_str()))
    }
}

/// `V75_2026-12-19_18_5` -> ("V75", "2026-12-19_18_5", track 18).
pub fn parse_game_id(id: &str) -> Option<(String, String, i64)> {
    let parts: Vec<&str> = id.split('_').collect();
    let di = parts.iter().position(|p| p.len() == 10 && p.as_bytes().get(4) == Some(&b'-'))?;
    if di == 0 || parts.len() < di + 3 {
        return None;
    }
    let typ = parts[..di].join("_");
    let track: i64 = parts[di + 1].parse().ok()?;
    let _race: i64 = parts[di + 2].parse().ok()?;
    Some((typ, parts[di..di + 3].join("_"), track))
}

pub fn parse_calendar(body: &[u8]) -> Option<Cal> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let date = v.get("date").and_then(|d| d.as_str()).unwrap_or("").to_string();
    let mut trot: HashSet<i64> = HashSet::new();
    let mut races = Vec::new();
    for t in v.get("tracks").and_then(|t| t.as_array()).into_iter().flatten() {
        if t.get("sport").and_then(|s| s.as_str()) != Some("trot") {
            continue;
        }
        let Some(tid) = t.get("id").and_then(|i| i.as_i64()) else { continue };
        trot.insert(tid);
        for r in t.get("races").and_then(|r| r.as_array()).into_iter().flatten() {
            let Some(id) = r.get("id").and_then(|i| i.as_str()) else { continue };
            races.push(CalRace {
                id: id.to_string(),
                start: r.get("startTime").and_then(|s| s.as_str()).and_then(atg_to_epoch),
                status: r.get("status").and_then(|s| s.as_str()).unwrap_or("").to_string(),
            });
        }
    }
    let mut games = Vec::new();
    if let Some(gm) = v.get("games").and_then(|g| g.as_object()) {
        for (_typ, list) in gm {
            for g in list.as_array().into_iter().flatten() {
                let Some(id) = g.get("id").and_then(|i| i.as_str()) else { continue };
                let Some((typ, race_id, track)) = parse_game_id(id) else { continue };
                if !trot.contains(&track) {
                    continue;
                }
                games.push(CalGame {
                    id: id.to_string(),
                    typ,
                    race_id,
                    start: g.get("startTime").and_then(|s| s.as_str()).and_then(atg_to_epoch),
                    status: g.get("status").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                });
            }
        }
    }
    Some(Cal { date, races, games })
}

/// What a game or race document says that the schedule uses.
#[derive(Debug, Default, Clone)]
pub struct DocInfo {
    pub status: Option<String>,
    /// The earliest start time among its races (a round: its first leg).
    pub start: Option<i64>,
    /// race id -> runners (start number, horse id)
    pub runners: Vec<(String, Vec<(u32, Option<i64>)>)>,
}

fn starts_of(race: &Value) -> Vec<(u32, Option<i64>)> {
    race.get("starts")
        .and_then(|s| s.as_array())
        .into_iter()
        .flatten()
        .filter_map(|s| {
            let n = s.get("number").and_then(|n| n.as_u64())? as u32;
            let h = s.get("horse").and_then(|h| h.get("id")).and_then(|i| i.as_i64());
            Some((n, h))
        })
        .collect()
}

pub fn parse_doc(body: &[u8]) -> Option<DocInfo> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let mut info = DocInfo { status: v.get("status").and_then(|s| s.as_str()).map(String::from), ..Default::default() };
    if let Some(races) = v.get("races").and_then(|r| r.as_array()) {
        for r in races {
            if let Some(t) = r.get("startTime").and_then(|s| s.as_str()).and_then(atg_to_epoch) {
                info.start = Some(info.start.map_or(t, |s: i64| s.min(t)));
            }
            if let Some(id) = r.get("id").and_then(|i| i.as_str()) {
                info.runners.push((id.to_string(), starts_of(r)));
            }
        }
    } else if v.get("starts").is_some() {
        // a race document
        info.start = v.get("startTime").and_then(|s| s.as_str()).and_then(atg_to_epoch);
        if let Some(id) = v.get("id").and_then(|i| i.as_str()) {
            info.runners.push((id.to_string(), starts_of(&v)));
        }
    }
    Some(info)
}
