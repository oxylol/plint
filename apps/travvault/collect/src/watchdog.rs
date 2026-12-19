//! The watchdog, run by its own timer, separate from the collector process. One push when nothing has been saved
//! for 30 minutes although a trot race is within its logging window, one push when saving works again. Nothing
//! else, no repeats. It reads only the spool (index lines and the latest saved calendar) and the collector's state
//! file (to say whether ATG's refusals stopped it); its own memory is watchdog.json in the state folder.

use crate::calendar::parse_calendar;
use crate::spool::Spool;
use crate::timeutil::{local_date, local_hm, local_hour, parse_utc_stamp, utc_day};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const QUIET_SECS: i64 = 30 * 60;
/// A race is "within its logging window" for the alarm from an hour before its start (when snapshots come every
/// five minutes or faster) to ten minutes after it.
pub const WINDOW_BEFORE: i64 = 3600;
pub const WINDOW_AFTER: i64 = 600;

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct WatchState {
    pub down: bool,
    #[serde(default)]
    pub since: Option<i64>,
    #[serde(default)]
    pub last_check: Option<i64>,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Fine,
    /// Send the "stopped" push.
    WentDown(String),
    /// Send the "working again" push.
    CameBack(String),
    /// Still down (already said), or quiet outside race windows.
    Quiet(&'static str),
}

pub struct Facts {
    pub now: i64,
    pub last_save: Option<i64>,
    /// Trot race start times from the latest saved calendar of today (Stockholm), if there is one.
    pub starts: Option<Vec<i64>>,
    pub paused_until: Option<f64>,
}

pub fn gather(spool: &Path, state_dir: &Path, now: i64) -> Facts {
    let sp = Spool::new(spool);
    let today_local = local_date(now).format("%Y-%m-%d").to_string();
    let mut last_save = None;
    let mut cal_file: Option<(i64, String)> = None;
    for day in [utc_day(now - 86400), utc_day(now)] {
        for l in sp.read_index(&day) {
            if l.status != 200 {
                continue;
            }
            let Some(t) = parse_utc_stamp(&l.t) else { continue };
            if t > now {
                continue;
            }
            last_save = Some(last_save.map_or(t, |x: i64| x.max(t)));
            if l.kind == "cal" && l.id == today_local {
                if let Some(f) = l.body_file() {
                    if cal_file.as_ref().map_or(true, |(ct, _)| t >= *ct) {
                        cal_file = Some((t, f.to_string()));
                    }
                }
            }
        }
    }
    let starts = cal_file.and_then(|(_, f)| fs::read(spool.join(f)).ok()).and_then(|b| parse_calendar(&b)).map(|c| {
        let mut s: Vec<i64> = c.races.iter().filter_map(|r| r.start).collect();
        s.sort();
        s
    });
    let paused_until = fs::read(state_dir.join("state.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("paused_until").and_then(|p| p.as_f64()));
    Facts { now, last_save, starts, paused_until }
}

/// The rule, apart from the clock and the files.
pub fn decide(f: &Facts, ws: &WatchState) -> Verdict {
    let working = f.last_save.map_or(false, |t| f.now - t <= QUIET_SECS);
    let in_window = match &f.starts {
        Some(s) => s.iter().any(|&st| f.now >= st - WINDOW_BEFORE && f.now <= st + WINDOW_AFTER),
        // no calendar saved today: the collector fetches one at least every half hour, so in racing hours that
        // alone means it is not working
        None => (10..=22).contains(&local_hour(f.now)),
    };
    if ws.down {
        if working {
            let gap_from = ws.since.map(local_hm).unwrap_or_else(|| "?".into());
            return Verdict::CameBack(format!("Saving again since {} (quiet from {}).", local_hm(f.last_save.unwrap()), gap_from));
        }
        return Verdict::Quiet("still down, already said");
    }
    if working {
        return Verdict::Fine;
    }
    if !in_window {
        return Verdict::Quiet("nothing saved, but no trot race in its window");
    }
    let last = f.last_save.map(local_hm).unwrap_or_else(|| "not today".into());
    let next = f
        .starts
        .as_ref()
        .and_then(|s| s.iter().find(|&&st| st + WINDOW_AFTER >= f.now).copied())
        .map(|st| format!(" Next trot race {}.", local_hm(st)))
        .unwrap_or_default();
    let why = match f.paused_until {
        Some(p) if p > f.now as f64 => format!(" ATG refused it repeatedly: it stopped itself until {}.", local_hm(p as i64)),
        _ => String::new(),
    };
    Verdict::WentDown(format!("Nothing saved since {last}.{next}{why} journalctl -u plint-travvault"))
}

pub fn run(spool: &Path, state_dir: &Path, now: i64, dry: bool) -> Result<String, String> {
    let wpath = state_dir.join("watchdog.json");
    let mut ws: WatchState = fs::read(&wpath).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let facts = gather(spool, state_dir, now);
    let verdict = decide(&facts, &ws);
    let out = match &verdict {
        Verdict::WentDown(msg) => {
            let r = if dry { Ok("dry".into()) } else { crate::push::send("Travvault stopped", msg) };
            match r {
                Ok(via) => {
                    ws.down = true;
                    ws.since = facts.last_save.or(Some(now));
                    format!("DOWN, pushed through {via}: {msg}")
                }
                Err(e) => format!("DOWN, push failed (will try again next run): {e}"),
            }
        }
        Verdict::CameBack(msg) => {
            let r = if dry { Ok("dry".into()) } else { crate::push::send("Travvault saving again", msg) };
            match r {
                Ok(via) => {
                    ws.down = false;
                    ws.since = None;
                    format!("BACK, pushed through {via}: {msg}")
                }
                Err(e) => format!("BACK, push failed (will try again next run): {e}"),
            }
        }
        Verdict::Fine => "fine".to_string(),
        Verdict::Quiet(why) => format!("quiet: {why}"),
    };
    ws.last_check = Some(now);
    if !dry {
        let _ = fs::create_dir_all(state_dir);
        let tmp = wpath.with_extension("json.tmp");
        if let Ok(b) = serde_json::to_vec(&ws) {
            if fs::write(&tmp, b).is_ok() {
                let _ = fs::rename(&tmp, &wpath);
            }
        }
    }
    Ok(out)
}
