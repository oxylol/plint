//! When each document is due. Pure functions over epoch seconds, so they can be tested without a clock.
//!
//! A race's documents and a round's (keyed on its first leg) are snapshotted:
//!   more than 12 h before the start   every 3 h
//!   1 h .. 12 h before                every hour
//!   15 min .. 1 h before              every 5 min
//!   the last 15 min and after         every minute, until the race's figures are final (per-race game)
//!                                     or 10 min past the first leg's start (round: the pool has closed and the
//!                                     last streck and turnover are in); then a round every 15 min until results.
//! The first sight of a document is always due.

pub const PER_RACE: [&str; 6] = ["vinnare", "plats", "vp", "trio", "tvilling", "komb"];
/// The per-race game whose document is snapshotted on the full schedule, best first. Each of these documents
/// carries the whole card plus the win and place pools (odds, turnover); komb adds the exacta matrix,
/// tvilling the quinella triangle, trio the most played combinations.
pub const PRIMARY_ORDER: [&str; 6] = ["komb", "tvilling", "trio", "vp", "vinnare", "plats"];
/// Combination games looked at twice before the start (T-15 and T-3) when they are not the primary.
pub const SECONDARY: [&str; 3] = ["komb", "tvilling", "trio"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// The race's main per-race game.
    Primary,
    /// A multi-race round (V75, V86, V5, V4, DD, ...), keyed on its first leg.
    Round,
    /// Another combination game of the race.
    Secondary,
    /// A race with no game sold at all: its race document, hourly until the start.
    Card,
}

pub fn is_final(status: Option<&str>) -> bool {
    matches!(status, Some("results") | Some("cancelled") | Some("canceled") | Some("abandoned"))
}

/// Seconds between snapshots before the start, by seconds to the start.
pub fn before_interval(tts: i64) -> i64 {
    if tts > 12 * 3600 {
        3 * 3600
    } else if tts > 3600 {
        3600
    } else if tts > 15 * 60 {
        300
    } else {
        60
    }
}

/// Seconds between snapshots after the start, or None when the live snapshots are over
/// (the night sweep fetches the final documents).
pub fn after_interval(class: Class, since_start: i64, status: Option<&str>) -> Option<i64> {
    match class {
        Class::Primary => {
            if is_final(status) {
                None
            } else if since_start < 30 * 60 {
                Some(60)
            } else if since_start < 3 * 3600 {
                Some(600)
            } else {
                None
            }
        }
        Class::Round => {
            if since_start < 10 * 60 {
                Some(60)
            } else if is_final(status) {
                None
            } else if since_start < 5 * 3600 {
                Some(900)
            } else {
                None
            }
        }
        Class::Card | Class::Secondary => None,
    }
}

/// Is a snapshot of this document due? `last` is the last attempt, `status` the status in the last body.
pub fn snapshot_due(class: Class, start: i64, now: i64, last: Option<i64>, status: Option<&str>) -> bool {
    next_due(class, start, now, last, status).map_or(false, |d| d <= now)
}

/// When the next snapshot is due (may be in the past), or None if none is.
pub fn next_due(class: Class, start: i64, now: i64, last: Option<i64>, status: Option<&str>) -> Option<i64> {
    let tts = start - now;
    match class {
        Class::Secondary => {
            if tts > 15 * 60 || tts <= -60 {
                return None;
            }
            let mark = if tts <= 3 * 60 { start - 3 * 60 } else { start - 15 * 60 };
            match last {
                Some(l) if l >= mark => None,
                _ => Some(mark),
            }
        }
        Class::Card => {
            if tts <= 0 {
                return None;
            }
            Some(last.map_or(0, |l| l + 3600))
        }
        Class::Primary | Class::Round => {
            let iv = if tts > 0 { before_interval(tts) } else { after_interval(class, -tts, status)? };
            Some(last.map_or(0, |l| l + iv))
        }
    }
}

/// ATG's comment line per horse: once when first seen, once in the last hour, once in the last 10 minutes.
/// After the start ATG gives `{}`, so nothing is due then.
pub fn comments_due(start: i64, now: i64, last: Option<i64>) -> bool {
    let tts = start - now;
    if tts <= 0 {
        return false;
    }
    match last {
        None => true,
        Some(l) => (tts <= 3600 && l < start - 3600) || (tts <= 600 && l < start - 600),
    }
}

/// The final documents (results, payouts): from 23:30 on the race day (or an hour after a late start), then
/// hourly until the body says the figures are final, for three days at most.
pub fn sweep_due(start: i64, night: i64, now: i64, last_attempt: Option<i64>, done: bool) -> bool {
    if done || now < (start + 3600).max(night) || now > start + 3 * 86400 {
        return false;
    }
    last_attempt.map_or(true, |l| now - l >= 3600)
}

/// How often a day's calendar is fetched, by its offset from today (Stockholm) and the local hour.
/// Past days only while their sweep still has work. A calendar never fetched is due once whatever this says.
pub fn cal_interval(offset_days: i64, local_hour: u32, sweep_pending: bool) -> Option<i64> {
    match offset_days {
        0 => Some(if (7..24).contains(&local_hour) { 600 } else { 1800 }),
        1 => Some(3600),
        -3..=-1 if sweep_pending => Some(3 * 3600),
        _ => None,
    }
}

/// Which request goes first: 0 = minute snapshots (last 16 minutes and after the start), 1 = other
/// snapshots and calendars, 2 = comments, 3 = careers, 4 = night sweep.
pub fn snapshot_prio(start: i64, now: i64) -> u8 {
    let tts = start - now;
    if tts <= 16 * 60 && tts > -30 * 60 {
        0
    } else {
        1
    }
}

/// The primary per-race game among those sold for a race, and the secondaries.
pub fn choose_games<'a>(types: &[&'a str]) -> (Option<&'a str>, Vec<&'a str>) {
    let primary = PRIMARY_ORDER.iter().find_map(|p| types.iter().find(|t| *t == p).copied());
    let secondaries = SECONDARY
        .iter()
        .filter_map(|s| types.iter().find(|t| *t == s).copied())
        .filter(|t| Some(*t) != primary)
        .collect();
    (primary, secondaries)
}

/// The per-race games whose final documents the sweep fetches: the combination games sold (each carries the
/// win and place results too), or vp, or vinnare and plats.
pub fn sweep_games<'a>(types: &[&'a str]) -> Vec<&'a str> {
    let combos: Vec<&str> = SECONDARY.iter().filter_map(|s| types.iter().find(|t| *t == s).copied()).collect();
    if !combos.is_empty() {
        return combos;
    }
    if let Some(vp) = types.iter().find(|t| **t == "vp") {
        return vec![vp];
    }
    types.iter().filter(|t| **t == "vinnare" || **t == "plats").copied().collect()
}
