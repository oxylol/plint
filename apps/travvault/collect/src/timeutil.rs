//! ATG's clock. Start times come as Stockholm wall-clock time without a zone ("2026-12-19T13:31:03"),
//! for foreign tracks too. Everything inside the collector is UTC epoch seconds.

use chrono::{DateTime, Duration, LocalResult, NaiveDate, NaiveDateTime, TimeZone, Timelike, Utc};
use chrono_tz::Europe::Stockholm;

/// A start time as ATG writes it, to UTC epoch seconds. Also takes a time with an offset or Z.
/// The hour that happens twice in October gives the first of the two; the hour that does not
/// exist in March is read as the hour after it (the clocks have already jumped).
pub fn atg_to_epoch(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Ok(t) = DateTime::parse_from_rfc3339(s) {
        return Some(t.timestamp());
    }
    let head: String = s.chars().take(19).collect();
    let ndt = NaiveDateTime::parse_from_str(&head, "%Y-%m-%dT%H:%M:%S")
        .or_else(|_| NaiveDateTime::parse_from_str(&head, "%Y-%m-%d %H:%M:%S"))
        .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M"))
        .ok()?;
    local_to_epoch(ndt)
}

pub fn local_to_epoch(ndt: NaiveDateTime) -> Option<i64> {
    match Stockholm.from_local_datetime(&ndt) {
        LocalResult::Single(t) => Some(t.timestamp()),
        LocalResult::Ambiguous(a, _) => Some(a.timestamp()),
        LocalResult::None => Stockholm
            .from_local_datetime(&(ndt + Duration::hours(1)))
            .earliest()
            .map(|t| t.timestamp()),
    }
}

/// The Stockholm calendar date at an instant.
pub fn local_date(epoch: i64) -> NaiveDate {
    Utc.timestamp_opt(epoch, 0).single().unwrap_or_default().with_timezone(&Stockholm).date_naive()
}

pub fn local_hour(epoch: i64) -> u32 {
    Utc.timestamp_opt(epoch, 0).single().unwrap_or_default().with_timezone(&Stockholm).hour()
}

/// hh:mm Stockholm time, for messages.
pub fn local_hm(epoch: i64) -> String {
    Utc.timestamp_opt(epoch, 0).single().unwrap_or_default().with_timezone(&Stockholm).format("%H:%M").to_string()
}

/// Epoch seconds of a Stockholm wall-clock time on a date.
pub fn local_at(date: NaiveDate, h: u32, m: u32) -> i64 {
    local_to_epoch(date.and_hms_opt(h, m, 0).unwrap()).unwrap_or(0)
}

pub fn utc_stamp(epoch: i64) -> String {
    Utc.timestamp_opt(epoch, 0).single().unwrap_or_default().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn parse_utc_stamp(s: &str) -> Option<i64> {
    NaiveDateTime::parse_from_str(s.trim_end_matches('Z'), "%Y-%m-%dT%H:%M:%S").ok().map(|n| n.and_utc().timestamp())
}

pub fn utc_day(epoch: i64) -> String {
    Utc.timestamp_opt(epoch, 0).single().unwrap_or_default().format("%Y-%m-%d").to_string()
}

pub fn now() -> i64 {
    Utc::now().timestamp()
}

pub fn now_f() -> f64 {
    let n = Utc::now();
    n.timestamp() as f64 + n.timestamp_subsec_millis() as f64 / 1000.0
}
