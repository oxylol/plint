//! The schedule: which fetches are due, given start times and now.
use travvault_collect::calendar::{parse_calendar, parse_game_id};
use travvault_collect::schedule::*;
use travvault_collect::timeutil::{atg_to_epoch, parse_utc_stamp};

fn t(s: &str) -> i64 {
    parse_utc_stamp(s).unwrap()
}

/// Run the schedule second by second from `from` to `to`, fetching whenever due (the fetch takes no time and the
/// body's status is `status_at(now)`). Returns the fetch times.
fn simulate(class: Class, start: i64, from: i64, to: i64, status_at: impl Fn(i64) -> Option<&'static str>) -> Vec<i64> {
    let mut last = None;
    let mut status = None;
    let mut out = Vec::new();
    for now in from..to {
        if snapshot_due(class, start, now, last, status) {
            out.push(now);
            last = Some(now);
            status = status_at(now);
        }
    }
    out
}

#[test]
fn zones_before_the_start() {
    assert_eq!(before_interval(13 * 3600), 3 * 3600);
    assert_eq!(before_interval(5 * 3600), 3600);
    assert_eq!(before_interval(30 * 60), 300);
    assert_eq!(before_interval(15 * 60), 60);
    assert_eq!(before_interval(60), 60);
}

#[test]
fn last_15_minutes_give_one_fetch_per_minute() {
    let start = t("2026-12-19T14:00:00Z");
    let f = simulate(Class::Primary, start, start - 3 * 3600, start, |_| Some("bettable"));
    let last15: Vec<i64> = f.iter().copied().filter(|&x| x >= start - 900).collect();
    assert!(last15.len() >= 15 && last15.len() <= 16, "{} fetches in the last 15 min", last15.len());
    for w in last15.windows(2) {
        assert_eq!(w[1] - w[0], 60, "gap in the last 15 min");
    }
    // the hour before: every 5 minutes
    let hour: Vec<i64> = f.iter().copied().filter(|&x| x >= start - 3600 && x < start - 900).collect();
    assert!((9..=10).contains(&hour.len()), "{} fetches between T-60 and T-15", hour.len());
    // before that: hourly
    let early: Vec<i64> = f.iter().copied().filter(|&x| x < start - 3600).collect();
    assert!((2..=3).contains(&early.len()), "{} fetches between T-3h and T-60", early.len());
}

#[test]
fn first_sight_is_always_due() {
    let start = t("2026-12-20T14:00:00Z");
    assert!(snapshot_due(Class::Primary, start, start - 40 * 3600, None, None));
    assert!(snapshot_due(Class::Round, start, start - 40 * 3600, None, None));
    assert!(!snapshot_due(Class::Primary, start, start - 40 * 3600, Some(start - 40 * 3600 - 60), None));
}

#[test]
fn race_goes_on_every_minute_until_final() {
    let start = t("2026-12-19T14:00:00Z");
    // the figures turn final 7 minutes after the start
    let f = simulate(Class::Primary, start, start - 60, start + 3600, |now| {
        if now >= start + 420 { Some("results") } else { Some("ongoing") }
    });
    let after: Vec<i64> = f.iter().copied().filter(|&x| x >= start).collect();
    assert_eq!(after.len(), 8, "minute fetches after the start until results: {after:?}");
    assert!(*after.last().unwrap() == start + 420);
}

#[test]
fn race_never_final_slows_down_then_stops() {
    let start = t("2026-12-19T14:00:00Z");
    let f = simulate(Class::Primary, start, start, start + 4 * 3600, |_| Some("ongoing"));
    let minute = f.iter().filter(|&&x| x < start + 1800).count();
    let slow = f.iter().filter(|&&x| x >= start + 1800).count();
    assert_eq!(minute, 30);
    assert!((15..=16).contains(&slow), "{slow} ten-minute fetches between +30 min and +3 h");
    assert!(*f.last().unwrap() < start + 3 * 3600);
}

#[test]
fn round_keys_on_its_first_leg_and_runs_ten_minutes_past_the_close() {
    let cal = br#"{"date":"2026-12-19","tracks":[
        {"id":18,"name":"Halmstad","sport":"trot","countryCode":"SE","races":[
          {"id":"2026-12-19_18_5","startTime":"2026-12-19T15:00:00","status":"upcoming"},
          {"id":"2026-12-19_18_6","startTime":"2026-12-19T15:22:00","status":"upcoming"}]},
        {"id":97,"name":"Gulfstream Park","sport":"gallop","countryCode":"US","races":[
          {"id":"2026-12-19_97_8","startTime":"2026-12-19T21:48:00","status":"upcoming"}]}],
      "games":{"V75":[{"id":"V75_2026-12-19_18_5","startTime":"2026-12-19T15:00:00","status":"bettable"}],
               "V4":[{"id":"V4_2026-12-19_97_8","startTime":"2026-12-19T21:48:00","status":"bettable"}],
               "komb":[{"id":"komb_2026-12-19_18_5","startTime":"2026-12-19T15:00:00","status":"bettable"}],
               "vp":[{"id":"vp_2026-12-19_18_5","startTime":"2026-12-19T15:00:00","status":"bettable"}],
               "tvilling":[{"id":"tvilling_2026-12-19_18_5","startTime":"2026-12-19T15:00:00","status":"bettable"}]}}"#;
    let c = parse_calendar(cal).unwrap();
    assert_eq!(c.races.len(), 2, "gallop races are left out");
    let rounds: Vec<_> = c.rounds().collect();
    assert_eq!(rounds.len(), 1, "the gallop V4 is left out");
    let v75 = rounds[0];
    // Stockholm 15:00 in December is 14:00 UTC: the round's start is its first leg's
    assert_eq!(v75.start, Some(t("2026-12-19T14:00:00Z")));
    assert_eq!(v75.race_id, "2026-12-19_18_5");
    let start = v75.start.unwrap();
    let f = simulate(Class::Round, start, start - 1800, start + 3 * 3600, |now| {
        if now >= start + 2 * 3600 { Some("results") } else if now >= start { Some("ongoing") } else { Some("bettable") }
    });
    let minute: Vec<i64> = f.iter().copied().filter(|&x| x >= start - 900 && x < start + 600).collect();
    assert_eq!(minute.len(), 25, "one a minute from T-15 to the close + 10 min");
    let slow = f.iter().filter(|&&x| x >= start + 600).count();
    assert!((7..=8).contains(&slow), "{slow} quarter-hour fetches until results");
    // per-race games: komb is the primary, tvilling a secondary, vp not fetched (covered)
    let pr = c.per_race();
    let types: Vec<&str> = pr["2026-12-19_18_5"].iter().map(|g| g.typ.as_str()).collect();
    let (p, s) = choose_games(&types);
    assert_eq!(p, Some("komb"));
    assert_eq!(s, vec!["tvilling"]);
    assert_eq!(sweep_games(&types), vec!["komb", "tvilling"]);
    assert_eq!(choose_games(&["vinnare", "plats", "vp"]).0, Some("vp"));
    assert_eq!(sweep_games(&["vinnare", "plats"]), vec!["vinnare", "plats"]);
}

#[test]
fn secondary_is_looked_at_twice() {
    let start = t("2026-12-19T14:00:00Z");
    let f = simulate(Class::Secondary, start, start - 3600, start + 600, |_| None);
    assert_eq!(f, vec![start - 900, start - 180]);
}

#[test]
fn comments_three_times_and_never_after_the_start() {
    let start = t("2026-12-19T14:00:00Z");
    let mut last = None;
    let mut n = vec![];
    for now in (start - 30 * 3600)..(start + 600) {
        if comments_due(start, now, last) {
            n.push(start - now);
            last = Some(now);
        }
    }
    assert_eq!(n, vec![30 * 3600, 3600, 600]);
}

#[test]
fn sweep_waits_for_the_night_and_retries_hourly() {
    let start = t("2026-12-19T14:00:00Z");
    let night = t("2026-12-19T22:30:00Z"); // 23:30 Stockholm
    assert!(!sweep_due(start, night, night - 60, None, false));
    assert!(sweep_due(start, night, night, None, false));
    assert!(!sweep_due(start, night, night + 1800, Some(night), false));
    assert!(sweep_due(start, night, night + 3600, Some(night), false));
    assert!(!sweep_due(start, night, night + 3600, Some(night), true));
    assert!(!sweep_due(start, night, start + 3 * 86400 + 1, None, false));
    // a race at 23:50 local: an hour after its start
    let late = t("2026-12-19T22:50:00Z");
    assert!(!sweep_due(late, night, late + 1800, None, false));
    assert!(sweep_due(late, night, late + 3600, None, false));
}

#[test]
fn calendars() {
    assert_eq!(cal_interval(0, 12, false), Some(600));
    assert_eq!(cal_interval(0, 3, false), Some(1800));
    assert_eq!(cal_interval(1, 12, false), Some(3600));
    assert_eq!(cal_interval(-1, 12, true), Some(3 * 3600));
    assert_eq!(cal_interval(-1, 12, false), None);
    assert_eq!(cal_interval(2, 12, true), None);
}

#[test]
fn atg_times_are_stockholm_wall_clock_across_the_clock_changes() {
    assert_eq!(atg_to_epoch("2026-12-19T15:00:00"), Some(t("2026-12-19T14:00:00Z")));
    assert_eq!(atg_to_epoch("2026-07-01T15:00:00"), Some(t("2026-07-01T13:00:00Z")));
    // October: 02:30 happens twice; the first (summer time) is taken
    assert_eq!(atg_to_epoch("2026-10-25T02:30:00"), Some(t("2026-10-25T00:30:00Z")));
    // March: 02:30 does not exist; read as 03:30 summer time
    assert_eq!(atg_to_epoch("2026-03-29T02:30:00"), Some(t("2026-03-29T01:30:00Z")));
    // with a zone it is taken as given
    assert_eq!(atg_to_epoch("2026-12-19T15:00:00Z"), Some(t("2026-12-19T15:00:00Z")));
    // actual start times carry seconds
    assert_eq!(atg_to_epoch("2026-12-19T13:31:03"), Some(t("2026-12-19T12:31:03Z")));
    assert_eq!(atg_to_epoch("not a time"), None);
}

#[test]
fn game_ids() {
    assert_eq!(parse_game_id("V75_2026-12-19_18_5"), Some(("V75".into(), "2026-12-19_18_5".into(), 18)));
    assert_eq!(parse_game_id("komb_2026-12-19_54_10"), Some(("komb".into(), "2026-12-19_54_10".into(), 54)));
    assert_eq!(parse_game_id("GS75_2026-12-19_5_3"), Some(("GS75".into(), "2026-12-19_5_3".into(), 5)));
    assert_eq!(parse_game_id("weird"), None);
    assert_eq!(parse_game_id("V75_2026-12-19_x_5"), None);
}
