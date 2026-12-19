//! The cap and the back-off.
use travvault_collect::limiter::*;

#[test]
fn cap_holds_in_every_minute_and_is_spread_evenly() {
    for cap in [6u32, 30, 45] {
        let mut l = Limiter::new(cap);
        let mut starts = Vec::new();
        let mut now = 1000.0f64;
        // a caller that always has work and polls every 10 ms for ten minutes
        while now < 1600.0 {
            if now >= l.ready_at() {
                l.on_start(now);
                starts.push(now);
                l.on_result(now + 0.2, 200);
            }
            now += 0.01;
        }
        for &s in &starts {
            let in_window = starts.iter().filter(|&&x| x > s - 60.0 && x <= s).count();
            assert!(in_window as u32 <= cap, "cap {cap}: {in_window} starts in the minute ending at {s}");
        }
        assert!(starts.len() as f64 >= 0.98 * 10.0 * cap as f64, "cap {cap}: only {} starts in 10 min", starts.len());
        let spacing = 60.0 / cap as f64;
        for w in starts.windows(2) {
            assert!(w[1] - w[0] >= spacing - 1e-6, "cap {cap}: two starts {}s apart", w[1] - w[0]);
        }
    }
}

#[test]
fn refusals_back_off_exponentially_then_stop_for_30_minutes() {
    let mut l = Limiter::new(30);
    let mut now = 0.0;
    let mut waits = Vec::new();
    for _ in 0..4 {
        l.on_start(now);
        match l.on_result(now, 429) {
            Some(Event::Backoff(s)) => waits.push(s),
            e => panic!("expected a back-off, got {e:?}"),
        }
        now = l.ready_at();
    }
    assert_eq!(waits, vec![10, 20, 40, 80]);
    l.on_start(now);
    assert_eq!(l.on_result(now, 403), Some(Event::Stopped));
    assert!(l.is_stopped(now + 1799.0));
    assert!(!l.is_stopped(now + 1800.0));
    assert!(l.ready_at() >= now + 1800.0);
    assert_eq!(l.stops, 1);
    // after the stop the count starts again
    let now = now + 1800.0;
    assert_eq!(l.on_result(now, 503), Some(Event::Backoff(10)));
}

#[test]
fn a_success_resets_the_count() {
    let mut l = Limiter::new(30);
    for _ in 0..4 {
        l.on_result(0.0, 500);
    }
    assert_eq!(l.on_result(0.0, 200), None);
    assert_eq!(l.on_result(0.0, 500), Some(Event::Backoff(10)));
}

#[test]
fn not_found_is_not_a_refusal() {
    let mut l = Limiter::new(30);
    for _ in 0..20 {
        assert_eq!(l.on_result(0.0, 404), None);
    }
    assert_eq!(l.ready_at(), 0.0);
}

#[test]
fn no_answer_backs_off_but_never_stops() {
    let mut l = Limiter::new(30);
    let mut last = 0;
    for _ in 0..20 {
        match l.on_result(0.0, 0) {
            Some(Event::Backoff(s)) => last = s,
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(last, 120);
    assert!(!l.is_stopped(1.0));
}

#[test]
fn statuses() {
    assert_eq!(classify(200), Outcome::Ok);
    assert_eq!(classify(429), Outcome::Refused);
    assert_eq!(classify(403), Outcome::Refused);
    assert_eq!(classify(502), Outcome::Refused);
    assert_eq!(classify(404), Outcome::Other);
    assert_eq!(classify(0), Outcome::NetErr);
}
