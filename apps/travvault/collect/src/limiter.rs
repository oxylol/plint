//! Politeness toward ATG: a hard cap on request starts per minute, spread evenly, exponential back-off on
//! refusals, and a 30-minute stop after repeated refusals. Time is passed in (epoch seconds as f64) so the
//! rules can be tested without a clock.

pub const REFUSALS_BEFORE_STOP: u32 = 5;
pub const STOP_SECS: f64 = 1800.0;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Outcome {
    Ok,
    /// 403, 429 or 5xx: ATG (or its gate) says no.
    Refused,
    /// No answer at all (DNS, connect, timeout, cut body).
    NetErr,
    /// Anything else (404 and friends): not a refusal, no back-off.
    Other,
}

pub fn classify(status: u16) -> Outcome {
    match status {
        200..=299 => Outcome::Ok,
        0 => Outcome::NetErr,
        403 | 429 => Outcome::Refused,
        500..=599 => Outcome::Refused,
        _ => Outcome::Other,
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Event {
    /// Backing off for this many seconds.
    Backoff(u32),
    /// Repeated refusals: stopped for 30 minutes.
    Stopped,
}

#[derive(Debug, Clone)]
pub struct Limiter {
    pub spacing: f64,
    next_ok: f64,
    pub refusals: u32,
    net_errors: u32,
    pub paused_until: f64,
    pub stops: u32,
}

impl Limiter {
    pub fn new(cap_per_min: u32) -> Self {
        let cap = cap_per_min.max(1) as f64;
        // a hair over 60/cap, so that no 60-second window, however placed, holds more than cap starts
        Limiter { spacing: 60.0 / cap + 0.01, next_ok: 0.0, refusals: 0, net_errors: 0, paused_until: 0.0, stops: 0 }
    }

    /// The earliest moment the next request may start.
    pub fn ready_at(&self) -> f64 {
        self.next_ok.max(self.paused_until)
    }

    pub fn is_stopped(&self, now: f64) -> bool {
        now < self.paused_until
    }

    /// A request starts now (the caller has checked ready_at).
    pub fn on_start(&mut self, now: f64) {
        self.next_ok = self.next_ok.max(now) + self.spacing;
    }

    /// A request ended with this HTTP status (0 = no answer).
    pub fn on_result(&mut self, now: f64, status: u16) -> Option<Event> {
        match classify(status) {
            Outcome::Ok | Outcome::Other => {
                self.refusals = 0;
                self.net_errors = 0;
                None
            }
            Outcome::Refused => {
                self.refusals += 1;
                if self.refusals >= REFUSALS_BEFORE_STOP {
                    self.refusals = 0;
                    self.stops += 1;
                    self.paused_until = now + STOP_SECS;
                    Some(Event::Stopped)
                } else {
                    let wait = 10u32 << (self.refusals - 1); // 10, 20, 40, 80 s
                    self.next_ok = self.next_ok.max(now + wait as f64);
                    Some(Event::Backoff(wait))
                }
            }
            Outcome::NetErr => {
                // the line or ATG's site is down: back off, but no 30-minute stop (a short outage would cost
                // half an hour of minute snapshots)
                self.net_errors += 1;
                let wait = (5u32 << (self.net_errors.min(6) - 1)).min(120); // 5, 10, 20, 40, 80, 120 s
                self.next_ok = self.next_ok.max(now + wait as f64);
                Some(Event::Backoff(wait))
            }
        }
    }
}
