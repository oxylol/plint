//! The lab's paper book, its costs and its holding rule, as in `stocks/book.py` and `stocks/portfolio.py`.
//!
//! Every step follows the Python line by line, in the same order, so the same scores give the same orders
//! and the same equity: the night (overnight return, stale prices, holdings that went quiet), the trades at
//! the open (sells, then buys scaled to the cash there is), the session. A book holds dollars, not shares.

use crate::market::Market;

pub const BAND: f64 = 0.002;
pub const STALE_DAYS: u32 = 10;
pub const COLLAPSE: f64 = -0.30;
const HALF_SPREAD_BPS: [(f64, f64); 6] = [(1e9, 1.0), (2e8, 1.5), (5e7, 2.5), (2e7, 4.0), (5e6, 8.0), (0.0, 20.0)];

/// What a dollar traded at the open costs (`book.Costs`).
#[derive(Clone, Copy, Debug)]
pub struct Costs {
    pub slip_bps: f64,
    pub impact: f64,
    pub scale: f64,
}

impl Costs {
    #[inline]
    pub fn rate(&self, m: &Market, t: usize, j: usize, usd: f64) -> f64 {
        let adv = m.adv[t * m.n + j];
        if !adv.is_finite() || adv <= 0.0 {
            return self.scale * (20.0 + self.slip_bps) / 1e4;
        }
        let a = adv as f64;
        let half = HALF_SPREAD_BPS.iter().find(|(floor, _)| a >= *floor).map(|x| x.1).unwrap_or(20.0);
        let s = m.sig[t * m.n + j];
        let sig = if s.is_finite() { s as f64 } else { 0.02 };
        let push = self.impact * sig * (usd.max(0.0) / a).sqrt();
        self.scale * ((half + self.slip_bps) / 1e4 + push)
    }
}

#[derive(Clone, Debug)]
pub struct Pos {
    pub j: usize,
    pub value: f64,
    pub basis: f64,
    pub days: u32,
    pub stale: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub j: usize,
    pub weight: f64,
}

/// Positions are kept in the order they were opened, as a Python dict keeps them: that order decides which
/// holding is looked at first, and so which orders are made when the rule has to choose.
#[derive(Clone, Debug)]
pub struct Book {
    pub cash: f64,
    pub pos: Vec<Pos>,
    pub traded: f64,
    pub costs: f64,
    pub fills: usize,
}

impl Book {
    pub fn new(cash: f64) -> Self {
        Book { cash, pos: Vec::with_capacity(64), traded: 0.0, costs: 0.0, fills: 0 }
    }

    pub fn equity(&self) -> f64 {
        let s = self.pos.iter().fold(0.0f64, |a, p| a + p.value);
        self.cash + s
    }

    fn find(&self, j: usize) -> Option<usize> {
        self.pos.iter().position(|p| p.j == j)
    }

    /// Day t: the night, the trades at the open, the session. Returns (dollars traded, cost) of the day.
    pub fn step(&mut self, m: &Market, t: usize, orders: &[Order], costs: &Costs) -> (f64, f64) {
        let n = m.n;
        // 1. the night
        let mut i = 0;
        while i < self.pos.len() {
            let j = self.pos[i].j;
            let has_bar = m.c[t * n + j].is_finite() && m.o[t * n + j] > 0.0;
            if !has_bar {
                let p = &mut self.pos[i];
                p.stale += 1;
                p.days += 1;
                if p.stale >= STALE_DAYS {
                    let fall = last_ten_days(m, t, j);
                    let p = self.pos.remove(i);
                    if !(m.gone[j] == 0 && fall.is_finite() && fall <= COLLAPSE) {
                        self.cash += p.value;           // cashed in at its last value; otherwise written off
                    }
                    self.fills += 1;
                    continue;
                }
                i += 1;
                continue;
            }
            let p = &mut self.pos[i];
            p.stale = 0;
            p.days += 1;
            let ovn = m.ovn[t * n + j];
            if ovn.is_finite() {
                p.value *= 1.0 + ovn as f64;
            }
            i += 1;
        }
        // 2. the open
        let eq = self.equity();
        let mut sells: Vec<(usize, f64, f64)> = Vec::new(); // (j, usd, weight)
        let mut buys: Vec<(usize, f64)> = Vec::new();
        for o in orders {
            let j = o.j;
            if !(m.c[t * n + j].is_finite() && m.o[t * n + j] > 0.0) {
                continue;
            }
            let have = self.find(j).map(|k| self.pos[k].value).unwrap_or(0.0);
            let want = o.weight.max(0.0) * eq;
            let delta = want - have;
            if want > 0.0 && have > 0.0 && delta.abs() < BAND * eq {
                continue;
            }
            if delta < 0.0 && have > 0.0 {
                sells.push((j, if want > 0.0 { -delta } else { have }, o.weight));
            } else if delta > 0.0 {
                buys.push((j, delta));
            }
        }
        let (mut day_usd, mut day_cost) = (0.0f64, 0.0f64);
        for (j, usd, weight) in sells {
            let k = match self.find(j) {
                Some(k) => k,
                None => continue,
            };
            let usd = usd.min(self.pos[k].value);
            let cost = usd * costs.rate(m, t, j, usd);
            let p = &mut self.pos[k];
            let part = if p.value > 0.0 { usd / p.value } else { 1.0 };
            let basis_part = p.basis * part;
            self.cash += usd - cost;
            let p = &mut self.pos[k];
            p.value -= usd;
            p.basis -= basis_part;
            if p.value <= 1e-6 || weight <= 0.0 {
                self.pos.remove(k);
            }
            day_usd += usd;
            day_cost += cost;
            self.fills += 1;
        }
        if !buys.is_empty() {
            let need = buys.iter().fold(0.0f64, |a, &(j, usd)| a + usd * (1.0 + costs.rate(m, t, j, usd)));
            let scale = if need > 0.0 { (self.cash.max(0.0) / need).min(1.0) } else { 0.0 };
            for (j, usd) in buys {
                let usd = usd * scale;
                if usd < 1.0 {
                    continue;
                }
                let cost = usd * costs.rate(m, t, j, usd);
                self.cash -= usd + cost;
                match self.find(j) {
                    None => self.pos.push(Pos { j, value: usd, basis: usd + cost, days: 0, stale: 0 }),
                    Some(k) => {
                        let p = &mut self.pos[k];
                        p.value += usd;
                        p.basis += usd + cost;
                    }
                }
                day_usd += usd;
                day_cost += cost;
                self.fills += 1;
            }
        }
        self.traded += day_usd;
        self.costs += day_cost;
        // 3. the session
        for p in self.pos.iter_mut() {
            if p.stale == 0 {
                let r = m.intr[t * n + p.j];
                if r.is_finite() {
                    p.value *= 1.0 + r as f64;
                }
            }
        }
        (day_usd, day_cost)
    }
}

/// What the stock did over its last ten days of trading before it went quiet (NaN if not known).
pub fn last_ten_days(m: &Market, t: usize, j: usize) -> f64 {
    let n = m.n;
    let mut rows: Vec<usize> = Vec::with_capacity(10);
    let mut count = 0usize;
    let mut tt = t as isize;
    while tt >= 0 && rows.len() < 10 {
        let k = tt as usize;
        if m.c[k * n + j].is_finite() {
            rows.push(k);
        }
        tt -= 1;
    }
    // the Python needs at least two rows with a price in the whole history up to t
    let mut tt = t as isize;
    while tt >= 0 && count < 2 {
        if m.c[tt as usize * n + j].is_finite() {
            count += 1;
        }
        tt -= 1;
    }
    if count < 2 {
        return f64::NAN;
    }
    let mut prod: f32 = 1.0;
    for &k in rows.iter().rev() {
        let r = m.ret[k * n + j];
        if r.is_finite() {
            prod *= 1.0 + r;
        }
    }
    (prod - 1.0) as f64
}

/// The holding rule (`portfolio.TopK`), with one addition for the search: `core`, a share of the book held
/// in the index fund, the picks sharing the rest.
#[derive(Clone, Debug)]
pub struct TopK {
    pub k: usize,
    pub hold_frac: f64,
    pub max_new: usize,
    pub every: Every,
    pub max_hold: Option<u32>,
    pub trim_at: f64,
    pub core: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Every {
    Day,
    Week,
    Month,
}

impl Default for TopK {
    fn default() -> Self {
        TopK { k: 40, hold_frac: 0.20, max_new: 8, every: Every::Day, max_hold: None, trim_at: 2.0, core: 0.0 }
    }
}

fn iso_week(day: i32) -> (i32, u32) {
    let (y, mo, d) = (day / 10000, (day / 100 % 100) as u32, (day % 100) as u32);
    // days since 1970-01-01 (civil from days, Howard Hinnant)
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = if yy >= 0 { yy } else { yy - 399 } / 400;
    let yoe = (yy - era * 400) as u32;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era as i64 * 146097 + doe as i64 - 719468;
    let wd = ((days % 7 + 7 + 3) % 7) as i64; // Monday = 0
    // the Thursday of this week decides the ISO year
    let thu = days - wd + 3;
    let (ty, _, _) = civil(thu);
    let jan4 = days_from_civil(ty, 1, 4);
    let wd4 = ((jan4 % 7 + 7 + 3) % 7) as i64;
    let week1_mon = jan4 - wd4;
    (ty, ((days - wd - week1_mon) / 7 + 1) as u32)
}

fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let yy = if m <= 2 { y - 1 } else { y };
    let era = if yy >= 0 { yy } else { yy - 399 } / 400;
    let yoe = (yy - era * 400) as u32;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era as i64 * 146097 + doe as i64 - 719468
}

fn civil(z: i64) -> (i32, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    ((if m <= 2 { y + 1 } else { y }) as i32, m, d)
}

impl TopK {
    pub fn due(&self, day: i32, prev: Option<i32>, empty: bool) -> bool {
        if empty || self.every == Every::Day || prev.is_none() {
            return true;
        }
        let p = prev.unwrap();
        match self.every {
            Every::Month => day / 100 != p / 100,
            Every::Week => iso_week(day) != iso_week(p),
            Every::Day => true,
        }
    }

    /// `top`: the best 2k of today's columns, best first; `n`: how many were ranked today; `rank_of(j)`: a
    /// holding's place (1-based, 0 = not ranked). A holding in the index fund (`core`) is not part of the
    /// ranking: `skip` keeps it out, and the caller orders it.
    pub fn orders(&self, top: &[usize], n: usize, rank_of: impl Fn(usize) -> u32, book: &Book, eq: f64, skip: Option<usize>, out: &mut Vec<Order>) {
        out.clear();
        let hold_rank = (self.k as f64).max((self.hold_frac * n as f64).round_ties_even()) as u32;
        let share = (1.0 - self.core) / self.k as f64;
        let held: Vec<&Pos> = book.pos.iter().filter(|p| Some(p.j) != skip).collect();
        let empty = held.is_empty();
        let mut must: Vec<usize> = Vec::new();
        let mut tired: Vec<(u32, usize)> = Vec::new();
        for p in &held {
            let r = rank_of(p.j);
            if r == 0 {
                must.push(p.j);
            } else if self.max_hold.map_or(false, |mh| p.days + 1 >= mh) && r as usize > self.k {
                tired.push((r, p.j));
            } else if r > hold_rank {
                tired.push((r, p.j));
            }
        }
        tired.sort_by(|a, b| b.0.cmp(&a.0));
        let room = self.max_new.saturating_sub(must.len());
        let mut gone: Vec<usize> = must.clone();
        gone.extend(tired.iter().take(room).map(|x| x.1));
        for &j in &gone {
            out.push(Order { j, weight: 0.0 });
        }
        let mut kept = 0usize;
        for p in &held {
            if gone.contains(&p.j) {
                continue;
            }
            kept += 1;
            let w = if eq > 0.0 { p.value / eq } else { 0.0 };
            if w > self.trim_at * share {
                out.push(Order { j: p.j, weight: share });
            }
        }
        let slots = self.k.saturating_sub(kept);
        let budget = if empty { self.k } else { self.max_new };
        let take = slots.min(budget);
        let mut picked = 0usize;
        for &j in top.iter().take(2 * self.k) {
            if picked >= take {
                break;
            }
            if held.iter().any(|p| p.j == j) {
                continue;
            }
            out.push(Order { j, weight: share });
            picked += 1;
        }
    }
}
