//! The day trader's book (`stocks/intraday`, Filip 2026-12-03): it decides at the close of each 5-minute bar, its
//! orders fill at the next bar's open, and whatever it holds is sold at the session's last close, so it is all
//! cash overnight. Long only; a book holds dollars, not shares, as the lab's does.
//!
//! Costs on every dollar traded: half the quoted spread (by stock and day, times a time-of-day factor, both
//! measured from SIP quotes by `stocks/intraday/costs.py`), the lab's slip, and its square-root push.
//!
//! The yardstick is the index held through the session only: bought at the first bar's open, sold at the last
//! bar's close, every day, at no cost (Filip's choice: a day trader is not in the market overnight).
//!
//! Scores are per-bar ranks in u8 (0..=250 best, 255 none), made by `stocks/intraday/signals.py`; a version is
//! either one table or a weighted blend of the signal tables the market was built with.

use std::io;
use std::path::Path;

use crate::market::{json_num, json_syms, read_npy};
use crate::run::{summarize, Record, Stats};

pub const NONE: u8 = 255;
/// A buy smaller than this share of a full position is not made.
pub const DUST: f64 = 0.05;
const NEUTRAL: f32 = 125.0;

pub struct IMarket {
    pub d: usize,
    pub b: usize,
    pub n: usize,
    pub days: Vec<i32>,
    pub o: Vec<f32>,      // [d, b, n]
    pub c: Vec<f32>,      // [d, b, n]
    pub member: Vec<u8>,  // [d, n]
    pub half: Vec<f32>,   // [d, n] half-spread in bps at the day's middle, from what was known the evening before
    pub tod: Vec<f32>,    // [b] the half-spread's factor by time of day
    pub adv: Vec<f32>,    // [d, n] dollars traded a day (20-day mean, known the evening before)
    pub sig: Vec<f32>,    // [d, n] daily volatility (known the evening before)
    pub spy_o: Vec<f32>,  // [d, b]
    pub spy_c: Vec<f32>,  // [d, b]
    pub syms: Vec<String>,
    pub slip_bps: f64,
    pub impact: f64,
    pub start_cash: f64,
}

impl IMarket {
    pub fn load(dir: &Path) -> io::Result<IMarket> {
        let meta = std::fs::read_to_string(dir.join("meta.json"))?;
        let rd = |name: &str| read_npy(&dir.join(format!("{name}.npy")));
        let o = rd("o")?;
        let (d, b, n) = (o.shape[0], o.shape[1], o.shape[2]);
        let m = IMarket {
            d,
            b,
            n,
            days: rd("days")?.i32(),
            o: o.f32(),
            c: rd("c")?.f32(),
            member: rd("member")?.u8(),
            half: rd("half")?.f32(),
            tod: rd("tod")?.f32(),
            adv: rd("adv")?.f32(),
            sig: rd("sig")?.f32(),
            spy_o: rd("spy_o")?.f32(),
            spy_c: rd("spy_c")?.f32(),
            syms: json_syms(&meta),
            slip_bps: json_num(&meta, "slip_bps").unwrap_or(1.0),
            impact: json_num(&meta, "impact").unwrap_or(1.0),
            start_cash: json_num(&meta, "start_cash").unwrap_or(10_000.0),
        };
        assert_eq!(m.c.len(), d * b * n);
        assert_eq!(m.member.len(), d * n);
        assert_eq!(m.half.len(), d * n);
        assert_eq!(m.tod.len(), b);
        assert_eq!(m.spy_c.len(), d * b);
        assert_eq!(m.days.len(), d);
        assert_eq!(m.syms.len(), n, "meta.json symbols do not match the arrays");
        Ok(m)
    }

    pub fn row_from(&self, day: i32) -> usize {
        self.days.partition_point(|&x| x < day)
    }
    pub fn row_to(&self, day: i32) -> usize {
        self.days.partition_point(|&x| x <= day).saturating_sub(1)
    }

    #[inline]
    fn at(&self, d: usize, b: usize, j: usize) -> usize {
        (d * self.b + b) * self.n + j
    }

    /// What a dollar traded at bar b's price costs, as a share of it.
    #[inline]
    pub fn rate(&self, d: usize, b: usize, j: usize, usd: f64, scale: f64) -> f64 {
        let h = self.half[d * self.n + j];
        let half = if h.is_finite() && h > 0.0 { h as f64 * self.tod[b] as f64 } else { 20.0 };
        let a = self.adv[d * self.n + j];
        let s = self.sig[d * self.n + j];
        let push = if a.is_finite() && a > 0.0 {
            self.impact * (if s.is_finite() { s as f64 } else { 0.02 }) * (usd.max(0.0) / a as f64).sqrt()
        } else {
            0.0
        };
        scale * ((half + self.slip_bps) / 1e4 + push)
    }
}

/// The holding rule.
#[derive(Clone, Debug)]
pub struct IRule {
    pub k: usize,              // names held at most, each bought at 1/k of the book
    pub hold_frac: f64,        // a holding is kept while it ranks in the top hold_frac of the bar's universe
    pub max_new: usize,        // buys per bar at most
    pub max_hold: Option<u32>, // bars a holding is kept at most, unless it is still in the top k
    pub first: usize,          // the first bar whose close may buy (0: 9:35)
    pub last_new: usize,       // the last bar whose close may buy
    pub cost_scale: f64,
}

/// Where a bar's scores come from.
pub enum Src<'a> {
    Table(&'a [u8]),
    Blend(&'a [Vec<u8>], &'a [f32]),
}

impl Src<'_> {
    #[inline]
    fn score(&self, i: usize) -> Option<f32> {
        match self {
            Src::Table(t) => {
                let v = t[i];
                if v == NONE { None } else { Some(v as f32) }
            }
            Src::Blend(sigs, w) => {
                let mut s = 0.0f32;
                let mut any = false;
                for (k, sig) in sigs.iter().enumerate() {
                    if w[k] == 0.0 {
                        continue;
                    }
                    let v = sig[i];
                    if v == NONE {
                        s += w[k] * NEUTRAL;
                    } else {
                        s += w[k] * v as f32;
                        any = true;
                    }
                }
                if any { Some(s) } else { None }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Pos {
    j: usize,
    value: f64,
    px: f32, // the last price it was marked at
    bars: u32,
}

/// Higher score first, then the lower column: smaller key is better.
#[inline]
fn key(v: f32, j: usize) -> u64 {
    let v = if v == 0.0 { 0.0f32 } else { v };
    let b = v.to_bits();
    let asc = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
    ((!asc as u64) << 32) | j as u64
}

pub struct IRecord {
    pub rec: Record,
    pub days_traded: usize,
    pub bars_held: f64, // mean bars a position was held
}

/// The book over days d0..=d1.
pub fn run(m: &IMarket, src: &Src, rule: &IRule, d0: usize, d1: usize) -> IRecord {
    let mut cash = m.start_cash;
    let mut rec = Record { equity: vec![cash], traded: vec![], cost: vec![], npos: vec![], fills: 0 };
    let mut held: Vec<Pos> = Vec::with_capacity(rule.k + 4);
    let mut keys: Vec<u64> = Vec::with_capacity(m.n);
    let mut rank_of: Vec<u32> = vec![u32::MAX; m.n];
    let mut buys: Vec<usize> = Vec::with_capacity(rule.k);
    let mut sells: Vec<usize> = Vec::with_capacity(rule.k);
    let (mut days_traded, mut closed, mut closed_bars) = (0usize, 0usize, 0u64);
    for d in d0..=d1 {
        let (mut traded, mut cost, mut fills_today) = (0.0f64, 0.0f64, 0usize);
        let mut npos = 0u32;
        for b in 0..m.b {
            // the bar: mark what is held from its last price to this bar's close
            for p in held.iter_mut() {
                let c = m.c[m.at(d, b, p.j)];
                if c.is_finite() && c > 0.0 && p.px > 0.0 {
                    p.value *= c as f64 / p.px as f64;
                    p.px = c;
                }
                p.bars += 1;
            }
            npos = npos.max(held.len() as u32);
            if b + 1 == m.b {
                break; // the last bar: everything is sold at its close, below
            }
            // the decision at this bar's close
            keys.clear();
            for j in 0..m.n {
                rank_of[j] = u32::MAX;
                if m.member[d * m.n + j] == 0 {
                    continue;
                }
                let i = m.at(d, b, j);
                if !m.c[i].is_finite() {
                    continue;
                }
                if let Some(s) = src.score(i) {
                    keys.push(key(s, j));
                }
            }
            keys.sort_unstable();
            for (r, k) in keys.iter().enumerate() {
                rank_of[(k & 0xffff_ffff) as usize] = r as u32;
            }
            let n_c = keys.len();
            let keep_to = ((rule.hold_frac * n_c as f64).ceil() as usize).max(rule.k);
            sells.clear();
            for (pi, p) in held.iter().enumerate() {
                let r = rank_of[p.j];
                if r == u32::MAX {
                    continue; // no score or no price this bar: nothing to decide on
                }
                let r = r as usize;
                let too_long = matches!(rule.max_hold, Some(h) if p.bars >= h) && r >= rule.k;
                if r >= keep_to || too_long {
                    sells.push(pi);
                }
            }
            buys.clear();
            if b >= rule.first && b <= rule.last_new {
                // a sell that could not fill (no trade at that open) may leave more than k held for a while
                let room = rule.k.saturating_sub(held.len() - sells.len());
                for k in keys.iter().take(rule.k) {
                    if buys.len() >= room.min(rule.max_new) {
                        break;
                    }
                    let j = (k & 0xffff_ffff) as usize;
                    if !held.iter().any(|p| p.j == j) {
                        buys.push(j);
                    }
                }
            }
            if sells.is_empty() && buys.is_empty() {
                continue;
            }
            // the fills at the next bar's open: first every holding moves to that open
            let nb = b + 1;
            for p in held.iter_mut() {
                let o = m.o[m.at(d, nb, p.j)];
                if o.is_finite() && o > 0.0 && p.px > 0.0 {
                    p.value *= o as f64 / p.px as f64;
                    p.px = o;
                }
            }
            let equity: f64 = cash + held.iter().map(|p| p.value).sum::<f64>();
            // sells (a stock with no trade at that open waits for the next bar)
            let mut gone = vec![];
            for &pi in &sells {
                let p = &held[pi];
                if !m.o[m.at(d, nb, p.j)].is_finite() {
                    continue;
                }
                let r = m.rate(d, nb, p.j, p.value, rule.cost_scale);
                cash += p.value * (1.0 - r);
                cost += p.value * r;
                traded += p.value;
                fills_today += 1;
                closed += 1;
                closed_bars += p.bars as u64;
                gone.push(pi);
            }
            gone.sort_unstable();
            for &pi in gone.iter().rev() {
                held.remove(pi);
            }
            // buys, each at 1/k of the book, scaled down to the cash there is
            let target = equity / rule.k as f64;
            let ok: Vec<usize> = buys.iter().copied().filter(|&j| {
                let o = m.o[m.at(d, nb, j)];
                o.is_finite() && o > 0.0
            }).collect();
            if !ok.is_empty() && cash > 1e-6 {
                let need: f64 = ok.iter().map(|&j| target * (1.0 + m.rate(d, nb, j, target, rule.cost_scale))).sum();
                let scale = (cash / need).min(1.0);
                for &j in &ok {
                    let spend = target * scale;
                    if spend < DUST * target {
                        continue; // the change left over from a sale is not worth a trade
                    }
                    let r = m.rate(d, nb, j, spend, rule.cost_scale);
                    let usd = spend / (1.0 + r);
                    cash -= spend;
                    cost += spend - usd;
                    traded += usd;
                    fills_today += 1;
                    held.push(Pos { j, value: usd, px: m.o[m.at(d, nb, j)], bars: 0 });
                }
                if cash < 0.0 && cash > -1e-6 {
                    cash = 0.0;
                }
            }
            // the bar ahead is marked from its open at the top of the loop (px is that open now)
        }
        // the close: everything sold at the last price it traded at today
        let last = m.b - 1;
        for p in held.drain(..) {
            let r = m.rate(d, last, p.j, p.value, rule.cost_scale);
            cash += p.value * (1.0 - r);
            cost += p.value * r;
            traded += p.value;
            fills_today += 1;
            closed += 1;
            closed_bars += p.bars as u64;
        }
        if fills_today > 0 {
            days_traded += 1;
        }
        rec.fills += fills_today;
        rec.traded.push(traded);
        rec.cost.push(cost);
        rec.npos.push(npos);
        rec.equity.push(cash);
    }
    let bars_held = if closed > 0 { closed_bars as f64 / closed as f64 } else { 0.0 };
    IRecord { rec, days_traded, bars_held }
}

/// The index held through the session each day (first open to last close), at no cost.
pub fn run_index(m: &IMarket, d0: usize, d1: usize) -> Vec<f64> {
    let mut e = vec![m.start_cash];
    let mut v = m.start_cash;
    for d in d0..=d1 {
        let o = (0..m.b).map(|b| m.spy_o[d * m.b + b]).find(|x| x.is_finite() && *x > 0.0);
        let c = (0..m.b).rev().map(|b| m.spy_c[d * m.b + b]).find(|x| x.is_finite() && *x > 0.0);
        if let (Some(o), Some(c)) = (o, c) {
            v *= c as f64 / o as f64;
        }
        e.push(v);
    }
    e
}

pub fn score(m: &IMarket, src: &Src, rule: &IRule, d0: usize, d1: usize, index_eq: &[f64]) -> (Stats, IRecord) {
    let r = run(m, src, rule, d0, d1);
    (summarize(&r.rec, index_eq, None), r)
}
