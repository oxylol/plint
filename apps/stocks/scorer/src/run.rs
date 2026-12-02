//! History replayed (`backtest.run`) and the figures a book is judged by (`metrics.summarize`).

use crate::engine::{Book, Costs, Order, TopK};
use crate::market::Market;

pub struct Record {
    pub equity: Vec<f64>,
    pub traded: Vec<f64>,
    pub cost: Vec<f64>,
    pub npos: Vec<u32>,
    pub fills: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub t0: usize,
    pub t1: usize,
    pub cost_scale: f64,
    pub extra_bps: f64,
}

impl Window {
    pub fn costs(&self, m: &Market) -> Costs {
        Costs { slip_bps: m.slip_bps + self.extra_bps / self.cost_scale.max(1e-9), impact: m.impact, scale: self.cost_scale }
    }
}

/// The index fund, bought once and held (`rules.Index`).
pub fn run_index(m: &Market, w: &Window) -> Record {
    let costs = w.costs(m);
    let mut book = Book::new(m.start_cash);
    let mut rec = Record::new(w);
    let mut pending: Vec<Order> = Vec::new();
    for t in w.t0..=w.t1 {
        let (u, c) = if t > w.t0 { book.step(m, t, &pending, &costs) } else { (0.0, 0.0) };
        rec.mark(&book, u, c);
        pending.clear();
        if !book.pos.iter().any(|p| p.j == m.index) {
            pending.push(Order { j: m.index, weight: 1.0 });
        }
    }
    rec.fills = book.fills;
    rec
}

impl Record {
    fn new(w: &Window) -> Record {
        let n = w.t1 + 1 - w.t0;
        Record { equity: Vec::with_capacity(n), traded: Vec::with_capacity(n), cost: Vec::with_capacity(n), npos: Vec::with_capacity(n), fills: 0 }
    }
    fn mark(&mut self, book: &Book, usd: f64, cost: f64) {
        self.equity.push(book.equity());
        self.traded.push(usd);
        self.cost.push(cost);
        self.npos.push(book.pos.len() as u32);
    }
}

/// A ranking model (`base.ScoreModel`) under a holding rule: `s` is its [T, N] score table, NaN = no opinion.
pub fn run_topk(m: &Market, s: &[f32], top: &TopK, w: &Window) -> Record {
    assert_eq!(s.len(), m.t * m.n, "score table has the wrong shape");
    let n = m.n;
    let costs = w.costs(m);
    let mut book = Book::new(m.start_cash);
    let mut rec = Record::new(w);
    let mut pending: Vec<Order> = Vec::new();
    // a stock's place as one integer: higher score first, then the lower column (numpy's stable argsort of -s)
    let mut ranked: Vec<u64> = Vec::with_capacity(1200);
    let mut cols: Vec<usize> = Vec::with_capacity(128);
    let mut held: Vec<u64> = Vec::with_capacity(64);
    let mut hist: Vec<u32> = Vec::with_capacity(64);
    let mut places: Vec<(usize, u32)> = Vec::with_capacity(64);
    let skip = if top.core > 0.0 { Some(m.index) } else { None };
    for t in w.t0..=w.t1 {
        let (u, c) = if t > w.t0 { book.step(m, t, &pending, &costs) } else { (0.0, 0.0) };
        rec.mark(&book, u, c);
        // the decision for tomorrow's open
        pending.clear();
        let prev = if t > 0 { Some(m.days[t - 1]) } else { None };
        let empty = !book.pos.iter().any(|p| Some(p.j) != skip);
        if !top.due(m.days[t], prev, empty) {
            continue;
        }
        ranked.clear();
        let row = t * n;
        let (mem, sc, cl) = (&m.member[row..row + n], &s[row..row + n], &m.c[row..row + n]);
        for j in 0..n {
            if mem[j] != 0 && sc[j].is_finite() && cl[j].is_finite() {
                ranked.push(key(sc[j], j));
            }
        }
        if ranked.is_empty() {
            continue;
        }
        // only the best 2k need an order; a holding's place is counted, not sorted for
        let want = (2 * top.k).min(ranked.len());
        if want < ranked.len() {
            ranked.select_nth_unstable(want - 1);
        }
        ranked[..want].sort_unstable();
        cols.clear();
        cols.extend(ranked[..want].iter().map(|&x| (x & 0xFFFF_FFFF) as usize));
        let count = ranked.len();
        // a holding's place = 1 + how many ranked stocks come before it: one pass over the ranked stocks, each
        // binary-searched among the holdings sorted best first
        held.clear();
        for p in book.pos.iter() {
            if mem[p.j] != 0 && cl[p.j].is_finite() && sc[p.j].is_finite() {
                held.push(key(sc[p.j], p.j));
            }
        }
        held.sort_unstable();
        hist.clear();
        hist.resize(held.len() + 1, 0);
        if !held.is_empty() {
            for &c in ranked.iter() {
                hist[held.partition_point(|&h| h < c)] += 1;
            }
        }
        let mut acc = 0u32;
        places.clear();
        for (i, &h) in held.iter().enumerate() {
            acc += hist[i];
            places.push(((h & 0xFFFF_FFFF) as usize, acc));
        }
        let place = |j: usize| -> u32 { places.iter().find(|x| x.0 == j).map_or(0, |x| x.1) };
        let eq = book.equity();
        top.orders(&cols, count, place, &book, eq, skip, &mut pending);
        if top.core > 0.0 {
            let have = book.pos.iter().find(|p| p.j == m.index).map(|p| p.value / eq).unwrap_or(0.0);
            if have == 0.0 || (have - top.core).abs() > 0.25 * top.core {
                pending.push(Order { j: m.index, weight: top.core });
            }
        }
    }
    rec.fills = book.fills;
    rec
}

/// Smaller is better: the score's bits flipped into descending order in the high half, the column below.
#[inline]
fn key(v: f32, j: usize) -> u64 {
    let v = if v == 0.0 { 0.0f32 } else { v }; // -0 and +0 are one score
    let b = v.to_bits();
    let asc = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
    ((!asc as u64) << 32) | j as u64
}

pub const YEAR: f64 = 252.0;

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub days: usize,
    pub ret: f64,
    pub index_ret: f64,
    pub ret_ann: f64,
    pub index_ann: f64,
    pub vs_index_ann: f64,
    pub vol_ann: f64,
    pub sharpe: f64,
    pub max_dd: f64,
    pub ir: f64,
    pub tracking: f64,
    pub turnover: f64,
    pub cost_drag: f64,
    pub costs: f64,
    pub fills: usize,
}

fn annual(e: &[f64]) -> f64 {
    let years = (e.len() as f64 - 1.0) / YEAR;
    if years <= 0.0 || e[0] <= 0.0 || *e.last().unwrap() <= 0.0 {
        return f64::NAN;
    }
    (e.last().unwrap() / e[0]).powf(1.0 / years) - 1.0
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn std(x: &[f64]) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

pub fn summarize(rec: &Record, index_eq: &[f64], cash_ret: Option<&[f64]>) -> Stats {
    let e = &rec.equity;
    let r: Vec<f64> = e.windows(2).map(|w| w[1] / w[0] - 1.0).collect();
    let ri: Vec<f64> = index_eq.windows(2).map(|w| w[1] / w[0] - 1.0).collect();
    let years = ((e.len() as f64 - 1.0) / YEAR).max(1e-9);
    let ex: Vec<f64> = match cash_ret {
        Some(rc) if rc.len() == r.len() => r.iter().zip(rc).map(|(a, b)| a - b).collect(),
        _ => r.clone(),
    };
    let active: Vec<f64> = r.iter().zip(&ri).map(|(a, b)| a.ln_1p() - b.ln_1p()).collect();
    let mean_eq = mean(e);
    let mut peak = f64::MIN;
    let mut dd = 0.0f64;
    for &v in e {
        peak = peak.max(v);
        dd = dd.min(v / peak - 1.0);
    }
    let ok = r.len() > 1;
    let ret_ann = annual(e);
    let index_ann = annual(index_eq);
    Stats {
        days: e.len() - 1,
        ret: e.last().unwrap() / e[0] - 1.0,
        index_ret: index_eq.last().unwrap() / index_eq[0] - 1.0,
        ret_ann,
        index_ann,
        vs_index_ann: ret_ann - index_ann,
        vol_ann: if ok { std(&r) * YEAR.sqrt() } else { f64::NAN },
        sharpe: if ok && std(&ex) > 1e-9 { mean(&ex) / std(&ex) * YEAR.sqrt() } else { f64::NAN },
        max_dd: dd,
        ir: if ok && std(&active) > 1e-9 { mean(&active) / std(&active) * YEAR.sqrt() } else { f64::NAN },
        tracking: if ok { std(&active) * YEAR.sqrt() } else { f64::NAN },
        turnover: rec.traded.iter().sum::<f64>() / mean_eq / years,
        cost_drag: rec.cost.iter().sum::<f64>() / mean_eq / years,
        costs: rec.cost.iter().sum::<f64>(),
        fills: rec.fills,
    }
}

/// Treasury bills' daily return over the window (the Sharpe ratio's floor), as `backtest.score` reads it.
pub fn cash_returns(m: &Market, w: &Window) -> Option<Vec<f64>> {
    if m.cash >= m.n {
        return None;
    }
    let mut eq = vec![1.0f64];
    let mut acc = 1.0f64;
    for t in w.t0 + 1..=w.t1 {
        let r = m.ret[t * m.n + m.cash];
        acc *= 1.0 + if r.is_finite() { r as f64 } else { 0.0 };
        eq.push(acc);
    }
    Some(eq.windows(2).map(|w| w[1] / w[0] - 1.0).collect())
}

/// Daily rank correlation (Spearman, ties averaged) between a score table and what followed, over each
/// day's members with both known (`ledger.table_ic`). NaN on days with fewer than three.
pub fn daily_ic(m: &Market, s: &[f32], r: &[f32], t0: usize, t1: usize) -> Vec<f64> {
    let n = m.n;
    let mut out = vec![f64::NAN; t1 + 1 - t0];
    let mut a: Vec<f64> = Vec::with_capacity(1200);
    let mut b: Vec<f64> = Vec::with_capacity(1200);
    for t in t0..=t1 {
        a.clear();
        b.clear();
        for j in 0..n {
            let k = t * n + j;
            if m.member[k] != 0 && s[k].is_finite() && r[k].is_finite() {
                a.push(s[k] as f64);
                b.push(r[k] as f64);
            }
        }
        if a.len() < 3 {
            continue;
        }
        let ra = ranks(&a);
        let rb = ranks(&b);
        out[t - t0] = pearson(&ra, &rb);
    }
    out
}

fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap());
    let mut out = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut k = i;
        while k + 1 < idx.len() && x[idx[k + 1]] == x[idx[i]] {
            k += 1;
        }
        let avg = (i + k) as f64 / 2.0 + 1.0;
        for q in i..=k {
            out[idx[q]] = avg;
        }
        i = k + 1;
    }
    out
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return f64::NAN;
    }
    sab / (saa * sbb).sqrt()
}
