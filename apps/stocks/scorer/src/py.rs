//! The scorer as a Python module, `stocks_scorer`, for the search (`stocks/search`).
//!
//!     m = stocks_scorer.Market("/search/panel")
//!     t0, t1 = m.window(20190102, 20230630)
//!     m.topk(S, t0, t1, k=40, hold_frac=0.2, max_new=8, every="day", max_hold=None)   -> dict of figures
//!     m.many([S1, S2], [{"s": 0, "t0": t0, "t1": t1, "k": 30}, ...])                  -> list of dicts, in parallel
//!
//! Score tables are float32 [T, N] in the panel's own rows and columns, NaN where a model has no opinion.

use numpy::{IntoPyArray, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::engine::{Every, TopK};
use crate::intraday::{self as iday, IMarket, IRule, Src};
use crate::market::Market;
use crate::run::{cash_returns, daily_ic, run_index, run_topk, summarize, Record, Stats, Window};

#[pyclass(name = "Market", frozen)]
struct PyMarket {
    m: Market,
}

#[derive(Clone, Debug)]
struct Job {
    s: usize,
    top: TopK,
    w: Window,
    equity: bool,
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, k: &str, default: T) -> PyResult<T> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<T>().map_err(Into::into),
        _ => Ok(default),
    }
}

fn every(s: &str) -> PyResult<Every> {
    match s {
        "day" => Ok(Every::Day),
        "week" => Ok(Every::Week),
        "month" => Ok(Every::Month),
        _ => Err(PyValueError::new_err(format!("every must be day, week or month, not {s}"))),
    }
}

fn job_from(d: &Bound<'_, PyDict>) -> PyResult<Job> {
    let max_hold: Option<u32> = match d.get_item("max_hold")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let top = TopK {
        k: get(d, "k", 40usize)?,
        hold_frac: get(d, "hold_frac", 0.20f64)?,
        max_new: get(d, "max_new", 8usize)?,
        every: every(&get(d, "every", "day".to_string())?)?,
        max_hold,
        trim_at: get(d, "trim_at", 2.0f64)?,
        core: get(d, "core", 0.0f64)?,
    };
    if top.k == 0 || !(0.0..1.0).contains(&top.core) {
        return Err(PyValueError::new_err("k must be at least 1 and core in [0, 1)"));
    }
    Ok(Job {
        s: get(d, "s", 0usize)?,
        top,
        w: Window {
            t0: get(d, "t0", 0usize)?,
            t1: get(d, "t1", 0usize)?,
            cost_scale: get(d, "cost_scale", 1.0f64)?,
            extra_bps: get(d, "extra_bps", 0.0f64)?,
        },
        equity: get(d, "equity", false)?,
    })
}

fn stats_dict<'py>(py: Python<'py>, s: &Stats, rec: &Record, equity: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("days", s.days)?;
    d.set_item("ret", s.ret)?;
    d.set_item("index_ret", s.index_ret)?;
    d.set_item("ret_ann", s.ret_ann)?;
    d.set_item("index_ann", s.index_ann)?;
    d.set_item("vs_index_ann", s.vs_index_ann)?;
    d.set_item("vol_ann", s.vol_ann)?;
    d.set_item("sharpe", s.sharpe)?;
    d.set_item("max_dd", s.max_dd)?;
    d.set_item("ir", s.ir)?;
    d.set_item("tracking", s.tracking)?;
    d.set_item("turnover", s.turnover)?;
    d.set_item("cost_drag", s.cost_drag)?;
    d.set_item("costs", s.costs)?;
    d.set_item("fills", s.fills)?;
    let mean_pos = rec.npos.iter().map(|&x| x as f64).sum::<f64>() / rec.npos.len().max(1) as f64;
    d.set_item("mean_positions", mean_pos)?;
    if equity {
        d.set_item("equity", rec.equity.clone().into_pyarray(py))?;
    }
    Ok(d)
}

impl PyMarket {
    fn check(&self, w: &Window) -> PyResult<()> {
        if w.t0 >= w.t1 || w.t1 >= self.m.t {
            return Err(PyValueError::new_err(format!("rows {}..{} are not inside 0..{}", w.t0, w.t1, self.m.t)));
        }
        Ok(())
    }
    fn table<'a>(&self, s: &'a PyReadonlyArray2<'_, f32>) -> PyResult<&'a [f32]> {
        let sh = s.shape();
        if sh != [self.m.t, self.m.n] {
            return Err(PyValueError::new_err(format!("score table is {:?}, the panel is [{}, {}]", sh, self.m.t, self.m.n)));
        }
        s.as_slice().map_err(|_| PyValueError::new_err("score table must be C-contiguous float32"))
    }
    fn score(&self, s: &[f32], job: &Job, index_eq: &[f64], cash: Option<&[f64]>) -> (Stats, Record) {
        let rec = run_topk(&self.m, s, &job.top, &job.w);
        (summarize(&rec, index_eq, cash), rec)
    }
}

#[pymethods]
impl PyMarket {
    #[new]
    fn new(dir: &str) -> PyResult<Self> {
        let m = Market::load(std::path::Path::new(dir)).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyMarket { m })
    }

    #[getter(T)]
    fn t(&self) -> usize {
        self.m.t
    }
    #[getter(N)]
    fn n(&self) -> usize {
        self.m.n
    }
    #[getter]
    fn days<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<i32>> {
        self.m.days.clone().into_pyarray(py)
    }
    #[getter]
    fn syms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.m.syms)
    }

    /// The rows of the first trading day on or after d0 and the last on or before d1 (YYYYMMDD).
    fn window(&self, d0: i32, d1: i32) -> (usize, usize) {
        (self.m.row_from(d0), self.m.row_to(d1))
    }

    /// The index fund's book over rows t0..t1.
    #[pyo3(signature = (t0, t1, cost_scale=1.0, extra_bps=0.0))]
    fn index<'py>(&self, py: Python<'py>, t0: usize, t1: usize, cost_scale: f64, extra_bps: f64) -> PyResult<Bound<'py, PyDict>> {
        let w = Window { t0, t1, cost_scale, extra_bps };
        self.check(&w)?;
        let rec = run_index(&self.m, &w);
        let cash = cash_returns(&self.m, &w);
        let s = summarize(&rec, &rec.equity, cash.as_deref());
        stats_dict(py, &s, &rec, true)
    }

    /// One score table under one holding rule. Keyword arguments as in `many`'s jobs.
    #[pyo3(signature = (s, t0, t1, **kw))]
    fn topk<'py>(&self, py: Python<'py>, s: PyReadonlyArray2<'py, f32>, t0: usize, t1: usize, kw: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
        let d = match kw {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        d.set_item("t0", t0)?;
        d.set_item("t1", t1)?;
        let job = job_from(&d)?;
        self.check(&job.w)?;
        let tab = self.table(&s)?;
        let (st, rec) = py.detach(|| {
            let ix = run_index(&self.m, &job.w);
            let cash = cash_returns(&self.m, &job.w);
            self.score(tab, &job, &ix.equity, cash.as_deref())
        });
        stats_dict(py, &st, &rec, job.equity)
    }

    /// Many (table, rule, window) jobs at once, spread over the cores. `jobs[i]["s"]` is an index into
    /// `tables`; the rest: t0, t1, k, hold_frac, max_new, every, max_hold, trim_at, core, cost_scale,
    /// extra_bps, equity (bool: return the curve).
    fn many<'py>(&self, py: Python<'py>, tables: Vec<PyReadonlyArray2<'py, f32>>, jobs: Vec<Bound<'py, PyDict>>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let jobs: Vec<Job> = jobs.iter().map(job_from).collect::<PyResult<_>>()?;
        let tabs: Vec<&[f32]> = tables.iter().map(|s| self.table(s)).collect::<PyResult<_>>()?;
        for j in &jobs {
            self.check(&j.w)?;
            if j.s >= tabs.len() {
                return Err(PyValueError::new_err(format!("job asks for table {} of {}", j.s, tabs.len())));
            }
        }
        let out: Vec<(Stats, Record)> = py.detach(|| {
            // the index's book once per distinct (window, costs)
            let mut keys: Vec<(usize, usize, u64, u64)> =
                jobs.iter().map(|j| (j.w.t0, j.w.t1, j.w.cost_scale.to_bits(), j.w.extra_bps.to_bits())).collect();
            keys.sort();
            keys.dedup();
            let bases: Vec<(Vec<f64>, Option<Vec<f64>>)> = keys
                .par_iter()
                .map(|&(t0, t1, cs, eb)| {
                    let w = Window { t0, t1, cost_scale: f64::from_bits(cs), extra_bps: f64::from_bits(eb) };
                    (run_index(&self.m, &w).equity, cash_returns(&self.m, &w))
                })
                .collect();
            jobs.par_iter()
                .map(|j| {
                    let k = keys.binary_search(&(j.w.t0, j.w.t1, j.w.cost_scale.to_bits(), j.w.extra_bps.to_bits())).unwrap();
                    self.score(tabs[j.s], j, &bases[k].0, bases[k].1.as_deref())
                })
                .collect()
        });
        out.iter().zip(&jobs).map(|((s, r), j)| stats_dict(py, s, r, j.equity)).collect()
    }

    /// Daily rank correlation between a score table and a table of what followed, over rows t0..t1.
    fn ic<'py>(&self, py: Python<'py>, s: PyReadonlyArray2<'py, f32>, r: PyReadonlyArray2<'py, f32>, t0: usize, t1: usize) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let (a, b) = (self.table(&s)?, self.table(&r)?);
        let out = py.detach(|| daily_ic(&self.m, a, b, t0, t1.min(self.m.t - 1)));
        Ok(out.into_pyarray(py))
    }
}


// ── the day trader (intraday.rs) ─────────────────────────────────────────────────────────────────────

/// `stocks_scorer.Intraday(dir, signals)`: the 5-minute market exported by `stocks/intraday/panel.py` and the
/// signal tables (u8 [D, B, N] ranks) that blends are made of, kept in memory once.
///
///     m.window(20190102, 20230630)                     -> (d0, d1) rows
///     m.index(d0, d1)                                  -> the index held through each session
///     m.many(tables, jobs)                             -> list of dicts, in parallel
///
/// A job: d0, d1, k, hold_frac, max_new, max_hold, first, last_new, cost_scale, equity, and either "w" (one
/// weight per signal: a blend) or "s" (an index into `tables`).
#[pyclass(name = "Intraday", frozen)]
struct PyIntraday {
    m: IMarket,
    sigs: Vec<Vec<u8>>,
}

struct IJob {
    rule: IRule,
    d0: usize,
    d1: usize,
    equity: bool,
    w: Option<Vec<f32>>,
    s: usize,
}

fn ijob_from(d: &Bound<'_, PyDict>) -> PyResult<IJob> {
    let max_hold: Option<u32> = match d.get_item("max_hold")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let w: Option<Vec<f32>> = match d.get_item("w")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let rule = IRule {
        k: get(d, "k", 5usize)?,
        hold_frac: get(d, "hold_frac", 0.1f64)?,
        max_new: get(d, "max_new", 5usize)?,
        max_hold,
        first: get(d, "first", 0usize)?,
        last_new: get(d, "last_new", 70usize)?,
        cost_scale: get(d, "cost_scale", 1.0f64)?,
    };
    if rule.k == 0 {
        return Err(PyValueError::new_err("k must be at least 1"));
    }
    Ok(IJob { rule, d0: get(d, "d0", 0usize)?, d1: get(d, "d1", 0usize)?, equity: get(d, "equity", false)?, w, s: get(d, "s", 0usize)? })
}

impl PyIntraday {
    fn cube<'a>(&self, s: &'a PyReadonlyArray3<'_, u8>) -> PyResult<&'a [u8]> {
        if s.shape() != [self.m.d, self.m.b, self.m.n] {
            return Err(PyValueError::new_err(format!("table is {:?}, the market is [{}, {}, {}]", s.shape(), self.m.d, self.m.b, self.m.n)));
        }
        s.as_slice().map_err(|_| PyValueError::new_err("tables must be C-contiguous uint8"))
    }
}

#[pymethods]
impl PyIntraday {
    #[new]
    #[pyo3(signature = (dir, signals=vec![]))]
    fn new(dir: &str, signals: Vec<PyReadonlyArray3<'_, u8>>) -> PyResult<Self> {
        let m = IMarket::load(std::path::Path::new(dir)).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut sigs = vec![];
        for s in &signals {
            if s.shape() != [m.d, m.b, m.n] {
                return Err(PyValueError::new_err(format!("signal is {:?}, the market is [{}, {}, {}]", s.shape(), m.d, m.b, m.n)));
            }
            sigs.push(s.as_slice().map_err(|_| PyValueError::new_err("signals must be C-contiguous uint8"))?.to_vec());
        }
        Ok(PyIntraday { m, sigs })
    }
    #[getter(D)]
    fn dd(&self) -> usize { self.m.d }
    #[getter(B)]
    fn bb(&self) -> usize { self.m.b }
    #[getter(N)]
    fn nn(&self) -> usize { self.m.n }
    #[getter]
    fn n_signals(&self) -> usize { self.sigs.len() }
    #[getter]
    fn days<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<i32>> { self.m.days.clone().into_pyarray(py) }
    #[getter]
    fn syms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> { PyList::new(py, &self.m.syms) }

    fn window(&self, day0: i32, day1: i32) -> (usize, usize) {
        (self.m.row_from(day0), self.m.row_to(day1))
    }

    fn index<'py>(&self, py: Python<'py>, d0: usize, d1: usize) -> PyResult<Bound<'py, PyDict>> {
        let e = iday::run_index(&self.m, d0, d1);
        let rec = Record { equity: e.clone(), traded: vec![0.0; d1 + 1 - d0], cost: vec![0.0; d1 + 1 - d0], npos: vec![1; d1 + 1 - d0], fills: 0 };
        let s = summarize(&rec, &e, None);
        stats_dict(py, &s, &rec, true)
    }

    #[pyo3(signature = (tables, jobs))]
    fn many<'py>(&self, py: Python<'py>, tables: Vec<PyReadonlyArray3<'py, u8>>, jobs: Vec<Bound<'py, PyDict>>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let jobs: Vec<IJob> = jobs.iter().map(ijob_from).collect::<PyResult<_>>()?;
        let tabs: Vec<&[u8]> = tables.iter().map(|s| self.cube(s)).collect::<PyResult<_>>()?;
        for j in &jobs {
            if j.d0 > j.d1 || j.d1 >= self.m.d {
                return Err(PyValueError::new_err(format!("days {}..{} are not inside 0..{}", j.d0, j.d1, self.m.d)));
            }
            match &j.w {
                Some(w) if w.len() != self.sigs.len() => return Err(PyValueError::new_err(format!("{} weights for {} signals", w.len(), self.sigs.len()))),
                None if j.s >= tabs.len() => return Err(PyValueError::new_err(format!("job asks for table {} of {}", j.s, tabs.len()))),
                _ => {}
            }
        }
        let out: Vec<(Stats, iday::IRecord)> = py.detach(|| {
            let mut keys: Vec<(usize, usize)> = jobs.iter().map(|j| (j.d0, j.d1)).collect();
            keys.sort();
            keys.dedup();
            let bases: Vec<Vec<f64>> = keys.par_iter().map(|&(a, b)| iday::run_index(&self.m, a, b)).collect();
            jobs.par_iter()
                .map(|j| {
                    let ix = &bases[keys.binary_search(&(j.d0, j.d1)).unwrap()];
                    let src = match &j.w {
                        Some(w) => Src::Blend(&self.sigs, w),
                        None => Src::Table(tabs[j.s]),
                    };
                    iday::score(&self.m, &src, &j.rule, j.d0, j.d1, ix)
                })
                .collect()
        });
        out.iter()
            .zip(&jobs)
            .map(|((s, r), j)| {
                let d = stats_dict(py, s, &r.rec, j.equity)?;
                d.set_item("days_traded", r.days_traded)?;
                d.set_item("bars_held", r.bars_held)?;
                d.set_item("trades_day", r.rec.fills as f64 / r.rec.traded.len().max(1) as f64)?;
                Ok(d)
            })
            .collect()
    }
}

#[pymodule]
fn stocks_scorer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMarket>()?;
    m.add_class::<PyIntraday>()?;
    Ok(())
}
