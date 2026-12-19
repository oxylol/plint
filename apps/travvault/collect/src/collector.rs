//! The collector loop: decides what is due, asks ATG within the cap, writes the spool, keeps its state on disk.

use crate::calendar::{parse_calendar, parse_doc, Cal};
use crate::limiter::{Event, Limiter};
use crate::schedule::{self, Class};
use crate::spool::{Fetched, Spool};
use crate::timeutil::{local_at, local_date, local_hour, now, now_f, parse_utc_stamp, utc_day, utc_stamp};
use chrono::Duration as CDuration;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const BASE: &str = "https://www.atg.se/services/racinginfo/v1/api";
pub const UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

pub struct Config {
    pub spool: PathBuf,
    pub state_dir: PathBuf,
    pub cap: u32,
    pub workers: usize,
    pub run_for: Option<u64>,
    pub base: String,
    /// Only these kinds of request (scratch runs); empty = all.
    pub only: Vec<String>,
    /// The night sweep and past calendars only for race days from this date on (YYYY-MM-DD): the days before the
    /// collector started are in the PC's bulk download or can be fetched any time, they are not perishable.
    pub sweep_from: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeyState {
    /// last attempt
    #[serde(default)]
    pub last: Option<i64>,
    /// last answer with 200
    #[serde(default)]
    pub ok: Option<i64>,
    #[serde(default)]
    pub sha: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    /// status in the last body
    #[serde(default)]
    pub status: Option<String>,
    /// start time in the last body (a round: its first leg)
    #[serde(default)]
    pub start: Option<i64>,
    #[serde(default)]
    pub sweep_last: Option<i64>,
    #[serde(default)]
    pub sweep_done: bool,
    #[serde(default)]
    pub missing: u32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct State {
    #[serde(default)]
    pub keys: BTreeMap<String, KeyState>,
    /// "<raceid>_<n>" -> horse id fetched (None when not known, e.g. rebuilt from the index)
    #[serde(default)]
    pub careers: BTreeMap<String, Option<i64>>,
    /// race id -> runners (number, horse id), from the latest body that listed the race
    #[serde(default)]
    pub runners: BTreeMap<String, Vec<(u32, Option<i64>)>>,
    #[serde(default)]
    pub paused_until: f64,
    #[serde(default)]
    pub last_save: Option<i64>,
    #[serde(default)]
    pub last_request: Option<i64>,
    #[serde(default)]
    pub stops: u32,
}

impl State {
    fn load(p: &Path) -> State {
        fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }
    fn save(&self, p: &Path) {
        let tmp = p.with_extension("json.tmp");
        if let Ok(b) = serde_json::to_vec(self) {
            if fs::write(&tmp, b).is_ok() {
                let _ = fs::rename(&tmp, p);
            }
        }
    }
    /// Forget what is older than five days.
    fn prune(&mut self, now: i64) {
        let cutoff = now - 5 * 86400;
        self.keys.retain(|_, k| k.last.unwrap_or(now) >= cutoff);
        let oldest = utc_day(cutoff);
        self.careers.retain(|k, _| k.get(..10).map_or(true, |d| d >= oldest.as_str()));
        self.runners.retain(|k, _| k.get(..10).map_or(true, |d| d >= oldest.as_str()));
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Purpose {
    Cal(String),
    Snap,
    Sweep,
    Career(Option<i64>),
    Comments,
}

#[derive(Debug, Clone)]
struct Job {
    kind: &'static str,
    id: String,
    path: String,
    prio: u8,
    due: i64,
    purpose: Purpose,
}

impl Job {
    fn key(&self) -> String {
        format!("{}|{}", self.kind, self.id)
    }
}

struct Done {
    job: Job,
    url: String,
    t: i64,
    status: u16,
    body: Vec<u8>,
    age: Option<u32>,
    err: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct Hour {
    hour: String,
    requests: u64,
    ok: u64,
    saved: u64,
    same: u64,
    bytes_in: u64,
    bytes_saved: u64,
    refused: u64,
    neterr: u64,
    other: u64,
    stopped: u64,
}

fn fetch(agent: &ureq::Agent, url: &str) -> (u16, Vec<u8>, Option<u32>, Option<String>) {
    match agent.get(url).set("Accept", "application/json").call() {
        Ok(resp) => {
            let status = resp.status();
            let age = resp.header("Age").and_then(|a| a.trim().parse().ok());
            let mut body = Vec::new();
            match resp.into_reader().take(64 << 20).read_to_end(&mut body) {
                Ok(_) => (status, body, age, None),
                Err(e) => (0, Vec::new(), age, Some(format!("body: {e}"))),
            }
        }
        Err(ureq::Error::Status(code, resp)) => {
            let mut body = Vec::new();
            let _ = resp.into_reader().take(1 << 20).read_to_end(&mut body);
            (code, body, None, None)
        }
        Err(e) => (0, Vec::new(), None, Some(e.to_string().chars().take(200).collect())),
    }
}

pub struct Collector {
    cfg: Config,
    spool: Spool,
    st: State,
    cals: BTreeMap<String, Cal>,
    lim: Limiter,
    hour: Hour,
    state_path: PathBuf,
}

impl Collector {
    pub fn new(cfg: Config) -> Collector {
        let state_path = cfg.state_dir.join("state.json");
        let st = State::load(&state_path);
        let mut lim = Limiter::new(cfg.cap);
        lim.paused_until = st.paused_until;
        let spool = Spool::new(&cfg.spool);
        Collector { cfg, spool, st, cals: BTreeMap::new(), lim, hour: Hour::default(), state_path }
    }

    /// Bring the state up to date with what the spool's index says (today's and yesterday's UTC folders):
    /// covers a crash between two state saves and the stopgap's lines.
    fn merge_index(&mut self) {
        let t = now();
        let mut touched: HashSet<String> = HashSet::new();
        for day in [utc_day(t - 86400), utc_day(t)] {
            for l in self.spool.read_index(&day) {
                let Some(lt) = parse_utc_stamp(&l.t) else { continue };
                let key = format!("{}|{}", l.kind, l.id);
                let ks = self.st.keys.entry(key.clone()).or_default();
                if ks.last.map_or(true, |x| lt >= x) {
                    ks.last = Some(lt);
                }
                if l.status == 200 {
                    if ks.ok.map_or(true, |x| lt >= x) {
                        ks.ok = Some(lt);
                        ks.sha = l.sha256.clone();
                        ks.file = l.body_file().map(String::from);
                        touched.insert(key);
                    }
                    if l.kind == "start" {
                        self.st.careers.entry(l.id.clone()).or_insert(None);
                    }
                }
                if l.status == 404 && l.kind == "start" {
                    self.st.careers.entry(l.id.clone()).or_insert(None);
                }
                self.st.last_request = Some(self.st.last_request.map_or(lt, |x| x.max(lt)));
                if l.status == 200 {
                    self.st.last_save = Some(self.st.last_save.map_or(lt, |x| x.max(lt)));
                }
            }
        }
        // read back what the latest bodies say (status, start, runners, calendars)
        let keys: Vec<String> = self.st.keys.keys().cloned().collect();
        for key in keys {
            let ks = &self.st.keys[&key];
            let Some(file) = ks.file.clone() else { continue };
            let is_cal = key.starts_with("cal|");
            let is_doc = key.starts_with("game|") || key.starts_with("race|");
            if !(is_cal || (is_doc && (touched.contains(&key) || ks.status.is_none()))) {
                continue;
            }
            let Ok(body) = fs::read(self.cfg.spool.join(&file)) else { continue };
            if is_cal {
                if let Some(c) = parse_calendar(&body) {
                    let date = key[4..].to_string();
                    self.cals.insert(date, c);
                }
            } else {
                self.absorb_doc(&key, &body);
            }
        }
    }

    fn absorb_doc(&mut self, key: &str, body: &[u8]) {
        let Some(info) = parse_doc(body) else { return };
        if let Some(ks) = self.st.keys.get_mut(key) {
            ks.status = info.status.clone();
            if info.start.is_some() {
                ks.start = info.start;
            }
        }
        for (rid, starts) in info.runners {
            if !starts.is_empty() {
                self.st.runners.insert(rid, starts);
            }
        }
    }

    fn ks(&self, kind: &str, id: &str) -> Option<&KeyState> {
        self.st.keys.get(&format!("{kind}|{id}"))
    }

    /// The best start time known for a document: its own last body if that is newer than the calendar.
    fn start_of(&self, kind: &str, id: &str, cal_start: Option<i64>, cal_fetched: Option<i64>) -> Option<i64> {
        match self.ks(kind, id) {
            Some(k) if k.start.is_some() && k.ok.unwrap_or(0) > cal_fetched.unwrap_or(0) => k.start,
            _ => cal_start.or_else(|| self.ks(kind, id).and_then(|k| k.start)),
        }
    }

    fn allowed(&self, kind: &str) -> bool {
        self.cfg.only.is_empty() || self.cfg.only.iter().any(|k| k == kind)
    }

    /// Every request due now, best first.
    fn due_jobs(&self, now: i64) -> Vec<Job> {
        let mut jobs: Vec<Job> = Vec::new();
        let today = local_date(now);
        let hour = local_hour(now);

        // calendars: today-3 .. tomorrow
        for off in -3i64..=1 {
            let date = (today + CDuration::days(off)).format("%Y-%m-%d").to_string();
            if off < 0 && date < self.cfg.sweep_from {
                continue;
            }
            let last = self.ks("cal", &date).and_then(|k| k.last);
            let pending = match self.cals.get(&date) {
                Some(c) => self.sweep_pending(c, now),
                None => true,
            };
            let due = match last {
                None => Some(0),
                Some(l) => schedule::cal_interval(off, hour, pending).map(|iv| l + iv),
            };
            if let Some(d) = due {
                if d <= now && self.allowed("cal") {
                    jobs.push(Job {
                        kind: "cal",
                        id: date.clone(),
                        path: format!("calendar/day/{date}"),
                        prio: 1,
                        due: d,
                        purpose: Purpose::Cal(date),
                    });
                }
            }
        }

        for (date, cal) in &self.cals {
            let Ok(d) = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d") else { continue };
            let off = (d - today).num_days();
            let cal_fetched = self.ks("cal", date).and_then(|k| k.ok);
            let per_race = cal.per_race();
            if (-1..=1).contains(&off) {
                // live snapshots
                for race in &cal.races {
                    let types: Vec<&str> =
                        per_race.get(race.id.as_str()).map(|v| v.iter().map(|g| g.typ.as_str()).collect()).unwrap_or_default();
                    let (primary, secondaries) = schedule::choose_games(&types);
                    let gid = |typ: &str| format!("{typ}_{}", race.id);
                    let (pkind, pid, pclass) = match primary {
                        Some(t) => ("game", gid(t), Class::Primary),
                        None => ("race", race.id.clone(), Class::Card),
                    };
                    let Some(start) = self.start_of(pkind, &pid, race.start, cal_fetched) else { continue };
                    let pks = self.ks(pkind, &pid);
                    let last = pks.and_then(|k| k.last);
                    let status = pks.and_then(|k| k.status.as_deref());
                    if let Some(due) = schedule::next_due(pclass, start, now, last, status) {
                        if due <= now && self.allowed(pkind) {
                            let path = if pkind == "game" { format!("games/{pid}") } else { format!("races/{pid}") };
                            jobs.push(Job {
                                kind: pkind,
                                id: pid.clone(),
                                path,
                                prio: schedule::snapshot_prio(start, now),
                                due,
                                purpose: Purpose::Snap,
                            });
                        }
                    }
                    for s in secondaries {
                        let sid = gid(s);
                        let last = self.ks("game", &sid).and_then(|k| k.last);
                        if let Some(due) = schedule::next_due(Class::Secondary, start, now, last, None) {
                            if due <= now && self.allowed("game") {
                                jobs.push(Job {
                                    kind: "game",
                                    path: format!("games/{sid}"),
                                    id: sid,
                                    prio: 0,
                                    due,
                                    purpose: Purpose::Snap,
                                });
                            }
                        }
                    }
                    // comments
                    let clast = self.ks("comments", &race.id).and_then(|k| k.last);
                    if schedule::comments_due(start, now, clast) && self.allowed("comments") {
                        jobs.push(Job {
                            kind: "comments",
                            id: race.id.clone(),
                            path: format!("races/{}/comments", race.id),
                            prio: if start - now <= 3600 { 1 } else { 2 },
                            due: clast.unwrap_or(0),
                            purpose: Purpose::Comments,
                        });
                    }
                    // careers, once per runner, again if the horse behind a number changes
                    if start > now && self.allowed("start") {
                        if let Some(runners) = self.st.runners.get(&race.id) {
                            for (n, horse) in runners {
                                let cid = format!("{}_{n}", race.id);
                                let need = match self.st.careers.get(&cid) {
                                    None => true,
                                    Some(Some(h)) => horse.is_some() && Some(*h) != *horse,
                                    Some(None) => false,
                                };
                                let attempted = self.ks("start", &cid).and_then(|k| k.last);
                                // a failed attempt waits 10 minutes before the next
                                if need && attempted.map_or(true, |a| now - a >= 600 || self.st.careers.contains_key(&cid)) {
                                    jobs.push(Job {
                                        kind: "start",
                                        path: format!("races/{}/start/{n}", race.id),
                                        id: cid,
                                        prio: if start - now <= 1800 { 1 } else { 3 },
                                        due: 0,
                                        purpose: Purpose::Career(*horse),
                                    });
                                }
                            }
                        }
                    }
                }
                for g in cal.rounds() {
                    let Some(start) = self.start_of("game", &g.id, g.start, cal_fetched) else { continue };
                    let ks = self.ks("game", &g.id);
                    let last = ks.and_then(|k| k.last);
                    let status = ks.and_then(|k| k.status.as_deref());
                    if let Some(due) = schedule::next_due(Class::Round, start, now, last, status) {
                        if due <= now && self.allowed("game") {
                            jobs.push(Job {
                                kind: "game",
                                id: g.id.clone(),
                                path: format!("games/{}", g.id),
                                prio: schedule::snapshot_prio(start, now),
                                due,
                                purpose: Purpose::Snap,
                            });
                        }
                    }
                }
            }
            if (-3..=0).contains(&off) && *date >= self.cfg.sweep_from {
                for (kind, id, path, start) in self.sweep_targets(cal, cal_fetched) {
                    let ks = self.ks(kind, &id);
                    let night = local_at(d, 23, 30);
                    if schedule::sweep_due(start, night, now, ks.and_then(|k| k.sweep_last), ks.map_or(false, |k| k.sweep_done))
                        && self.allowed(kind)
                    {
                        jobs.push(Job { kind, id, path, prio: 4, due: start, purpose: Purpose::Sweep });
                    }
                }
            }
        }
        jobs.sort_by(|a, b| (a.prio, a.due).cmp(&(b.prio, b.due)));
        jobs
    }

    fn sweep_targets(&self, cal: &Cal, cal_fetched: Option<i64>) -> Vec<(&'static str, String, String, i64)> {
        let mut out = Vec::new();
        let per_race = cal.per_race();
        for race in &cal.races {
            let Some(start) = self.start_of("race", &race.id, race.start, cal_fetched) else { continue };
            out.push(("race", race.id.clone(), format!("races/{}", race.id), start));
            let types: Vec<&str> =
                per_race.get(race.id.as_str()).map(|v| v.iter().map(|g| g.typ.as_str()).collect()).unwrap_or_default();
            for t in schedule::sweep_games(&types) {
                let id = format!("{t}_{}", race.id);
                out.push(("game", id.clone(), format!("games/{id}"), start));
            }
        }
        for g in cal.rounds() {
            let Some(start) = self.start_of("game", &g.id, g.start, cal_fetched) else { continue };
            out.push(("game", g.id.clone(), format!("games/{}", g.id), start));
        }
        out
    }

    fn sweep_pending(&self, cal: &Cal, now: i64) -> bool {
        self.sweep_targets(cal, None).iter().any(|(kind, id, _, start)| {
            let done = self.ks(kind, id).map_or(false, |k| k.sweep_done);
            !done && now <= start + 3 * 86400
        })
    }

    fn handle(&mut self, d: Done) {
        let key = d.job.key();
        let ev = self.lim.on_result(now_f(), d.status);
        let prev = self.st.keys.get(&key).and_then(|k| match (&k.sha, &k.file) {
            (Some(s), Some(f)) => Some((s.clone(), f.clone())),
            _ => None,
        });
        let rec = self.spool.record(
            &Fetched {
                t: d.t,
                kind: d.job.kind,
                id: &d.job.id,
                url: &d.url,
                status: d.status,
                body: &d.body,
                age: d.age,
                err: d.err.clone(),
            },
            prev.as_ref().map(|(s, f)| (s.as_str(), f.as_str())),
        );
        self.hour.requests += 1;
        self.hour.bytes_in += d.body.len() as u64;
        match crate::limiter::classify(d.status) {
            crate::limiter::Outcome::Ok => self.hour.ok += 1,
            crate::limiter::Outcome::Refused => self.hour.refused += 1,
            crate::limiter::Outcome::NetErr => self.hour.neterr += 1,
            crate::limiter::Outcome::Other => self.hour.other += 1,
        }
        self.st.last_request = Some(d.t);
        let line = match rec {
            Ok(l) => l,
            Err(e) => {
                eprintln!("spool write failed for {key}: {e}");
                return;
            }
        };
        let saved_new = line.file.is_some();
        if saved_new {
            self.hour.saved += 1;
            self.hour.bytes_saved += d.body.len() as u64;
        } else if line.same_as.is_some() {
            self.hour.same += 1;
        }
        {
            let ks = self.st.keys.entry(key.clone()).or_default();
            ks.last = Some(d.t);
            if d.status == 200 {
                ks.ok = Some(d.t);
                ks.sha = line.sha256.clone();
                ks.file = line.body_file().map(String::from);
                ks.missing = 0;
            } else if d.status == 404 {
                ks.missing += 1;
            }
        }
        if d.status == 200 {
            self.st.last_save = Some(d.t);
        }
        match &d.job.purpose {
            Purpose::Cal(date) => {
                if d.status == 200 {
                    match parse_calendar(&d.body) {
                        Some(c) => {
                            self.cals.insert(date.clone(), c);
                        }
                        None => eprintln!("calendar {date}: body did not parse, kept the last one"),
                    }
                }
            }
            Purpose::Snap | Purpose::Sweep => {
                if d.status == 200 {
                    self.absorb_doc(&key, &d.body);
                }
                if d.job.purpose == Purpose::Sweep {
                    let st = self.st.keys.get(&key).and_then(|k| k.status.clone());
                    let ks = self.st.keys.entry(key.clone()).or_default();
                    ks.sweep_last = Some(d.t);
                    if d.status == 200 && schedule::is_final(st.as_deref()) {
                        ks.sweep_done = true;
                    }
                    // a document ATG does not have (404 three nights running) is given up
                    if ks.missing >= 3 {
                        ks.sweep_done = true;
                    }
                }
            }
            Purpose::Career(horse) => {
                if d.status == 200 || d.status == 404 {
                    self.st.careers.insert(d.job.id.clone(), *horse);
                }
            }
            Purpose::Comments => {}
        }
        let what = if saved_new { "new" } else if line.same_as.is_some() { "same" } else { "-" };
        println!("{} {} {} {} {}", d.status, what, d.job.kind, d.job.id, d.body.len());
        match ev {
            Some(Event::Stopped) => {
                self.st.paused_until = self.lim.paused_until;
                self.st.stops += 1;
                self.hour.stopped += 1;
                eprintln!(
                    "STOPPED for 30 minutes after {} refusals in a row (last: {} on {})",
                    crate::limiter::REFUSALS_BEFORE_STOP,
                    d.status,
                    d.job.path
                );
            }
            Some(Event::Backoff(s)) => eprintln!("backing off {s}s after {} on {}", d.status, d.job.path),
            None => {}
        }
    }

    fn roll_hour(&mut self, t: i64) {
        let h = utc_stamp(t)[..13].to_string();
        if self.hour.hour.is_empty() {
            self.hour.hour = h;
            return;
        }
        if self.hour.hour != h {
            let done = std::mem::take(&mut self.hour);
            if let Ok(s) = serde_json::to_string(&done) {
                println!("hour {s}");
                if let Ok(mut f) =
                    fs::OpenOptions::new().create(true).append(true).open(self.cfg.state_dir.join("stats.jsonl"))
                {
                    let _ = writeln!(f, "{s}");
                }
            }
            self.hour.hour = h;
        }
    }

    pub fn run(mut self) -> Result<(), String> {
        unsafe {
            libc::signal(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
            libc::signal(libc::SIGINT, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        }
        fs::create_dir_all(&self.cfg.state_dir).map_err(|e| format!("state dir: {e}"))?;
        fs::create_dir_all(&self.cfg.spool).map_err(|e| format!("spool: {e}"))?;
        let removed = self.spool.clean_day(&utc_day(now()));
        if removed > 0 {
            eprintln!("removed {removed} half-written or unindexed bodies from today's folder");
        }
        self.merge_index();
        self.st.prune(now());
        eprintln!(
            "travvault-collect: spool {} · cap {}/min · {} workers · {} keys known · {} calendars",
            self.cfg.spool.display(),
            self.cfg.cap,
            self.cfg.workers,
            self.st.keys.len(),
            self.cals.len()
        );

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout(Duration::from_secs(40))
            .user_agent(UA)
            .build();
        let (job_tx, job_rx) = mpsc::channel::<(Job, String)>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        let mut handles = Vec::new();
        for _ in 0..self.cfg.workers.max(1) {
            let rx = Arc::clone(&job_rx);
            let tx = done_tx.clone();
            let agent = agent.clone();
            handles.push(std::thread::spawn(move || loop {
                let msg = { rx.lock().unwrap().recv() };
                let Ok((job, url)) = msg else { break };
                let (status, body, age, err) = fetch(&agent, &url);
                let _ = tx.send(Done { job, url, t: now(), status, body, age, err });
            }));
        }
        drop(done_tx);

        let started = now();
        let mut in_flight: HashSet<String> = HashSet::new();
        let mut last_state_save = 0i64;
        let mut last_prune = now();
        let mut was_stopped = false;
        loop {
            while let Ok(d) = done_rx.try_recv() {
                in_flight.remove(&d.job.key());
                self.roll_hour(d.t);
                self.handle(d);
            }
            let t = now();
            let ending = STOP.load(Ordering::SeqCst) || self.cfg.run_for.map_or(false, |s| t - started >= s as i64);
            if ending {
                if in_flight.is_empty() {
                    break;
                }
            } else {
                let tf = now_f();
                let stopped = self.lim.is_stopped(tf);
                if was_stopped && !stopped {
                    eprintln!("resuming after the 30-minute stop");
                }
                was_stopped = stopped;
                if tf >= self.lim.ready_at() && in_flight.len() < self.cfg.workers.max(1) {
                    let jobs = self.due_jobs(t);
                    if let Some(job) = jobs.into_iter().find(|j| !in_flight.contains(&j.key())) {
                        self.lim.on_start(tf);
                        in_flight.insert(job.key());
                        let url = format!("{}/{}", self.cfg.base, job.path);
                        let _ = job_tx.send((job, url));
                        continue;
                    }
                }
            }
            if t - last_state_save >= 30 {
                if t - last_prune >= 3600 {
                    self.st.prune(t);
                    last_prune = t;
                }
                self.st.paused_until = self.lim.paused_until;
                self.st.save(&self.state_path);
                last_state_save = t;
                self.roll_hour(t);
            }
            // wake for the next slot (or a finished request), but at least four times a second
            let wait = ((self.lim.ready_at() - now_f()) * 1000.0).clamp(10.0, 250.0) as u64;
            if let Ok(d) = done_rx.recv_timeout(Duration::from_millis(wait)) {
                in_flight.remove(&d.job.key());
                self.roll_hour(d.t);
                self.handle(d);
            }
        }
        drop(job_tx);
        for h in handles {
            let _ = h.join();
        }
        self.st.paused_until = self.lim.paused_until;
        self.st.save(&self.state_path);
        if let Ok(s) = serde_json::to_string(&self.hour) {
            println!("hour (part) {s}");
            if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(self.cfg.state_dir.join("stats.jsonl")) {
                let _ = writeln!(f, "{s}");
            }
        }
        eprintln!("travvault-collect: stopped cleanly");
        Ok(())
    }
}

/// `travvault-collect plan`: what is due now and in the next minutes, without asking ATG (reads state + spool).
pub fn plan(cfg: Config) -> Vec<String> {
    let mut c = Collector::new(cfg);
    c.merge_index();
    let t = now();
    c.due_jobs(t).into_iter().map(|j| format!("p{} {} {} (due {})", j.prio, j.kind, j.id, crate::timeutil::local_hm(j.due.max(0)))).collect()
}
