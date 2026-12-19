//! travvault: Plint's store for ATG's trotting JSON (see apps/travvault/README.md, "Vault").

mod codec;
mod csv;
mod file;
mod json;
mod layout;
mod spoolidx;
mod streams;

use anyhow::{bail, Context, Result};
use codec::Opts;
use file::{Input, Meta, Reader, Src, Summary};
use layout::Group;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

pub const STORE: &str = "/opt/plint/data/travmodellen/vault";
pub const STAGE: &str = "/mnt/storage/plint/travmodellen/vault-stage/out";
pub const SPOOL: &str = "/mnt/storage/plint/travmodellen/vault-spool";
/// one `promote` moves at most this much (the PC download is about 0.2 GB; Filip's backup, the 109 GB root disk)
pub const STORE_LIMIT: u64 = 2_000_000_000;
/// the nightly move leaves at least this much free on the store's disk
pub const NIGHTLY_MIN_FREE: u64 = 10_000_000_000;

const USAGE: &str = "travvault: Plint's store for ATG's trotting JSON

  travvault status                         what is in the store: kinds, days, gaps, size, last write
  travvault verify [FILE|DIR ...]          decode every document, check every sha256 (default: the whole store)
  travvault export DEST [--day D] [--id ID] [--kind K] [--all]
                                           give back the original files (and their mtimes) under DEST
  travvault csv ID [--out FILE]            streck, odds and pools over time for a race (2026-12-19_18_3) or round
                                           (V75_2026-12-19_18_5), from the spool days around its date
  travvault pack DIR [--jobs N] [--stage S] an import folder (cal/ games/ races/ horses/) or a spool day folder:
                                           packed and checked into the stage folder, not the store
  travvault promote [--stage S]            move checked files from the stage into the store (never overwrites)
  travvault nightly [--spool P] [--dry]    the timer's job: pack closed spool days, check, move in, keep a
                                           .tar.zst of each day folder for 30 days
Options for every command: --store DIR (default /opt/plint/data/travmodellen/vault).";

struct Args {
    pos: Vec<String>,
    flags: BTreeMap<String, String>,
}

impl Args {
    fn parse(a: &[String]) -> Result<Args> {
        let mut pos = Vec::new();
        let mut flags = BTreeMap::new();
        let mut i = 0;
        while i < a.len() {
            if let Some(k) = a[i].strip_prefix("--") {
                let takes = matches!(k, "day" | "id" | "kind" | "jobs" | "stage" | "store" | "spool" | "out" | "opts");
                if takes {
                    let v = a.get(i + 1).with_context(|| format!("--{k} needs a value"))?;
                    flags.insert(k.to_string(), v.clone());
                    i += 2;
                } else {
                    flags.insert(k.to_string(), String::new());
                    i += 1;
                }
            } else {
                pos.push(a[i].clone());
                i += 1;
            }
        }
        Ok(Args { pos, flags })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).map(|s| s.as_str())
    }
    fn has(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }
    fn path(&self, k: &str, dflt: &str) -> PathBuf {
        PathBuf::from(self.get(k).unwrap_or(dflt))
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = (|| -> Result<i32> {
        let Some(cmd) = a.first() else {
            println!("{USAGE}");
            return Ok(2);
        };
        let args = Args::parse(&a[1..])?;
        match cmd.as_str() {
            "status" => status(&args),
            "verify" => verify(&args),
            "export" => export(&args),
            "csv" => csv::run(&args.path("store", STORE), &args.path("spool", SPOOL), args.pos.first().context("csv ID")?, args.get("out")),
            "pack" => pack(&args),
            "promote" => promote(&args),
            "nightly" => nightly(&args),
            "bench" => bench(&args),
            "-h" | "--help" | "help" => {
                println!("{USAGE}");
                Ok(0)
            }
            _ => {
                eprintln!("{USAGE}");
                Ok(2)
            }
        }
    })();
    match r {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("travvault: {e:#}");
            std::process::exit(1)
        }
    }
}

fn parse_opts(s: &str) -> Result<Opts> {
    let mut o = Opts::BEST;
    for w in s.split(',').filter(|w| !w.is_empty()) {
        match w {
            "best" => o = Opts::BEST,
            "plain" => o = Opts::PLAIN,
            "refs" => o.refs = true,
            "ids" => o.ids = true,
            "dict" => o.dict = true,
            "digits" => o.digits = true,
            "decimal" => o.decimal = true,
            "sib" => o.sib = true,
            "derived" => o.derived = true,
            "gstr" => o.gstr = true,
            "-refs" => o.refs = false,
            "-ids" => o.ids = false,
            "-dict" => o.dict = false,
            "-digits" => o.digits = false,
            "-decimal" => o.decimal = false,
            "-sib" => o.sib = false,
            "-derived" => o.derived = false,
            "-gstr" => o.gstr = false,
            "group=one" => o.group = codec::GROUP_ONE,
            "group=each" => o.group = codec::GROUP_EACH,
            "group=class" => o.group = codec::GROUP_CLASS,
            "codec=xz" => o.codec = codec::CODEC_XZ,
            "codec=zstd" => o.codec = codec::CODEC_ZSTD,
            "codec=best" => o.codec = codec::CODEC_BEST,
            _ => bail!("unknown option {w}"),
        }
    }
    Ok(o)
}

fn mb(b: u64) -> String {
    if b >= 10_000_000_000 {
        format!("{:.1} GB", b as f64 / 1e9)
    } else if b >= 1_000_000_000 {
        format!("{:.2} GB", b as f64 / 1e9)
    } else if b >= 10_000_000 {
        format!("{:.0} MB", b as f64 / 1e6)
    } else if b >= 1_000_000 {
        format!("{:.1} MB", b as f64 / 1e6)
    } else {
        format!("{:.0} KB", b as f64 / 1e3)
    }
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn utc_day(secs: i64) -> String {
    let (y, m, d) = spoolidx::civil_from_days(secs.div_euclid(86400));
    format!("{y:04}-{m:02}-{d:02}")
}

fn day_secs(day: &str) -> Option<i64> {
    spoolidx::parse_t(format!("{day}T00:00:00Z").as_bytes())
}

fn print_summary(rel: &str, s: &Summary, secs: f64) {
    println!(
        "  {rel}: {} docs, raw {} -> {} ({:.0}x), stored raw {} ({} not JSON), {:.0}s",
        s.docs,
        mb(s.raw_bytes),
        mb(s.file_bytes),
        s.raw_bytes as f64 / s.file_bytes.max(1) as f64,
        s.raw_docs,
        s.not_json.len(),
        secs
    );
    for n in s.not_json.iter().take(20) {
        println!("      not JSON, kept as it is: {n}");
    }
    if s.not_json.len() > 20 {
        println!("      ... and {} more", s.not_json.len() - 20);
    }
}

/// Pack groups into `stage` with up to `jobs` threads; files already in the stage or the store are skipped.
fn pack_groups(groups: Vec<Group>, stage: &Path, store: &Path, jobs: usize, opts: Opts) -> Result<Vec<(String, Summary)>> {
    let queue = Arc::new(Mutex::new(groups.into_iter().rev().collect::<Vec<_>>()));
    let results = Arc::new(Mutex::new(Vec::new()));
    let errors = Arc::new(Mutex::new(Vec::new()));
    let mut hs = Vec::new();
    for _ in 0..jobs.max(1) {
        let (q, r, er) = (queue.clone(), results.clone(), errors.clone());
        let (stage, store) = (stage.to_path_buf(), store.to_path_buf());
        hs.push(std::thread::spawn(move || loop {
            let Some(g) = q.lock().unwrap().pop() else { break };
            let dest = stage.join(&g.rel);
            if store.join(&g.rel).exists() {
                println!("  {}: already in the store, skipped", g.rel);
                continue;
            }
            if dest.exists() {
                println!("  {}: already staged, skipped", g.rel);
                continue;
            }
            let t = Instant::now();
            let res = fs::create_dir_all(dest.parent().unwrap()).map_err(anyhow::Error::from).and_then(|_| file::write_file(&dest, &g.inputs, opts, &g.info));
            match res {
                Ok(s) => {
                    print_summary(&g.rel, &s, t.elapsed().as_secs_f64());
                    let _ = std::io::stdout().flush();
                    r.lock().unwrap().push((g.rel.clone(), s));
                }
                Err(e) => {
                    eprintln!("  {}: FAILED: {e:#}", g.rel);
                    let _ = fs::remove_file(dest.with_extension("tmp"));
                    er.lock().unwrap().push(format!("{}: {e:#}", g.rel));
                }
            }
        }));
    }
    for h in hs {
        let _ = h.join();
    }
    let errs = errors.lock().unwrap().clone();
    if !errs.is_empty() {
        bail!("{} file(s) failed: {}", errs.len(), errs.join("; "));
    }
    let mut r = results.lock().unwrap().clone();
    r.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(r)
}

fn pack(a: &Args) -> Result<i32> {
    let dir = PathBuf::from(a.pos.first().context("pack DIR")?);
    let stage = a.path("stage", STAGE);
    let store = a.path("store", STORE);
    let jobs: usize = a.get("jobs").unwrap_or("1").parse()?;
    let opts = parse_opts(a.get("opts").unwrap_or("best"))?;
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let groups = if layout::is_day(&name) && dir.join("index.jsonl").exists() {
        vec![layout::scan_spool_day(dir.parent().context("spool root")?, &name)?]
    } else if ["cal", "games", "races", "horses"].iter().any(|k| dir.join(k).is_dir()) {
        layout::scan_import(&dir)?
    } else {
        bail!("{} is neither a spool day (YYYY-MM-DD with index.jsonl) nor an import (cal/ games/ races/ horses/)", dir.display());
    };
    let ndocs: usize = groups.iter().map(|g| g.inputs.len()).sum();
    println!("packing {} documents from {} into {} file(s) under {}", ndocs, dir.display(), groups.len(), stage.display());
    let t = Instant::now();
    let r = pack_groups(groups, &stage, &store, jobs, opts)?;
    let (mut d, mut raw, mut fb, mut rd) = (0, 0, 0, 0);
    for (_, s) in &r {
        d += s.docs;
        raw += s.raw_bytes;
        fb += s.file_bytes;
        rd += s.raw_docs;
    }
    println!("packed {} files: {} docs, raw {} -> {} ({:.1}x), {} stored raw, {:.0}s", r.len(), d, mb(raw), mb(fb), raw as f64 / fb.max(1) as f64, rd, t.elapsed().as_secs_f64());
    Ok(0)
}

/// copy into the store under a temporary name, sync, compare, rename; never over an existing file
fn move_in(src: &Path, dest: &Path) -> Result<()> {
    if dest.exists() {
        bail!("{} exists in the store", dest.display());
    }
    fs::create_dir_all(dest.parent().unwrap())?;
    let tmp = dest.with_extension("tvlt.part");
    if tmp.exists() {
        bail!("{} is in the way (an earlier move stopped half way): it needs Filip to remove it", tmp.display());
    }
    fs::copy(src, &tmp)?;
    fs::File::open(&tmp)?.sync_all()?;
    let a = fs::read(src)?;
    let b = fs::read(&tmp)?;
    if a != b {
        bail!("copy of {} differs from the staged file; {} left for inspection", src.display(), tmp.display());
    }
    fs::rename(&tmp, dest)?;
    if let Some(p) = dest.parent() {
        fs::File::open(p)?.sync_all()?;
    }
    fs::remove_file(src)?;
    Ok(())
}

fn dir_size(p: &Path) -> u64 {
    layout::store_files(p).unwrap_or_default().iter().filter_map(|f| fs::metadata(f).ok()).map(|m| m.len()).sum()
}

fn free_bytes(p: &Path) -> Option<u64> {
    let out = std::process::Command::new("df").arg("-B1").arg("--output=avail").arg(p).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().nth(1)?.trim().parse().ok()
}

fn promote(a: &Args) -> Result<i32> {
    let stage = a.path("stage", STAGE);
    let store = a.path("store", STORE);
    let files = layout::store_files(&stage)?;
    if files.is_empty() {
        println!("nothing staged in {}", stage.display());
        return Ok(0);
    }
    let staged: u64 = files.iter().map(|f| fs::metadata(f).map(|m| m.len()).unwrap_or(0)).sum();
    if staged > STORE_LIMIT {
        bail!("{} staged, more than one move may add ({}): stopped, nothing moved", mb(staged), mb(STORE_LIMIT));
    }
    let free = free_bytes(store.parent().unwrap_or(Path::new("/"))).unwrap_or(0);
    if free < staged * 3 + 5_000_000_000 {
        bail!("only {} free on the store's disk for {}: stopped, nothing moved", mb(free), mb(staged));
    }
    println!("checking and moving {} files ({}) into {}", files.len(), mb(staged), store.display());
    for f in &files {
        let rel = f.strip_prefix(&stage)?;
        let dest = store.join(rel);
        let r = Reader::open(f)?;
        let n = r.verify(|_, _| {})?;
        move_in(f, &dest)?;
        // and once more where it now lives
        let n2 = Reader::open(&dest)?.verify(|_, _| {})?;
        if n != n2 {
            bail!("{} reads back {n2} documents, {n} before the move", dest.display());
        }
        println!("  {} ({} docs) in the store", rel.display(), n);
    }
    Ok(0)
}

fn verify(a: &Args) -> Result<i32> {
    let store = a.path("store", STORE);
    let mut files = Vec::new();
    if a.pos.is_empty() {
        files = layout::store_files(&store)?;
    } else {
        for p in &a.pos {
            let p = PathBuf::from(p);
            if p.is_dir() {
                files.extend(layout::store_files(&p)?);
            } else {
                files.push(p);
            }
        }
    }
    if files.is_empty() {
        println!("no vault files found");
        return Ok(1);
    }
    let t = Instant::now();
    let (mut ok, mut bad, mut docs, mut raw, mut size, mut rawm) = (0, 0, 0u64, 0u64, 0u64, 0u64);
    for f in &files {
        let ft = Instant::now();
        let r = Reader::open(f).and_then(|r| {
            let mut rb = 0u64;
            let n = r.verify(|e, _| {
                rb += e.len;
            })?;
            let nraw = r.entries.iter().filter(|e| e.method == file::M_RAW).count() as u64;
            Ok((n, rb, r.size, nraw))
        });
        match r {
            Ok((n, rb, sz, nraw)) => {
                ok += 1;
                docs += n;
                raw += rb;
                size += sz;
                rawm += nraw;
                println!("ok    {}  {} docs  {} -> {}  {:.1}s", f.display(), n, mb(rb), mb(sz), ft.elapsed().as_secs_f64());
            }
            Err(e) => {
                bad += 1;
                println!("FAIL  {}  {e:#}", f.display());
            }
        }
    }
    println!(
        "{} files ok, {} FAILED; {} documents, raw {} in {} ({:.1}x), {} stored as they are; {:.0}s",
        ok,
        bad,
        docs,
        mb(raw),
        mb(size),
        raw as f64 / size.max(1) as f64,
        rawm,
        t.elapsed().as_secs_f64()
    );
    Ok(if bad == 0 { 0 } else { 1 })
}

/// the day an entry belongs to: spool files by their folder, archive documents by the date in their id
fn entry_day(e: &file::Entry) -> Option<String> {
    let rel = String::from_utf8_lossy(&e.meta.relpath);
    if rel.len() > 11 && layout::is_day(&rel[..10]) && rel.as_bytes()[10] == b'/' {
        return Some(rel[..10].to_string());
    }
    if e.meta.kind == "horse" {
        return None;
    }
    layout::date_in(&String::from_utf8_lossy(&e.meta.docid)).map(|s| s.to_string())
}

fn export(a: &Args) -> Result<i32> {
    let dest = PathBuf::from(a.pos.first().context("export DEST")?);
    let store = a.path("store", STORE);
    let (day, id, kind) = (a.get("day"), a.get("id"), a.get("kind"));
    if day.is_none() && id.is_none() && kind.is_none() && !a.has("all") {
        bail!("say what: --day D, --id ID, --kind K, or --all");
    }
    let want = |e: &file::Entry| -> bool {
        day.is_none_or(|d| entry_day(e).as_deref() == Some(d)) && id.is_none_or(|i| e.meta.docid == i.as_bytes()) && kind.is_none_or(|k| e.meta.kind == k)
    };
    let t = Instant::now();
    let (mut n, mut bytes) = (0u64, 0u64);
    for f in layout::store_files(&store)? {
        let r = Reader::open(&f)?;
        for (bi, b) in r.blocks.iter().enumerate() {
            let es = &r.entries[b.first as usize..(b.first + b.ndocs) as usize];
            let Some(last) = es.iter().rposition(&want) else { continue };
            let mut k = 0usize;
            r.each_in_block(bi, |e, body| {
                if want(e) {
                    let rel = String::from_utf8_lossy(&e.meta.relpath).into_owned();
                    if rel.starts_with('/') || rel.split('/').any(|c| c == ".." || c.is_empty()) {
                        bail!("odd path in the store: {rel}");
                    }
                    let p = dest.join(&rel);
                    if p.exists() {
                        bail!("{} exists; export into an empty folder", p.display());
                    }
                    fs::create_dir_all(p.parent().unwrap())?;
                    fs::write(&p, body)?;
                    let mt = e.meta.mtime_ns;
                    let when = if mt >= 0 {
                        std::time::UNIX_EPOCH + std::time::Duration::from_nanos(mt as u64)
                    } else {
                        std::time::UNIX_EPOCH - std::time::Duration::from_nanos(mt.unsigned_abs())
                    };
                    fs::File::options().write(true).open(&p)?.set_times(fs::FileTimes::new().set_modified(when))?;
                    n += 1;
                    bytes += body.len() as u64;
                }
                k += 1;
                Ok(k <= last)
            })?;
        }
    }
    println!("exported {n} files ({}) to {} in {:.0}s", mb(bytes), dest.display(), t.elapsed().as_secs_f64());
    Ok(if n > 0 { 0 } else { 1 })
}

fn info_field<'a>(info: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let i = info.find(&pat)? + pat.len();
    let rest = &info[i..];
    if let Some(r) = rest.strip_prefix('"') {
        Some(&r[..r.find('"')?])
    } else {
        Some(&rest[..rest.find([',', '}'])?])
    }
}

fn ranges(days: &[i64]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < days.len() {
        let mut j = i;
        while j + 1 < days.len() && days[j + 1] == days[j] + 1 {
            j += 1;
        }
        let a = utc_day(days[i] * 86400);
        out.push(if i == j { a } else { format!("{a}..{} ({} days)", utc_day(days[j] * 86400), j - i + 1) });
        i = j + 1;
    }
    out.join(", ")
}

fn status(a: &Args) -> Result<i32> {
    let store = a.path("store", STORE);
    let spool = a.path("spool", SPOOL);
    let files = layout::store_files(&store)?;
    println!("store {}: {} files, {} on disk", store.display(), files.len(), mb(dir_size(&store)));
    let mut by_src: BTreeMap<String, (u64, u64, u64, u64)> = BTreeMap::new(); // files, docs, raw, size
    let mut by_kind: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut ids: BTreeMap<String, std::collections::HashSet<Vec<u8>>> = BTreeMap::new();
    let mut cal_days: BTreeSet<i64> = BTreeSet::new();
    let mut spool_days: BTreeMap<String, String> = BTreeMap::new();
    let (mut rawm, mut newest) = (0u64, (0i64, String::new()));
    for f in &files {
        let r = match Reader::open(f) {
            Ok(r) => r,
            Err(e) => {
                println!("  UNREADABLE {}: {e:#}", f.display());
                continue;
            }
        };
        let rel = f.strip_prefix(&store).unwrap_or(f).to_string_lossy().into_owned();
        let src = rel.split('/').next().unwrap_or("").to_string();
        let raw: u64 = r.entries.iter().map(|e| e.len).sum();
        let s = by_src.entry(src.clone()).or_default();
        s.0 += 1;
        s.1 += r.entries.len() as u64;
        s.2 += raw;
        s.3 += r.size;
        for e in &r.entries {
            let k = by_kind.entry(e.meta.kind.clone()).or_default();
            k.0 += 1;
            k.1 += e.len;
            ids.entry(e.meta.kind.clone()).or_default().insert(e.meta.docid.clone());
            if e.method == file::M_RAW {
                rawm += 1;
            }
            if e.meta.kind == "cal" && src == "archive" {
                if let Some(d) = day_secs(&String::from_utf8_lossy(&e.meta.docid)) {
                    cal_days.insert(d / 86400);
                }
            }
        }
        if src == "spool" {
            if let Some(d) = info_field(&r.info, "day") {
                spool_days.insert(d.to_string(), r.info.clone());
            }
        }
        if let Ok(m) = fs::metadata(f).and_then(|m| m.modified()) {
            let s = m.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
            if s > newest.0 {
                newest = (s, rel.clone());
            }
        }
    }
    println!("{:<10} {:>6} {:>10} {:>10} {:>9} {:>7}", "part", "files", "docs", "raw", "stored", "ratio");
    for (k, (nf, nd, raw, sz)) in &by_src {
        println!("{:<10} {:>6} {:>10} {:>10} {:>9} {:>6.0}x", k, nf, nd, mb(*raw), mb(*sz), *raw as f64 / (*sz).max(1) as f64);
    }
    println!("{:<10} {:>10} {:>10} {:>10}", "kind", "docs", "ids", "raw");
    for (k, (nd, raw)) in &by_kind {
        println!("{:<10} {:>10} {:>10} {:>10}", k, nd, ids.get(k).map(|s| s.len()).unwrap_or(0), mb(*raw));
    }
    println!("(docs = every saved body, snapshots included; ids = distinct documents)");
    println!("documents stored as they are (not JSON this format can give back): {rawm}");
    if let (Some(&a0), Some(&a1)) = (cal_days.iter().next(), cal_days.iter().last()) {
        let miss: Vec<i64> = (a0..=a1).filter(|d| !cal_days.contains(d)).collect();
        println!(
            "PC download: calendar days {}..{}, {} days{}",
            utc_day(a0 * 86400),
            utc_day(a1 * 86400),
            cal_days.len(),
            if miss.is_empty() { String::new() } else { format!(", missing {}", ranges(&miss)) }
        );
    }
    // the spool: packed days, days still waiting, gaps
    let today = now_secs().div_euclid(86400);
    let mut waiting = Vec::new();
    let mut open_days = Vec::new();
    let today_s = utc_day(now_secs());
    if let Ok(rd) = fs::read_dir(&spool) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if layout::is_day(&n) && e.path().is_dir() && !spool_days.contains_key(&n) {
                if n >= today_s {
                    open_days.push(n);
                } else {
                    waiting.push(n);
                }
            }
        }
    }
    waiting.sort();
    open_days.sort();
    let mut all: Vec<i64> = spool_days.keys().chain(waiting.iter()).chain(open_days.iter()).filter_map(|d| day_secs(d)).map(|s| s / 86400).collect();
    all.sort();
    all.dedup();
    if let Some(&first) = all.first() {
        let miss: Vec<i64> = (first..today).filter(|d| !all.contains(d)).collect();
        println!(
            "spool: {} days packed{}{}{}",
            spool_days.len(),
            if open_days.is_empty() { String::new() } else { format!(", being written: {}", open_days.join(", ")) },
            if waiting.is_empty() { String::new() } else { format!(", closed but NOT YET PACKED: {}", waiting.join(", ")) },
            if miss.is_empty() { ", no missing days".into() } else { format!(", MISSING days: {}", ranges(&miss)) }
        );
        for (d, info) in spool_days.iter().rev().take(7) {
            println!(
                "  {d}: {} requests, {} new bodies, {} unchanged, {} not 200, first {} last {}, longest pause {} s from {}",
                info_field(info, "lines").unwrap_or("?"),
                info_field(info, "bodies").unwrap_or("?"),
                info_field(info, "same").unwrap_or("?"),
                info_field(info, "not_200").unwrap_or("?"),
                info_field(info, "first").unwrap_or("?"),
                info_field(info, "last").unwrap_or("?"),
                info_field(info, "max_gap_s").unwrap_or("?"),
                info_field(info, "max_gap_from").unwrap_or("?")
            );
        }
        if let Some(&a1) = cal_days.iter().last() {
            if first > a1 + 1 {
                println!("  not covered between the PC download and the spool: {}", ranges(&(a1 + 1..first).collect::<Vec<_>>()));
            }
        }
    } else {
        println!("spool: nothing packed yet");
    }
    if newest.0 > 0 {
        println!("last write: {} ({})", spoolidx::fmt_t(newest.0), newest.1);
    }
    Ok(0)
}

/// The timer's job. A spool day is closed once its UTC date has passed, it is past 00:30 UTC the next
/// day, and its index has not changed for 10 minutes.
fn nightly(a: &Args) -> Result<i32> {
    let spool = a.path("spool", SPOOL);
    let store = a.path("store", STORE);
    let stage = a.path("stage", STAGE);
    let dry = a.has("dry");
    let now = now_secs();
    let today = utc_day(now);
    let mut days = Vec::new();
    for e in fs::read_dir(&spool)?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if layout::is_day(&n) && e.path().is_dir() {
            days.push(n);
        }
    }
    days.sort();
    let (mut failed, mut handled) = (0, 0);
    for d in &days {
        let Some(ds) = day_secs(d) else { continue };
        if *d >= today || now < ds + 86400 + 1800 {
            continue;
        }
        let ddir = spool.join(d);
        let idx = ddir.join("index.jsonl");
        if let Ok(m) = layout::mtime_ns(&idx) {
            if m / 1_000_000_000 > now - 600 {
                println!("{d}: index changed in the last 10 minutes, left for the next run");
                continue;
            }
        }
        let rel = format!("spool/{}/{d}.tvlt", &d[..4]);
        let in_store = store.join(&rel);
        handled += 1;
        if dry {
            println!("{d}: would {}pack, move in and tar", if in_store.exists() { "not " } else { "" });
            continue;
        }
        let r = (|| -> Result<()> {
            if !in_store.exists() {
                let staged = stage.join(&rel);
                if !staged.exists() {
                    let g = layout::scan_spool_day(&spool, d)?;
                    let t = Instant::now();
                    fs::create_dir_all(staged.parent().unwrap())?;
                    let s = file::write_file(&staged, &g.inputs, Opts::BEST, &g.info)?;
                    print_summary(&rel, &s, t.elapsed().as_secs_f64());
                }
                // the store grows by a spool day a night; what must not happen is the root disk filling up
                let sz = fs::metadata(&staged)?.len();
                let free = free_bytes(store.parent().unwrap_or(Path::new("/"))).unwrap_or(0);
                if free < sz + NIGHTLY_MIN_FREE {
                    bail!("only {} free on the store's disk (keeps {} free): left in the stage", mb(free), mb(NIGHTLY_MIN_FREE));
                }
                Reader::open(&staged)?.verify(|_, _| {})?;
                move_in(&staged, &in_store)?;
                Reader::open(&in_store)?.verify(|_, _| {})?;
                println!("{d}: in the store ({rel})");
            }
            tar_day(&spool, d)?;
            Ok(())
        })();
        if let Err(e) = r {
            failed += 1;
            eprintln!("{d}: FAILED: {e:#}");
        }
    }
    if handled == 0 {
        println!("no closed spool day waiting (open: {})", days.iter().filter(|d| **d >= today).cloned().collect::<Vec<_>>().join(", "));
    }
    // the plain copies are kept 30 days
    for e in fs::read_dir(&spool)?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if let Some(d) = n.strip_suffix(".tar.zst") {
            if let Some(s) = day_secs(d) {
                let packed = store.join(format!("spool/{}/{d}.tvlt", &d[..4])).exists();
                if s + 31 * 86400 < now && packed && !spool.join(d).exists() {
                    if dry {
                        println!("{n}: would remove (older than 30 days)");
                    } else {
                        fs::remove_file(e.path())?;
                        println!("{n}: removed (older than 30 days)");
                    }
                }
            }
        }
    }
    Ok(if failed == 0 { 0 } else { 1 })
}

/// <day>/ → <day>.tar.zst beside it, checked file by file against the folder, then the folder removed
fn tar_day(spool: &Path, d: &str) -> Result<()> {
    let ddir = spool.join(d);
    if !ddir.exists() {
        return Ok(());
    }
    let out = spool.join(format!("{d}.tar.zst"));
    let tmp = spool.join(format!("{d}.tar.zst.tmp"));
    if out.exists() {
        bail!("{} exists but so does the folder: left for a person to look at", out.display());
    }
    let st = std::process::Command::new("sh")
        .arg("-c")
        .arg("tar -C \"$1\" --sort=name --format=posix --pax-option=delete=atime,delete=ctime -cf - \"$2\" | zstd -q -19 --long=27 -T1 -o \"$3\"")
        .arg("sh")
        .arg(spool)
        .arg(d)
        .arg(&tmp)
        .status()?;
    if !st.success() {
        let _ = fs::remove_file(&tmp);
        bail!("tar | zstd failed");
    }
    // read the archive back and compare every file with the folder
    let mut files = Vec::new();
    walk_files(&ddir, spool, &mut files)?;
    let want: BTreeSet<String> = files.into_iter().collect();
    let dec = zstd::stream::Decoder::new(fs::File::open(&tmp)?)?;
    let mut ar = tar::Archive::new(dec);
    let mut seen = BTreeSet::new();
    for ent in ar.entries()? {
        let mut ent = ent?;
        if ent.header().entry_type().is_dir() {
            continue;
        }
        let p = ent.path()?.to_string_lossy().into_owned();
        let mut b = Vec::new();
        std::io::Read::read_to_end(&mut ent, &mut b)?;
        if fs::read(spool.join(&p))? != b {
            bail!("{p} differs in the tar");
        }
        seen.insert(p);
    }
    if seen != want {
        bail!("the tar holds {} files, the folder {}", seen.len(), want.len());
    }
    fs::rename(&tmp, &out)?;
    fs::remove_dir_all(&ddir)?;
    println!("{d}: folder kept as {} ({} files) for 30 days", out.display(), seen.len());
    Ok(())
}

fn walk_files(dir: &Path, base: &Path, out: &mut Vec<String>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        if e.file_type()?.is_dir() {
            walk_files(&p, base, out)?;
        } else {
            out.push(p.strip_prefix(base)?.to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// bench OPTS OUT FILES|@LIST: pack loose files into one block (for measuring ideas)
fn bench(a: &Args) -> Result<i32> {
    let o = parse_opts(&a.pos[0])?;
    let out = PathBuf::from(&a.pos[1]);
    let mut files: Vec<PathBuf> = Vec::new();
    for x in &a.pos[2..] {
        if let Some(l) = x.strip_prefix('@') {
            for line in fs::read_to_string(l)?.lines() {
                if !line.is_empty() {
                    files.push(PathBuf::from(line));
                }
            }
        } else {
            files.push(PathBuf::from(x));
        }
    }
    let mut inputs = Vec::new();
    for f in &files {
        let kind = f.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let docid = f.file_stem().context("no name")?.to_string_lossy().as_bytes().to_vec();
        let mt = layout::mtime_ns(f)?;
        let rel = format!("{}/{}", kind, f.file_name().unwrap().to_string_lossy());
        inputs.push(Input { meta: Meta { kind, docid, relpath: rel.into_bytes(), fetch_ns: mt, mtime_ns: mt }, src: Src::File(f.clone()), block: 0, index: false });
    }
    let t = Instant::now();
    let _ = fs::remove_file(&out);
    let s = file::write_file(&out, &inputs, o, "")?;
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{} docs  raw {}  file {}  ratio {:.1}x  raw-fallback {} ({} B)  {:.1}s ({:.1} MB/s)",
        s.docs,
        s.raw_bytes,
        s.file_bytes,
        s.raw_bytes as f64 / s.file_bytes as f64,
        s.raw_docs,
        s.raw_docs_bytes,
        secs,
        s.raw_bytes as f64 / 1e6 / secs
    );
    Ok(0)
}
