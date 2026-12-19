//! What goes into which vault file: the PC download (cal/ games/ races/ horses/) and spool days.

use crate::file::{Input, Meta, Src};
use crate::json::{self, Interner, V};
use crate::spoolidx;
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub struct Group {
    /// path inside the store, e.g. archive/2014.tvlt
    pub rel: String,
    pub info: String,
    pub inputs: Vec<Input>,
}

pub fn mtime_ns(p: &Path) -> Result<i64> {
    let m = fs::metadata(p)?;
    let t = m.modified()?;
    Ok(match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i64,
        Err(e) => -(e.duration().as_nanos() as i64),
    })
}

/// the first YYYY-MM-DD in a name
pub fn date_in(s: &str) -> Option<&str> {
    let b = s.as_bytes();
    if b.len() < 10 {
        return None;
    }
    for i in 0..=b.len() - 10 {
        let w = &b[i..i + 10];
        if w[4] == b'-' && w[7] == b'-' && w.iter().enumerate().all(|(j, c)| j == 4 || j == 7 || c.is_ascii_digit()) {
            let before_ok = i == 0 || !b[i - 1].is_ascii_digit();
            let after_ok = i + 10 == b.len() || !b[i + 10].is_ascii_digit();
            if before_ok && after_ok {
                return Some(&s[i..i + 10]);
            }
        }
    }
    None
}

fn sorted_files(dir: &Path) -> Result<Vec<String>> {
    let mut v = Vec::new();
    for e in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let e = e?;
        if e.file_type()?.is_file() {
            v.push(e.file_name().into_string().map_err(|n| anyhow::anyhow!("odd file name {n:?}"))?);
        } else {
            bail!("{} holds something that is not a file: {:?}", dir.display(), e.file_name());
        }
    }
    v.sort();
    Ok(v)
}

pub const HORSE_FILE_SPAN: u64 = 100_000;
/// bodies per spool block (a day is about 150-400 MB; one block keeps every snapshot predicted from the one before)
pub const SPOOL_BLOCK: u64 = 1_000_000_000;
pub const HORSE_BLOCK_SPAN: u64 = 25_000;

/// The PC download: cal/<date>.json, games/<id>.json, races/<id>.json, horses/<id>.json.
/// One file per year for cal+games+races (a block per quarter), one per 100,000 horse ids (a block per 25,000).
pub fn scan_import(root: &Path) -> Result<Vec<Group>> {
    // (year) -> (date, kind order, name) -> input
    let mut years: BTreeMap<String, Vec<(String, u8, String, Input)>> = BTreeMap::new();
    let mut misc: Vec<Input> = Vec::new();
    for (folder, kind, ko) in [("cal", "cal", 0u8), ("games", "game", 1), ("races", "race", 2)] {
        let dir = root.join(folder);
        if !dir.exists() {
            continue;
        }
        for name in sorted_files(&dir)? {
            let p = dir.join(&name);
            let mt = mtime_ns(&p)?;
            let stem = name.strip_suffix(".json").unwrap_or(&name).to_string();
            let meta = Meta { kind: kind.into(), docid: stem.clone().into_bytes(), relpath: format!("{folder}/{name}").into_bytes(), fetch_ns: mt, mtime_ns: mt };
            let date = date_in(&stem).map(|s| s.to_string());
            let ok = date.as_ref().is_some_and(|d| match kind {
                "cal" => stem == *d,
                "race" => stem.starts_with(d.as_str()),
                _ => true,
            });
            match (date, ok) {
                (Some(d), true) => {
                    let q = (d[5..7].parse::<u32>().unwrap_or(1).clamp(1, 12) - 1) / 3;
                    let inp = Input { meta, src: Src::File(p), block: q, index: false };
                    years.entry(d[..4].to_string()).or_default().push((d, ko, name, inp));
                }
                _ => misc.push(Input { meta, src: Src::File(p), block: 0, index: false }),
            }
        }
    }
    let mut groups = Vec::new();
    for (y, mut v) in years {
        v.sort_by(|a, b| (&a.0, a.1, &a.2).cmp(&(&b.0, b.1, &b.2)));
        let from = v.first().map(|x| x.0.clone()).unwrap_or_default();
        let to = v.last().map(|x| x.0.clone()).unwrap_or_default();
        let info = format!("{{\"source\":\"pc-download\",\"what\":\"cal+games+races\",\"year\":\"{y}\",\"from\":\"{from}\",\"to\":\"{to}\"}}");
        groups.push(Group { rel: format!("archive/{y}.tvlt"), info, inputs: v.into_iter().map(|x| x.3).collect() });
    }
    let hdir = root.join("horses");
    if hdir.exists() {
        let mut ranges: BTreeMap<u64, Vec<(u64, Input)>> = BTreeMap::new();
        for name in sorted_files(&hdir)? {
            let p = hdir.join(&name);
            let mt = mtime_ns(&p)?;
            let stem = name.strip_suffix(".json").unwrap_or(&name).to_string();
            let meta = Meta { kind: "horse".into(), docid: stem.clone().into_bytes(), relpath: format!("horses/{name}").into_bytes(), fetch_ns: mt, mtime_ns: mt };
            match stem.parse::<u64>() {
                Ok(id) if id.to_string() == stem => {
                    let lo = id / HORSE_FILE_SPAN * HORSE_FILE_SPAN;
                    ranges.entry(lo).or_default().push((id, Input { meta, src: Src::File(p), block: ((id - lo) / HORSE_BLOCK_SPAN) as u32, index: false }));
                }
                _ => misc.push(Input { meta, src: Src::File(p), block: 0, index: false }),
            }
        }
        for (lo, mut v) in ranges {
            v.sort_by_key(|x| x.0);
            let hi = lo + HORSE_FILE_SPAN - 1;
            let info = format!("{{\"source\":\"pc-download\",\"what\":\"horses\",\"ids\":\"{lo}-{hi}\"}}");
            groups.push(Group { rel: format!("horses/{lo:06}-{hi:06}.tvlt"), info, inputs: v.into_iter().map(|x| x.1).collect() });
        }
    }
    if !misc.is_empty() {
        groups.push(Group { rel: "archive/misc.tvlt".into(), info: "{\"source\":\"pc-download\",\"what\":\"names without a date or id\"}".into(), inputs: misc });
    }
    Ok(groups)
}

pub fn is_day(s: &str) -> bool {
    s.len() == 10 && date_in(s) == Some(s)
}

fn walk(dir: &Path, base: &Path, out: &mut Vec<String>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let ft = e.file_type()?;
        if ft.is_dir() {
            walk(&p, base, out)?;
        } else if ft.is_file() {
            out.push(p.strip_prefix(base)?.to_string_lossy().into_owned());
        } else {
            bail!("{} is neither file nor folder", p.display());
        }
    }
    Ok(())
}

/// One closed spool day: every body its index names (in index order), any other file in the folder
/// (kind _extra), and index.jsonl last (kind _index, coded against the bodies).
pub fn scan_spool_day(spool: &Path, day: &str) -> Result<Group> {
    let ddir = spool.join(day);
    let idx_path = ddir.join("index.jsonl");
    let text = fs::read(&idx_path).with_context(|| format!("reading {}", idx_path.display()))?;
    let mut keys = Interner::default();
    let mut inputs = Vec::new();
    let mut named: HashSet<String> = HashSet::new();
    let (mut lines, mut bodies, mut same, mut errors, mut odd) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut first, mut last) = (String::new(), String::new());
    let (mut prev_t, mut max_gap, mut gap_at) = (None::<i64>, 0i64, String::new());
    let (mut block, mut block_bytes) = (0u32, 0u64);
    for line in text.split(|&c| c == b'\n') {
        if line.is_empty() {
            continue;
        }
        lines += 1;
        let Some(d) = json::parse(line, &mut keys) else {
            odd += 1;
            continue;
        };
        let s = |k: &[u8]| match d.root.get(k) {
            Some(V::Str(x)) => Some(String::from_utf8_lossy(x).into_owned()),
            _ => None,
        };
        let t = s(b"t").unwrap_or_default();
        if first.is_empty() {
            first = t.clone();
        }
        last = t.clone();
        if let Some(ts) = spoolidx::parse_t(t.as_bytes()) {
            if let Some(p) = prev_t {
                if ts - p > max_gap {
                    max_gap = ts - p;
                    gap_at = spoolidx::fmt_t(p);
                }
            }
            prev_t = Some(ts);
        }
        if !matches!(d.root.get(b"status"), Some(V::Int(200))) {
            errors += 1;
        }
        if s(b"same_as").is_some() {
            same += 1;
        }
        let Some(file) = s(b"file") else { continue };
        let p = spool.join(&file);
        if !file.starts_with(&format!("{day}/")) || file.contains("..") || !p.is_file() || named.contains(&file) {
            odd += 1;
            continue;
        }
        named.insert(file.clone());
        bodies += 1;
        let fetch = spoolidx::parse_t(t.as_bytes()).map(|x| x * 1_000_000_000);
        let mt = mtime_ns(&p)?;
        // a block holds at most about SPOOL_BLOCK bytes of bodies (memory while packing stays bounded)
        let sz = fs::metadata(&p)?.len();
        if block_bytes > 0 && block_bytes + sz > SPOOL_BLOCK {
            block += 1;
            block_bytes = 0;
        }
        block_bytes += sz;
        inputs.push(Input {
            meta: Meta {
                kind: s(b"kind").unwrap_or_else(|| "_unknown".into()),
                docid: s(b"id").unwrap_or_default().into_bytes(),
                relpath: file.clone().into_bytes(),
                fetch_ns: fetch.unwrap_or(mt),
                mtime_ns: mt,
            },
            src: Src::File(p),
            block,
            index: false,
        });
    }
    let mut all = Vec::new();
    walk(&ddir, spool, &mut all)?;
    all.sort();
    let mut extra = 0u64;
    for rel in all {
        if rel == format!("{day}/index.jsonl") || named.contains(&rel) {
            continue;
        }
        let p = spool.join(&rel);
        let mt = mtime_ns(&p)?;
        extra += 1;
        inputs.push(Input { meta: Meta { kind: "_extra".into(), docid: rel.clone().into_bytes(), relpath: rel.into_bytes(), fetch_ns: mt, mtime_ns: mt }, src: Src::File(p), block: block + 1, index: false });
    }
    let mt = mtime_ns(&idx_path)?;
    inputs.push(Input {
        meta: Meta { kind: "_index".into(), docid: b"index".to_vec(), relpath: format!("{day}/index.jsonl").into_bytes(), fetch_ns: mt, mtime_ns: mt },
        src: Src::Mem(text),
        block: block + 2,
        index: true,
    });
    let info = format!(
        "{{\"source\":\"spool\",\"day\":\"{day}\",\"lines\":{lines},\"bodies\":{bodies},\"same\":{same},\"not_200\":{errors},\"odd_lines\":{odd},\"extra_files\":{extra},\"first\":\"{first}\",\"last\":\"{last}\",\"max_gap_s\":{max_gap},\"max_gap_from\":\"{gap_at}\"}}"
    );
    Ok(Group { rel: format!("spool/{}/{day}.tvlt", &day[..4]), info, inputs })
}

/// every file below a store folder that ends in .tvlt, sorted
pub fn store_files(store: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    if !store.exists() {
        return Ok(out);
    }
    let mut all = Vec::new();
    walk(store, store, &mut all)?;
    for r in all {
        if r.ends_with(".tvlt") {
            out.push(store.join(r));
        }
    }
    out.sort();
    Ok(out)
}
