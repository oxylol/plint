//! `status`: what the spool holds for a day and how the collector is doing. `check`: every index line against
//! its file (exists, sha256 matches, same_as points at a kept body with the same sha), and no body without a line.

use crate::spool::{sha256_hex, Spool};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

pub fn status(spool: &Path, state_dir: &Path, day: &str) -> String {
    let sp = Spool::new(spool);
    let lines = sp.read_index(day);
    let mut out = String::new();
    let mut by_status: BTreeMap<u16, u64> = BTreeMap::new();
    let mut by_kind: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new(); // requests, new, same
    let mut bytes_new = 0u64;
    let mut by_hour: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new(); // requests, bytes new, refusals
    let mut last_t = String::new();
    for l in &lines {
        *by_status.entry(l.status).or_default() += 1;
        let k = by_kind.entry(l.kind.clone()).or_default();
        k.0 += 1;
        let h = by_hour.entry(l.t.get(..13).unwrap_or("").to_string()).or_default();
        h.0 += 1;
        if l.file.is_some() {
            k.1 += 1;
            bytes_new += l.bytes;
            h.1 += l.bytes;
        }
        if l.same_as.is_some() {
            k.2 += 1;
        }
        if matches!(l.status, 403 | 429 | 500..=599) {
            h.2 += 1;
        }
        if l.status == 200 && l.t > last_t {
            last_t = l.t.clone();
        }
    }
    out += &format!("spool {} day {} (UTC): {} requests, {} new bodies, {:.1} MB new\n", spool.display(), day, lines.len(),
        by_kind.values().map(|k| k.1).sum::<u64>(), bytes_new as f64 / 1e6);
    out += &format!("last saved: {}\n", if last_t.is_empty() { "-" } else { &last_t });
    out += &format!("status codes: {}\n", by_status.iter().map(|(s, n)| format!("{s}:{n}")).collect::<Vec<_>>().join(" "));
    out += "kind        requests   new  same\n";
    for (k, (r, n, s)) in &by_kind {
        out += &format!("{k:<10} {r:>9} {n:>5} {s:>5}\n");
    }
    out += "hour (UTC)     requests  MB new  refused\n";
    for (h, (r, b, f)) in &by_hour {
        out += &format!("{h}  {r:>8} {:>7.1} {f:>8}\n", *b as f64 / 1e6);
    }
    if let Ok(b) = fs::read(state_dir.join("state.json")) {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) {
            let p = v.get("paused_until").and_then(|p| p.as_f64()).unwrap_or(0.0);
            let now = crate::timeutil::now() as f64;
            out += &format!(
                "collector: {} keys, {} careers known, {} stops so far{}\n",
                v.get("keys").and_then(|k| k.as_object()).map_or(0, |k| k.len()),
                v.get("careers").and_then(|k| k.as_object()).map_or(0, |k| k.len()),
                v.get("stops").and_then(|s| s.as_u64()).unwrap_or(0),
                if p > now { format!(", STOPPED until {}", crate::timeutil::local_hm(p as i64)) } else { String::new() }
            );
        }
    }
    if let Ok(b) = fs::read(state_dir.join("watchdog.json")) {
        out += &format!("watchdog: {}\n", String::from_utf8_lossy(&b));
    }
    out
}

/// Returns (lines checked, problems).
pub fn check(spool: &Path, day: &str) -> (usize, Vec<String>) {
    let sp = Spool::new(spool);
    let lines = sp.read_index(day);
    let mut problems = Vec::new();
    let mut sha_of: HashMap<String, String> = HashMap::new();
    let mut named: HashSet<String> = HashSet::new();
    let mut last_kept: HashMap<(String, String), String> = HashMap::new();
    for (i, l) in lines.iter().enumerate() {
        let n = i + 1;
        if l.status != 200 {
            if l.file.is_some() || l.same_as.is_some() {
                problems.push(format!("line {n}: status {} but names a body", l.status));
            }
            continue;
        }
        let Some(sha) = &l.sha256 else {
            problems.push(format!("line {n}: 200 without sha256"));
            continue;
        };
        match (&l.file, &l.same_as) {
            (Some(f), None) => {
                if !f.starts_with(&format!("{day}/")) {
                    problems.push(format!("line {n}: file {f} outside the day folder"));
                }
                match fs::read(spool.join(f)) {
                    Ok(b) => {
                        if b.len() as u64 != l.bytes {
                            problems.push(format!("line {n}: {f} is {} bytes, index says {}", b.len(), l.bytes));
                        }
                        if &sha256_hex(&b) != sha {
                            problems.push(format!("line {n}: {f} sha256 does not match"));
                        }
                    }
                    Err(e) => problems.push(format!("line {n}: {f} unreadable: {e}")),
                }
                sha_of.insert(f.clone(), sha.clone());
                named.insert(f.clone());
                last_kept.insert((l.kind.clone(), l.id.clone()), f.clone());
            }
            (None, Some(s)) => match sha_of.get(s) {
                Some(ks) if ks == sha => {
                    if last_kept.get(&(l.kind.clone(), l.id.clone())) != Some(s) {
                        problems.push(format!("line {n}: same_as {s} is not the last body kept for {}", l.id));
                    }
                }
                Some(_) => problems.push(format!("line {n}: same_as {s} has another sha256")),
                None => problems.push(format!("line {n}: same_as {s} names no earlier body of the day")),
            },
            _ => problems.push(format!("line {n}: 200 needs exactly one of file / same_as")),
        }
    }
    // bodies without a line
    let mut stack = vec![spool.join(day)];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(rel) = p.strip_prefix(spool) {
                let rel = rel.to_string_lossy().to_string();
                if rel.ends_with("index.jsonl") {
                    continue;
                }
                if !named.contains(&rel) {
                    problems.push(format!("{rel}: no index line names it"));
                }
            }
        }
    }
    (lines.len(), problems)
}
