//! `travvault csv ID`: one race's or round's streck, odds and pools over time, as a plain table.
//!
//! Reads the game documents fetched on the race day and the days either side (UTC), from the store and
//! from spool day folders not packed yet, plus the index lines that say a fetch returned the same body
//! again (those rows carry same=1). Units: odds as ATG shows them (8.44), streck in percent, pools in kr.
//! age_s is Varnish's age of the answer (from the index line); the pools stood so at as_of_utc = t - age.

use crate::file::{Reader, M_INDEX};
use crate::json::{self, Interner, V};
use crate::layout;
use crate::spoolidx;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

struct Snap {
    t: i64,
    doc: String,
    rel: String,
    body: Vec<u8>,
}

fn int(v: Option<&V>) -> Option<i64> {
    match v {
        Some(V::Int(i)) => Some(*i),
        _ => None,
    }
}

fn path<'a>(v: &'a V, keys: &[&str]) -> Option<&'a V> {
    let mut c = v;
    for k in keys {
        c = c.get(k.as_bytes())?;
    }
    Some(c)
}

fn str_of(v: Option<&V>) -> String {
    match v {
        Some(V::Str(s)) => String::from_utf8_lossy(s).replace('"', "'"),
        _ => String::new(),
    }
}

fn cents(v: Option<i64>) -> String {
    v.map(|x| format!("{}.{:02}", x / 100, (x % 100).abs())).unwrap_or_default()
}

fn wanted(docid: &str, id: &str, date: &str, race: bool) -> bool {
    if race {
        // the per-race games of that race, and every round on that date (checked by content later)
        docid.ends_with(&format!("_{id}")) || docid.contains(&format!("_{date}_"))
    } else {
        docid == id
    }
}

pub fn run(store: &Path, spool: &Path, id: &str, out: Option<&str>) -> Result<i32> {
    let Some(date) = layout::date_in(id).map(|s| s.to_string()) else { bail!("{id}: no date in it") };
    let race = id.starts_with(&date);
    let d0 = spoolidx::parse_t(format!("{date}T00:00:00Z").as_bytes()).unwrap() / 86400;
    let days: Vec<String> = (d0 - 1..=d0 + 1)
        .map(|d| {
            let (y, m, dd) = spoolidx::civil_from_days(d);
            format!("{y:04}-{m:02}-{dd:02}")
        })
        .collect();
    let mut snaps: Vec<Snap> = Vec::new();
    let mut index_texts: Vec<Vec<u8>> = Vec::new();
    for day in &days {
        let f = store.join(format!("spool/{}/{day}.tvlt", &day[..4]));
        if f.exists() {
            let r = Reader::open(&f)?;
            for bi in 0..r.blocks.len() {
                let b = &r.blocks[bi];
                let es = &r.entries[b.first as usize..(b.first + b.ndocs) as usize];
                if !es.iter().any(|e| e.method == M_INDEX || (e.meta.kind == "game" && wanted(&String::from_utf8_lossy(&e.meta.docid), id, &date, race))) {
                    continue;
                }
                r.each_in_block(bi, |e, body| {
                    if e.method == M_INDEX {
                        index_texts.push(body.to_vec());
                    } else if e.meta.kind == "game" && wanted(&String::from_utf8_lossy(&e.meta.docid), id, &date, race) {
                        snaps.push(Snap { t: e.meta.fetch_ns / 1_000_000_000, doc: String::from_utf8_lossy(&e.meta.docid).into_owned(), rel: String::from_utf8_lossy(&e.meta.relpath).into_owned(), body: body.to_vec() });
                    }
                    Ok(true)
                })?;
            }
        } else if spool.join(day).join("index.jsonl").exists() {
            // not packed yet: read the spool folder itself
            let text = fs::read(spool.join(day).join("index.jsonl"))?;
            let mut keys = Interner::default();
            for line in text.split(|&c| c == b'\n') {
                let Some(d) = json::parse(line, &mut keys) else { continue };
                let (Some(V::Str(kind)), Some(V::Str(doc)), Some(V::Str(file)), Some(V::Str(t))) = (d.root.get(b"kind"), d.root.get(b"id"), d.root.get(b"file"), d.root.get(b"t")) else { continue };
                let doc = String::from_utf8_lossy(doc).into_owned();
                if &**kind == b"game" && wanted(&doc, id, &date, race) {
                    let rel = String::from_utf8_lossy(file).into_owned();
                    if rel.contains("..") {
                        continue;
                    }
                    if let Ok(body) = fs::read(spool.join(&rel)) {
                        snaps.push(Snap { t: spoolidx::parse_t(t).unwrap_or(0), doc, rel, body });
                    }
                }
            }
            index_texts.push(text);
        }
    }
    // fetches that returned the same body again
    let by_rel: HashMap<String, usize> = snaps.iter().enumerate().map(|(i, s)| (s.rel.clone(), i)).collect();
    let mut repeats: Vec<(i64, usize, Option<i64>)> = Vec::new();
    // Varnish's age of each answer: the snapshot shows the pools as of t - age (see "Collector")
    let mut ages: HashMap<String, i64> = HashMap::new();
    let mut keys = Interner::default();
    for text in &index_texts {
        for line in text.split(|&c| c == b'\n') {
            let Some(d) = json::parse(line, &mut keys) else { continue };
            let age = int(d.root.get(b"age"));
            if let (Some(V::Str(f)), Some(a)) = (d.root.get(b"file"), age) {
                ages.insert(String::from_utf8_lossy(f).into_owned(), a);
            }
            if let (Some(V::Str(sa)), Some(V::Str(t))) = (d.root.get(b"same_as"), d.root.get(b"t")) {
                if let Some(&i) = by_rel.get(&*String::from_utf8_lossy(sa)) {
                    repeats.push((spoolidx::parse_t(t).unwrap_or(0), i, age));
                }
            }
        }
    }
    let mut rows: Vec<(i64, String, String)> = Vec::new(); // t, sort key, line
    let mut parsed: Vec<Option<V>> = Vec::with_capacity(snaps.len());
    for s in &snaps {
        parsed.push(json::parse(&s.body, &mut keys).map(|d| d.root));
    }
    let emit = |t: i64, age: Option<i64>, s: &Snap, root: &V, same: bool, rows: &mut Vec<(i64, String, String)>| {
        let gtype = str_of(root.get(b"type"));
        let round_pool = int(path(root, &["pools", &gtype, "turnover"]));
        let Some(V::Arr(races)) = root.get(b"races") else { return };
        for r in races.iter() {
            let rid = str_of(r.get(b"id"));
            if race && rid != id {
                continue;
            }
            let win_pool = int(path(r, &["pools", "vinnare", "turnover"]));
            let place_pool = int(path(r, &["pools", "plats", "turnover"]));
            let pool_ts = str_of(path(r, &["pools", "vinnare", "timestamp"]));
            let Some(V::Arr(starts)) = r.get(b"starts") else { continue };
            for st in starts.iter() {
                let n = int(st.get(b"number")).unwrap_or(0);
                let scratched = matches!(st.get(b"scratched"), Some(V::Bool(true)));
                let line = format!(
                    "{},{},{},{},{},{},{},\"{}\",{},{},{},{},{},{},{},{},{}",
                    spoolidx::fmt_t(t),
                    age.map(|a| a.to_string()).unwrap_or_default(),
                    age.map(|a| spoolidx::fmt_t(t - a)).unwrap_or_default(),
                    s.doc,
                    same as u8,
                    rid,
                    n,
                    str_of(path(st, &["horse", "name"])),
                    scratched as u8,
                    cents(int(path(st, &["pools", &gtype, "betDistribution"]))),
                    cents(int(path(st, &["pools", "vinnare", "odds"]))),
                    cents(int(path(st, &["pools", "plats", "minOdds"]))),
                    cents(int(path(st, &["pools", "plats", "maxOdds"]))),
                    cents(win_pool),
                    cents(place_pool),
                    cents(round_pool),
                    pool_ts
                );
                rows.push((t, format!("{}|{}|{:03}", s.doc, rid, n), line));
            }
        }
    };
    for (i, s) in snaps.iter().enumerate() {
        if let Some(root) = &parsed[i] {
            emit(s.t, ages.get(&s.rel).copied(), s, root, false, &mut rows);
        }
    }
    for (t, i, age) in repeats {
        if let Some(root) = &parsed[i] {
            emit(t, age, &snaps[i], root, true, &mut rows);
        }
    }
    if rows.is_empty() {
        eprintln!("nothing found for {id} in the store or the spool ({})", days.join(", "));
        return Ok(1);
    }
    rows.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let mut w: Box<dyn Write> = match out {
        Some(p) => Box::new(fs::File::create(p)?),
        None => Box::new(std::io::stdout().lock()),
    };
    writeln!(w, "t_utc,age_s,as_of_utc,doc,same,race,start,horse,scratched,streck_pct,win_odds,place_min_odds,place_max_odds,win_pool_kr,place_pool_kr,round_pool_kr,pool_timestamp")?;
    for r in &rows {
        writeln!(w, "{}", r.2)?;
    }
    Ok(0)
}
