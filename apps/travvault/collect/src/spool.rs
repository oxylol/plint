//! The spool (the interface to the vault half, see .scratch/spec-travvault.md):
//!   <fetch date UTC>/<kind>/<id>/<YYYYMMDDTHHMMSSZ>.json   body exactly as ATG sent it (after gzip)
//!   <fetch date UTC>/index.jsonl                          one line per request
//! A body identical to the last one kept for the same id on the same UTC day is recorded as `same_as`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::timeutil::{utc_day, utc_stamp};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IndexLine {
    pub t: String,
    pub kind: String,
    pub id: String,
    pub url: String,
    pub status: u16,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub same_as: Option<String>,
    /// Varnish's Age header: the body is this many seconds older than `t`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub age: Option<u32>,
    /// What went wrong when there was no answer (status 0).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub err: Option<String>,
}

impl IndexLine {
    /// The file that holds this line's body (its own or the one it is the same as).
    pub fn body_file(&self) -> Option<&str> {
        self.file.as_deref().or(self.same_as.as_deref())
    }
}

pub fn sha256_hex(b: &[u8]) -> String {
    let d = Sha256::digest(b);
    let mut s = String::with_capacity(64);
    for x in d {
        s.push_str(&format!("{:02x}", x));
    }
    s
}

/// An id as a path component: ATG's ids are [A-Za-z0-9_-]; anything else is %-escaped.
pub fn safe_component(id: &str) -> String {
    let mut s = String::new();
    for (i, c) in id.chars().enumerate() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' || (c == '.' && i > 0) {
            s.push(c);
        } else {
            for b in c.to_string().bytes() {
                s.push_str(&format!("%{:02X}", b));
            }
        }
    }
    if s.is_empty() {
        s.push('_');
    }
    s
}

pub struct Spool {
    pub root: PathBuf,
}

pub struct Fetched<'a> {
    pub t: i64,
    pub kind: &'a str,
    pub id: &'a str,
    pub url: &'a str,
    pub status: u16,
    pub body: &'a [u8],
    pub age: Option<u32>,
    pub err: Option<String>,
}

impl Spool {
    pub fn new(root: &Path) -> Self {
        Spool { root: root.to_path_buf() }
    }

    /// Record one request. `prev` is (sha256, file) of the last body kept for this id.
    pub fn record(&self, f: &Fetched, prev: Option<(&str, &str)>) -> io::Result<IndexLine> {
        let day = utc_day(f.t);
        let ddir = self.root.join(&day);
        fs::create_dir_all(&ddir)?;
        let mut line = IndexLine {
            t: utc_stamp(f.t),
            kind: f.kind.to_string(),
            id: f.id.to_string(),
            url: f.url.to_string(),
            status: f.status,
            bytes: f.body.len() as u64,
            age: f.age,
            err: f.err.clone(),
            ..Default::default()
        };
        if f.status == 200 {
            let sha = sha256_hex(f.body);
            let same = match prev {
                Some((ps, pf)) if ps == sha && pf.starts_with(&format!("{day}/")) && self.root.join(pf).exists() => {
                    Some(pf.to_string())
                }
                _ => None,
            };
            if let Some(pf) = same {
                line.same_as = Some(pf);
            } else {
                let stamp = line.t.replace(['-', ':'], "");
                let dir_rel = format!("{day}/{}/{}", safe_component(f.kind), safe_component(f.id));
                fs::create_dir_all(self.root.join(&dir_rel))?;
                let mut rel = format!("{dir_rel}/{stamp}.json");
                let mut n = 1;
                while self.root.join(&rel).exists() {
                    rel = format!("{dir_rel}/{stamp}-{n}.json");
                    n += 1;
                }
                let full = self.root.join(&rel);
                let tmp = full.with_extension("json.tmp");
                {
                    let mut w = File::create(&tmp)?;
                    w.write_all(f.body)?;
                    w.sync_all()?;
                }
                fs::rename(&tmp, &full)?;
                line.file = Some(rel);
            }
            line.sha256 = Some(sha);
        }
        let mut s = serde_json::to_string(&line).map_err(io::Error::other)?;
        s.push('\n');
        let mut idx = OpenOptions::new().create(true).append(true).open(ddir.join("index.jsonl"))?;
        idx.write_all(s.as_bytes())?;
        idx.sync_data()?;
        Ok(line)
    }

    /// All index lines of a UTC day (empty if the folder is gone or was never there). Lines that do not parse are skipped.
    pub fn read_index(&self, day: &str) -> Vec<IndexLine> {
        let Ok(f) = File::open(self.root.join(day).join("index.jsonl")) else { return vec![] };
        BufReader::new(f)
            .lines()
            .map_while(Result::ok)
            .filter_map(|l| serde_json::from_str::<IndexLine>(&l).ok())
            .collect()
    }

    /// Remove half-written bodies (`*.tmp`) and bodies no index line names, in one day folder (the day being
    /// written; closed days belong to the vault half and are never touched).
    pub fn clean_day(&self, day: &str) -> usize {
        let named: std::collections::HashSet<String> =
            self.read_index(day).into_iter().filter_map(|l| l.file).collect();
        let mut removed = 0;
        let mut stack = vec![self.root.join(day)];
        while let Some(d) = stack.pop() {
            let Ok(rd) = fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                let Ok(rel) = p.strip_prefix(&self.root) else { continue };
                let rel = rel.to_string_lossy().to_string();
                let is_tmp = rel.ends_with(".tmp");
                let is_body = rel.ends_with(".json") && rel.matches('/').count() == 3;
                if is_tmp || (is_body && !named.contains(&rel)) {
                    if fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
        removed
    }
}
