//! The spool's index.jsonl, stored as what cannot be worked out from the bodies.
//!
//! A line (agent A's `IndexLine`, serde order) is
//!   {"t":"2026-12-19T12:40:30Z","kind":"game","id":"V4_..","url":"https://..","status":200,"bytes":136760,
//!    "sha256":"..","file":"2026-12-19/game/V4_../20261219T124034Z.json"}           (or "same_as":"<file>")
//!   optional "age":N and "err":"..".
//! For a `file` line kind, id, bytes, sha256 and file are those of the next body in the vault file; for a
//! `same_as` line they are those of an earlier body (stored as how far back); the url follows from kind and id.
//! So a line costs its time step, a flag word and, for same_as, a back reference. Any line that does not
//! come back exactly this way is stored as it is.

use crate::file::hex;
use crate::json::{self, Interner, V};
use crate::streams::*;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

pub struct Body<'a> {
    pub kind: &'a str,
    pub id: &'a [u8],
    pub relpath: &'a [u8],
    pub len: u64,
    pub sha: [u8; 32],
}

const F_STRUCT: u64 = 1;
const F_SHA: u64 = 2;
const F_FILE: u64 = 4;
const F_SAME: u64 = 8;
const F_AGE: u64 = 16;
const F_ERR: u64 = 32;
const L_KIND: u64 = 64; // kind written out
const L_ID: u64 = 128;
const L_URL: u64 = 256;
const L_BYTES: u64 = 512;
const L_SHA: u64 = 1024;
const L_FILE: u64 = 2048;
const L_SAME: u64 = 4096;

const BASE: &str = "https://www.atg.se/services/racinginfo/v1/api/";

pub fn url_for(kind: &str, id: &[u8]) -> Option<Vec<u8>> {
    let id = std::str::from_utf8(id).ok()?;
    let tail = match kind {
        "cal" => format!("calendar/day/{id}"),
        "game" => format!("games/{id}"),
        "race" => format!("races/{id}"),
        "comments" => format!("races/{id}/comments"),
        "start" => {
            let (race, n) = id.rsplit_once('_')?;
            format!("races/{race}/start/{n}")
        }
        _ => return None,
    };
    Some(format!("{BASE}{tail}").into_bytes())
}

/// "2026-12-19T12:40:30Z" ⇄ seconds since 1970
pub fn parse_t(t: &[u8]) -> Option<i64> {
    if t.len() != 20 || t[4] != b'-' || t[7] != b'-' || t[10] != b'T' || t[13] != b':' || t[16] != b':' || t[19] != b'Z' {
        return None;
    }
    let n = |a: usize, b: usize| -> Option<i64> { std::str::from_utf8(&t[a..b]).ok()?.parse().ok() };
    let (y, mo, d, h, mi, s) = (n(0, 4)?, n(5, 7)?, n(8, 10)?, n(11, 13)?, n(14, 16)?, n(17, 19)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 59 {
        return None;
    }
    let secs = days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + s;
    if fmt_t(secs).as_bytes() == t {
        Some(secs)
    } else {
        None
    }
}

pub fn fmt_t(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let r = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", r / 3600, (r / 60) % 60, r % 60)
}

pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn unhex(s: &[u8]) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let h = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        };
        out[i] = h(s[2 * i])? << 4 | h(s[2 * i + 1])?;
    }
    if hex(&out).as_bytes() == s {
        Some(out)
    } else {
        None
    }
}

#[derive(Default)]
struct Line {
    t: Vec<u8>,
    kind: Vec<u8>,
    id: Vec<u8>,
    url: Vec<u8>,
    status: i64,
    bytes: i64,
    sha256: Option<Vec<u8>>,
    file: Option<Vec<u8>>,
    same_as: Option<Vec<u8>>,
    age: Option<i64>,
    err: Option<Vec<u8>>,
}

fn write_line(l: &Line, out: &mut Vec<u8>) {
    let s = |out: &mut Vec<u8>, k: &str, v: &[u8], first: bool| {
        if !first {
            out.push(b',');
        }
        out.push(b'"');
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b"\":\"");
        out.extend_from_slice(v);
        out.push(b'"');
    };
    let n = |out: &mut Vec<u8>, k: &str, v: i64| {
        out.extend_from_slice(format!(",\"{k}\":{v}").as_bytes());
    };
    out.push(b'{');
    s(out, "t", &l.t, true);
    s(out, "kind", &l.kind, false);
    s(out, "id", &l.id, false);
    s(out, "url", &l.url, false);
    n(out, "status", l.status);
    n(out, "bytes", l.bytes);
    if let Some(x) = &l.sha256 {
        s(out, "sha256", x, false);
    }
    if let Some(x) = &l.file {
        s(out, "file", x, false);
    }
    if let Some(x) = &l.same_as {
        s(out, "same_as", x, false);
    }
    if let Some(x) = l.age {
        n(out, "age", x);
    }
    if let Some(x) = &l.err {
        s(out, "err", x, false);
    }
    out.push(b'}');
}

fn parse_line(b: &[u8], keys: &mut Interner) -> Option<Line> {
    let d = json::parse(b, keys)?;
    if d.style != json::STYLE_COMPACT || !d.pre.is_empty() || !d.post.is_empty() {
        return None;
    }
    let V::Obj(f) = &d.root else { return None };
    let mut l = Line::default();
    let st = |v: &V| match v {
        V::Str(s) => Some(s.to_vec()),
        _ => None,
    };
    let int = |v: &V| match v {
        V::Int(i) if *i >= 0 => Some(*i),
        _ => None,
    };
    for (k, v) in f.iter() {
        match &**k {
            b"t" => l.t = st(v)?,
            b"kind" => l.kind = st(v)?,
            b"id" => l.id = st(v)?,
            b"url" => l.url = st(v)?,
            b"status" => l.status = int(v)?,
            b"bytes" => l.bytes = int(v)?,
            b"sha256" => l.sha256 = Some(st(v)?),
            b"file" => l.file = Some(st(v)?),
            b"same_as" => l.same_as = Some(st(v)?),
            b"age" => l.age = Some(int(v)?),
            b"err" => l.err = Some(st(v)?),
            _ => return None,
        }
    }
    parse_t(&l.t)?;
    // the canonical line must be exactly the input (order, duplicates, spacing)
    let mut w = Vec::with_capacity(b.len());
    write_line(&l, &mut w);
    if w == b {
        Some(l)
    } else {
        None
    }
}

struct Out {
    flags: Vec<u8>,
    t: Vec<u8>,
    nums: Vec<u8>,
    strs: Vec<u8>,
    shas: Vec<u8>,
    raw: Vec<u8>,
}

/// Encode index.jsonl against the bodies (in the order their `file` lines appear).
pub fn encode(text: &[u8], bodies: &[Body]) -> Result<Vec<u8>> {
    let mut keys = Interner::default();
    let mut o = Out { flags: Vec::new(), t: Vec::new(), nums: Vec::new(), strs: Vec::new(), shas: Vec::new(), raw: Vec::new() };
    let lines: Vec<&[u8]> = text.split(|&c| c == b'\n').collect();
    // the last piece is what follows the last newline (empty when the file ends with one)
    let n = lines.len() - 1;
    let mut next = 0usize;
    let mut last_t = 0i64;
    let mut by_id: HashMap<(&str, &[u8]), usize> = HashMap::new();
    let mut kinds: Vec<Vec<u8>> = Vec::new();
    let mut nb = 0u64;
    for (li, line) in lines.iter().enumerate() {
        let is_tail = li == n;
        if is_tail && line.is_empty() {
            break;
        }
        let parsed = if is_tail { None } else { parse_line(line, &mut keys) };
        let Some(l) = parsed else {
            put_uv(&mut o.flags, if is_tail { 1 << 20 } else { 0 });
            put_bytes(&mut o.raw, line);
            nb += 1;
            continue;
        };
        let mut f = F_STRUCT;
        let t = parse_t(&l.t).unwrap();
        // which body predicts the rest
        let body: Option<(usize, &Body)> = if l.file.is_some() {
            f |= F_FILE;
            bodies.get(next).map(|b| (next, b))
        } else if let Some(sa) = &l.same_as {
            f |= F_SAME;
            let key = (std::str::from_utf8(&l.kind).unwrap_or(""), &l.id[..]);
            by_id.get(&key).copied().filter(|&i| bodies[i].relpath == &sa[..]).map(|i| (i, &bodies[i]))
        } else {
            None
        };
        if l.sha256.is_some() {
            f |= F_SHA;
        }
        if l.age.is_some() {
            f |= F_AGE;
        }
        if l.err.is_some() {
            f |= F_ERR;
        }
        let (bk, bi, bb, bs, bp) = match body {
            Some((_, b)) => (Some(b.kind.as_bytes()), Some(b.id), Some(b.len as i64), Some(b.sha), Some(b.relpath)),
            None => (None, None, None, None, None),
        };
        if bk != Some(&l.kind[..]) {
            f |= L_KIND;
        }
        if bi != Some(&l.id[..]) {
            f |= L_ID;
        }
        let ku = std::str::from_utf8(&l.kind).unwrap_or("");
        if url_for(ku, &l.id).as_deref() != Some(&l.url[..]) {
            f |= L_URL;
        }
        if bb != Some(l.bytes) {
            f |= L_BYTES;
        }
        if let Some(s) = &l.sha256 {
            if bs.is_none() || unhex(s) != bs {
                f |= L_SHA;
            }
        }
        if let Some(x) = &l.file {
            if bp != Some(&x[..]) {
                f |= L_FILE;
            }
        }
        if let Some(x) = &l.same_as {
            if body.is_none() || bp != Some(&x[..]) {
                f |= L_SAME;
            }
        }
        put_uv(&mut o.flags, f);
        put_sv(&mut o.t, t - last_t);
        last_t = t;
        if f & F_SAME != 0 && f & L_SAME == 0 {
            // how far back the body it repeats is
            put_uv(&mut o.nums, (next - 1 - body.unwrap().0) as u64);
        }
        if f & L_KIND != 0 {
            match kinds.iter().position(|k| k == &l.kind) {
                Some(i) => put_uv(&mut o.nums, i as u64 + 1),
                None => {
                    put_uv(&mut o.nums, 0);
                    put_bytes(&mut o.strs, &l.kind);
                    kinds.push(l.kind.clone());
                }
            }
        }
        if f & L_ID != 0 {
            put_bytes(&mut o.strs, &l.id);
        }
        if f & L_URL != 0 {
            put_bytes(&mut o.strs, &l.url);
        }
        put_uv(&mut o.nums, l.status as u64);
        if f & L_BYTES != 0 {
            put_uv(&mut o.nums, l.bytes as u64);
        }
        if f & L_SHA != 0 {
            let s = l.sha256.as_ref().unwrap();
            match unhex(s) {
                Some(h) => {
                    o.shas.push(1);
                    o.shas.extend_from_slice(&h);
                }
                None => {
                    o.shas.push(0);
                    put_bytes(&mut o.shas, s);
                }
            }
        }
        if f & L_FILE != 0 {
            put_bytes(&mut o.strs, l.file.as_ref().unwrap());
        }
        if f & L_SAME != 0 {
            put_bytes(&mut o.strs, l.same_as.as_ref().unwrap());
        }
        if let Some(a) = l.age {
            put_uv(&mut o.nums, a as u64);
        }
        if let Some(e) = &l.err {
            put_bytes(&mut o.strs, e);
        }
        // a file line moves on to the next body only if it is that body (a missing file does not)
        if l.file.is_some() && f & L_FILE == 0 {
            let b = body.unwrap();
            by_id.insert((b.1.kind, b.1.id), b.0);
            next += 1;
        }
        nb += 1;
    }
    let mut out = Vec::new();
    put_uv(&mut out, nb);
    for s in [&o.flags, &o.t, &o.nums, &o.strs, &o.shas, &o.raw] {
        put_bytes(&mut out, s);
    }
    Ok(out)
}

pub fn decode(payload: &[u8], bodies: &[Body]) -> Result<Vec<u8>> {
    let mut r = Rd::new(payload);
    let nlines = r.uv()?;
    let mut fl = Rd::new(r.bytes()?);
    let mut tt = Rd::new(r.bytes()?);
    let mut nu = Rd::new(r.bytes()?);
    let mut st = Rd::new(r.bytes()?);
    let mut sh = Rd::new(r.bytes()?);
    let mut rw = Rd::new(r.bytes()?);
    if !r.done() {
        bail!("index payload has bytes left over");
    }
    let mut out = Vec::new();
    let mut next = 0usize;
    let mut last_t = 0i64;
    let mut kinds: Vec<Vec<u8>> = Vec::new();
    for _ in 0..nlines {
        let f = fl.uv()?;
        if f & F_STRUCT == 0 {
            out.extend_from_slice(rw.bytes()?);
            if f & (1 << 20) == 0 {
                out.push(b'\n');
            }
            continue;
        }
        let t = last_t + tt.sv()?;
        last_t = t;
        let mut l = Line { t: fmt_t(t).into_bytes(), ..Default::default() };
        let body: Option<(usize, &Body)> = if f & F_FILE != 0 {
            bodies.get(next).map(|b| (next, b))
        } else if f & F_SAME != 0 && f & L_SAME == 0 {
            let back = nu.uv()? as usize;
            let i = next.checked_sub(1 + back).context("same_as reference out of range")?;
            Some((i, &bodies[i]))
        } else {
            None
        };
        l.kind = if f & L_KIND != 0 {
            let i = nu.uv()? as usize;
            if i == 0 {
                let k = st.bytes()?.to_vec();
                kinds.push(k.clone());
                k
            } else {
                kinds.get(i - 1).context("kind index out of range")?.clone()
            }
        } else {
            body.context("line predicted from a missing body")?.1.kind.as_bytes().to_vec()
        };
        l.id = if f & L_ID != 0 { st.bytes()?.to_vec() } else { body.context("no body")?.1.id.to_vec() };
        l.url = if f & L_URL != 0 {
            st.bytes()?.to_vec()
        } else {
            url_for(std::str::from_utf8(&l.kind).unwrap_or(""), &l.id).context("no url for this kind")?
        };
        l.status = nu.uv()? as i64;
        l.bytes = if f & L_BYTES != 0 { nu.uv()? as i64 } else { body.context("no body")?.1.len as i64 };
        if f & F_SHA != 0 {
            l.sha256 = Some(if f & L_SHA != 0 {
                if sh.u8()? == 1 {
                    hex(sh.take(32)?).into_bytes()
                } else {
                    sh.bytes()?.to_vec()
                }
            } else {
                hex(&body.context("no body")?.1.sha).into_bytes()
            });
        }
        if f & F_FILE != 0 {
            l.file = Some(if f & L_FILE != 0 { st.bytes()?.to_vec() } else { body.context("no body")?.1.relpath.to_vec() });
        }
        if f & F_SAME != 0 {
            l.same_as = Some(if f & L_SAME != 0 { st.bytes()?.to_vec() } else { body.context("no body")?.1.relpath.to_vec() });
        }
        if f & F_AGE != 0 {
            l.age = Some(nu.uv()? as i64);
        }
        if f & F_ERR != 0 {
            l.err = Some(st.bytes()?.to_vec());
        }
        write_line(&l, &mut out);
        out.push(b'\n');
        if f & F_FILE != 0 && f & L_FILE == 0 {
            next += 1;
        }
    }
    if !(fl.done() && tt.done() && nu.done() && st.done() && sh.done() && rw.done()) {
        bail!("index streams have values left over");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn times() {
        for t in ["2026-12-19T12:40:30Z", "2012-02-29T00:00:00Z", "1999-12-31T23:59:59Z"] {
            let s = parse_t(t.as_bytes()).unwrap();
            assert_eq!(fmt_t(s), t);
        }
        assert_eq!(parse_t(b"2026-12-19T12:40:30Z"), Some(1797684030));
        assert!(parse_t(b"2026-02-30T00:00:00Z").is_none());
        assert!(parse_t(b"2026-12-19 12:40:30Z").is_none());
    }
    #[test]
    fn lines() {
        let s1 = [7u8; 32];
        let s2 = [9u8; 32];
        let bodies = vec![
            Body { kind: "game", id: b"V4_2026-12-19_18_1", relpath: b"2026-12-19/game/V4_2026-12-19_18_1/20261219T124034Z.json", len: 100, sha: s1 },
            Body { kind: "start", id: b"2026-12-19_18_1_3", relpath: b"2026-12-19/start/2026-12-19_18_1_3/20261219T124035Z.json", len: 50, sha: s2 },
        ];
        let text = format!(
            "{}\n{}\n{}\n{}\nnot json\n{}\n{}",
            r#"{"t":"2026-12-19T12:40:34Z","kind":"game","id":"V4_2026-12-19_18_1","url":"https://www.atg.se/services/racinginfo/v1/api/games/V4_2026-12-19_18_1","status":200,"bytes":100,"sha256":"0707070707070707070707070707070707070707070707070707070707070707","file":"2026-12-19/game/V4_2026-12-19_18_1/20261219T124034Z.json","age":12}"#,
            r#"{"t":"2026-12-19T12:40:35Z","kind":"start","id":"2026-12-19_18_1_3","url":"https://www.atg.se/services/racinginfo/v1/api/races/2026-12-19_18_1/start/3","status":200,"bytes":50,"sha256":"0909090909090909090909090909090909090909090909090909090909090909","file":"2026-12-19/start/2026-12-19_18_1_3/20261219T124035Z.json"}"#,
            r#"{"t":"2026-12-19T12:41:34Z","kind":"game","id":"V4_2026-12-19_18_1","url":"https://www.atg.se/services/racinginfo/v1/api/games/V4_2026-12-19_18_1","status":200,"bytes":100,"sha256":"0707070707070707070707070707070707070707070707070707070707070707","same_as":"2026-12-19/game/V4_2026-12-19_18_1/20261219T124034Z.json"}"#,
            r#"{"t":"2026-12-19T12:42:00Z","kind":"race","id":"2026-12-19_18_9","url":"https://www.atg.se/services/racinginfo/v1/api/races/2026-12-19_18_9","status":0,"bytes":0,"err":"timed out"}"#,
            r#"{"t":"2026-12-19T12:43:00Z","kind":"game","id":"V4_2026-12-19_18_1","url":"https://www.atg.se/services/racinginfo/v1/api/games/V4_2026-12-19_18_1","status":200,"bytes":100,"sha256":"0707070707070707070707070707070707070707070707070707070707070707","same_as":"2026-12-19/game/elsewhere.json"}"#,
            r#"{"t":"2026-12-19T12:44"#
        );
        let p = encode(text.as_bytes(), &bodies).unwrap();
        assert_eq!(decode(&p, &bodies).unwrap(), text.as_bytes());
        let text2 = format!("{text}\n");
        let p = encode(text2.as_bytes(), &bodies).unwrap();
        assert_eq!(decode(&p, &bodies).unwrap(), text2.as_bytes());
        assert!(encode(b"", &bodies).and_then(|p| decode(&p, &bodies)).unwrap().is_empty());
    }
}
