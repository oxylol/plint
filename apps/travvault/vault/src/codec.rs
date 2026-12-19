//! The block codec: many JSON documents shredded into one stream per (field path, what is stored).
//!
//! Encoder and decoder walk each document the same way and keep the same state (paths, shapes,
//! dictionaries, templates, earlier versions of objects), so nothing the decoder can work out for itself
//! is ever written. See the README's "Vault" section for the format in words.

use crate::json::{self, Bytes, Doc, Interner, V};
use crate::streams::*;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::rc::Rc;

// ── options (stored in each block, so old blocks decode whatever the defaults become) ──
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// predict a document from the previous version of the same document (same kind and id)
    pub refs: bool,
    /// predict an object with an "id" from the last object with the same name and id
    pub ids: bool,
    /// per-path dictionary of strings seen before
    pub dict: bool,
    /// strings as a template plus their digit runs
    pub digits: bool,
    /// fractions as mantissa and number of decimals
    pub decimal: bool,
    /// an array element with nothing better is predicted from the element before it
    pub sib: bool,
    /// an object without an id (and no earlier version) is known by the id of its first object field
    /// that has one, e.g. a career record by its race
    pub derived: bool,
    /// string ids are one namespace across kinds and paths (a race in a card and the race document)
    pub gstr: bool,
    /// how streams are grouped for compression
    pub group: u8,
    /// which compressor(s) to try
    pub codec: u8,
}

pub const GROUP_ONE: u8 = 0; // all streams in one compressed group
pub const GROUP_EACH: u8 = 1; // every stream on its own
pub const GROUP_CLASS: u8 = 2; // by what the stream holds

pub const CODEC_XZ: u8 = 0;
pub const CODEC_ZSTD: u8 = 1;
pub const CODEC_BEST: u8 = 2; // smallest of store / zstd / xz per group

impl Opts {
    pub const BEST: Opts = Opts { refs: true, ids: true, dict: true, digits: true, decimal: true, sib: false, derived: true, gstr: true, group: GROUP_CLASS, codec: CODEC_BEST };
    pub const PLAIN: Opts = Opts { refs: false, ids: false, dict: false, digits: false, decimal: false, sib: false, derived: false, gstr: false, group: GROUP_ONE, codec: CODEC_XZ };
    pub fn bits(&self) -> u16 {
        [self.refs, self.ids, self.dict, self.digits, self.decimal, self.sib, self.derived, self.gstr].iter().enumerate().map(|(i, &b)| (b as u16) << i).sum()
    }
    pub fn from_bits(b: u16, group: u8, codec: u8) -> Result<Opts> {
        if b >> 8 != 0 {
            bail!("block uses options this build does not know ({b:#x})");
        }
        let f = |i: u32| b & (1 << i) != 0;
        Ok(Opts { refs: f(0), ids: f(1), dict: f(2), digits: f(3), decimal: f(4), sib: f(5), derived: f(6), gstr: f(7), group, codec })
    }
}

// ── stream kinds ──
pub const K_SHAPE: u8 = 1;
pub const K_SHAPEDEF: u8 = 2; // bytes
pub const K_LEN: u8 = 3;
pub const K_LENREF: u8 = 4;
pub const K_TAG: u8 = 5;
pub const K_BOOL: u8 = 6;
pub const K_BOOLREF: u8 = 7;
pub const K_INT: u8 = 8;
pub const K_INTREF: u8 = 9;
pub const K_NUMSAME: u8 = 10;
pub const K_NUMFMT: u8 = 11;
pub const K_NUMMANT: u8 = 12;
pub const K_NUMRAW: u8 = 13; // bytes
pub const K_STRSAME: u8 = 14;
pub const K_STRIDX: u8 = 15;
pub const K_STRRAW: u8 = 16; // bytes
pub const K_STRTPL: u8 = 17;
pub const K_TPLDEF: u8 = 18; // bytes
pub const K_DIG: u8 = 19;
pub const K_DIGLZ: u8 = 20;
pub const K_DIGREF: u8 = 21;
pub const K_DOCSTYLE: u8 = 30;
pub const K_DOCWS: u8 = 31; // bytes
pub const K_RAW: u8 = 32; // bytes: documents stored as they are
/// a bytes stream's lengths live in the int stream kind + LEN_OF
pub const LEN_OF: u8 = 64;

pub fn is_bytes_kind(k: u8) -> bool {
    matches!(k, K_SHAPEDEF | K_NUMRAW | K_STRRAW | K_TPLDEF | K_DOCWS | K_RAW)
}

/// pseudo path for per-document streams
pub const DOC_PATH: u32 = u32::MAX;

const ID_KEY: &[u8] = b"id";
const DICT_CAP: u32 = 1 << 20;
const TPL_CAP: u32 = 1 << 16;
const MARK: u8 = 0xff; // marks a digit run in a template (never in UTF-8)
const MAX_RUN: usize = 18;

#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub enum Step {
    Root(u8),
    Key(Bytes),
    Elem,
}

#[derive(Hash, PartialEq, Eq)]
enum IdKey {
    I(i64),
    S(Bytes),
}

/// namespace for the id map: 0 = string ids shared by every path (gstr), name+1 = per path name,
/// DERIVED|name = objects known by a child's id
const DERIVED: u32 = 1 << 31;

type Shape = Vec<(Bytes, u8)>;

struct PathSt {
    name: u32,
    elem_depth: u8,
    name_key: Bytes,
    children: HashMap<Bytes, u32>,
    elem: Option<u32>,
    shapes: Vec<Rc<Shape>>,
    shape_ix: HashMap<Rc<Shape>, u32>,
    sdict: HashMap<Bytes, u32>,
    svec: Vec<Bytes>,
    tpl_ix: HashMap<Bytes, u32>,
    tvec: Vec<Bytes>,
    lastdig: HashMap<u32, Vec<i64>>,
}

/// State both sides keep identically.
struct Ctx {
    o: Opts,
    path_table: Vec<(u32, Step)>,
    pst: Vec<PathSt>,
    names: HashMap<(Bytes, u8), u32>,
    roots: HashMap<u8, u32>,
    idmap: HashMap<(u32, IdKey), V>,
    last_root: HashMap<(u8, Bytes), V>,
    pub keys: Interner,
}

impl Ctx {
    fn new(o: Opts) -> Self {
        Ctx {
            o,
            path_table: Vec::new(),
            pst: Vec::new(),
            names: HashMap::new(),
            roots: HashMap::new(),
            idmap: HashMap::new(),
            last_root: HashMap::new(),
            keys: Interner::default(),
        }
    }
    fn new_path(&mut self, parent: u32, step: Step) -> u32 {
        let (name_key, depth): (Bytes, u8) = match &step {
            Step::Root(k) => (Rc::from(format!("#{k}").as_bytes()), 0),
            Step::Key(k) => (k.clone(), 0),
            Step::Elem => {
                let p = &self.pst[parent as usize];
                (p.name_key.clone(), p.elem_depth.saturating_add(1))
            }
        };
        let nn = self.names.len() as u32;
        let name = *self.names.entry((name_key.clone(), depth)).or_insert(nn);
        let id = self.pst.len() as u32;
        self.path_table.push((parent, step));
        self.pst.push(PathSt {
            name,
            elem_depth: depth,
            name_key,
            children: HashMap::new(),
            elem: None,
            shapes: Vec::new(),
            shape_ix: HashMap::new(),
            sdict: HashMap::new(),
            svec: Vec::new(),
            tpl_ix: HashMap::new(),
            tvec: Vec::new(),
            lastdig: HashMap::new(),
        });
        id
    }
    fn root(&mut self, kind: u8) -> u32 {
        if let Some(&r) = self.roots.get(&kind) {
            return r;
        }
        let r = self.new_path(u32::MAX, Step::Root(kind));
        self.roots.insert(kind, r);
        r
    }
    fn key_child(&mut self, p: u32, k: &Bytes) -> u32 {
        if let Some(&c) = self.pst[p as usize].children.get(k) {
            return c;
        }
        let c = self.new_path(p, Step::Key(k.clone()));
        self.pst[p as usize].children.insert(k.clone(), c);
        c
    }
    fn elem_child(&mut self, p: u32) -> u32 {
        if let Some(c) = self.pst[p as usize].elem {
            return c;
        }
        let c = self.new_path(p, Step::Elem);
        self.pst[p as usize].elem = Some(c);
        c
    }
    fn dict_add(&mut self, p: u32, s: &Bytes) {
        let ps = &mut self.pst[p as usize];
        let n = ps.svec.len() as u32;
        if n < DICT_CAP {
            ps.sdict.insert(s.clone(), n);
            ps.svec.push(s.clone());
        }
    }
    fn tpl_add(&mut self, p: u32, t: &Bytes) -> u32 {
        let ps = &mut self.pst[p as usize];
        let n = ps.tvec.len() as u32;
        ps.tpl_ix.insert(t.clone(), n);
        ps.tvec.push(t.clone());
        n
    }
    /// The earlier version of an object with this id: the last one with the same name (path's last
    /// key) and id, or with gstr and a string id, the last object with that id under any name.
    fn lookup_own(&self, p: u32, id: &V) -> Option<V> {
        let k = (self.pst[p as usize].name + 1, id_of(id).unwrap());
        if let Some(v) = self.idmap.get(&k) {
            return Some(v.clone());
        }
        if self.o.gstr {
            if let IdKey::S(s) = k.1 {
                return self.idmap.get(&(0, IdKey::S(s))).cloned();
            }
        }
        None
    }
    fn remember_own(&mut self, p: u32, id: &V, v: &V) {
        let k = id_of(id).unwrap();
        if self.o.gstr {
            if let IdKey::S(s) = &k {
                self.idmap.insert((0, IdKey::S(s.clone())), v.clone());
            }
        }
        self.idmap.insert((self.pst[p as usize].name + 1, k), v.clone());
    }
    fn shape_add(&mut self, p: u32, s: Shape) -> u32 {
        let ps = &mut self.pst[p as usize];
        let n = ps.shapes.len() as u32;
        let s = Rc::new(s);
        ps.shape_ix.insert(s.clone(), n);
        ps.shapes.push(s);
        n
    }
}

fn get_hint<'a>(r: &'a V, k: &[u8], i: usize) -> Option<&'a V> {
    match r {
        V::Obj(f) => {
            if let Some((rk, rv)) = f.get(i) {
                if &**rk == k {
                    // only a hit if no earlier field has the same key (first match is the rule)
                    if !f[..i].iter().any(|(kk, _)| &**kk == k) {
                        return Some(rv);
                    }
                }
            }
            f.iter().find(|(kk, _)| &**kk == k).map(|(_, v)| v)
        }
        _ => None,
    }
}

fn id_of(v: &V) -> Option<IdKey> {
    match v {
        V::Int(i) => Some(IdKey::I(*i)),
        V::Str(s) => Some(IdKey::S(s.clone())),
        _ => None,
    }
}

fn id_pos(o: &Opts, keys: impl Iterator<Item = (bool, u8)>) -> Option<usize> {
    if !o.ids {
        return None;
    }
    for (i, (is_id, tag)) in keys.enumerate() {
        if is_id {
            return if tag == json::T_INT || tag == json::T_STR { Some(i) } else { None };
        }
    }
    None
}

// ── strings as templates + digit runs ──
pub struct Run {
    pub lz: u8,
    pub v: i64,
}

/// "2026-12-18_19_4" → template "\xff-\xff-\xff_\xff_\xff" and runs (lz, value)
pub fn tokenize(s: &[u8]) -> Option<(Vec<u8>, Vec<Run>)> {
    if !s.iter().any(|c| c.is_ascii_digit()) || s.contains(&MARK) {
        return None;
    }
    let mut t = Vec::with_capacity(s.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if s[i].is_ascii_digit() {
            let st = i;
            while i < s.len() && s[i].is_ascii_digit() && i - st < MAX_RUN {
                i += 1;
            }
            let d = &s[st..i];
            let lz = d.iter().take(d.len() - 1).take_while(|&&c| c == b'0').count();
            let mut v: i64 = 0;
            for &c in &d[lz..] {
                v = v * 10 + (c - b'0') as i64;
            }
            runs.push(Run { lz: lz as u8, v });
            t.push(MARK);
        } else {
            t.push(s[i]);
            i += 1;
        }
    }
    Some((t, runs))
}

fn untokenize(t: &[u8], runs: &[(i64, i64)]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(t.len() + runs.len() * 4);
    let mut j = 0;
    for &c in t {
        if c == MARK {
            let Some(&(v, lz)) = runs.get(j) else { bail!("template wants more digit runs") };
            if !(0..=MAX_RUN as i64).contains(&lz) || v < 0 {
                bail!("bad digit run");
            }
            for _ in 0..lz {
                out.push(b'0');
            }
            out.extend_from_slice(v.to_string().as_bytes());
            j += 1;
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn n_runs(t: &[u8]) -> usize {
    t.iter().filter(|&&c| c == MARK).count()
}

/// "-0.0349" → (neg, mantissa 349, 4 decimals) when writing those back gives the same text
pub fn decimal(t: &[u8]) -> Option<(bool, i64, u32)> {
    let (neg, body) = if t.first() == Some(&b'-') { (true, &t[1..]) } else { (false, t) };
    let dot = body.iter().position(|&c| c == b'.')?;
    let (ip, fp) = (&body[..dot], &body[dot + 1..]);
    if ip.is_empty() || fp.is_empty() || ip.len() + fp.len() > MAX_RUN {
        return None;
    }
    if !ip.iter().chain(fp.iter()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut m: i64 = 0;
    for &c in ip.iter().chain(fp.iter()) {
        m = m * 10 + (c - b'0') as i64;
    }
    let nf = fp.len() as u32;
    if undecimal(neg, m, nf).as_deref() == Some(t) {
        Some((neg, m, nf))
    } else {
        None
    }
}

pub fn undecimal(neg: bool, m: i64, nf: u32) -> Option<Vec<u8>> {
    if m < 0 || nf as usize > MAX_RUN {
        return None;
    }
    let mut d = m.to_string().into_bytes();
    while d.len() < nf as usize + 1 {
        d.insert(0, b'0');
    }
    let cut = d.len() - nf as usize;
    let mut out = Vec::with_capacity(d.len() + 2);
    if neg {
        out.push(b'-');
    }
    out.extend_from_slice(&d[..cut]);
    out.push(b'.');
    out.extend_from_slice(&d[cut..]);
    Some(out)
}

// ── encoder ──
enum SData {
    I(Vec<i64>),
    B(Vec<u8>),
}

pub struct Enc {
    c: Ctx,
    map: HashMap<(u32, u8), usize>,
    list: Vec<(u32, u8, SData)>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Method {
    Structured,
    Raw,
}

impl Enc {
    pub fn new(o: Opts) -> Self {
        Enc { c: Ctx::new(o), map: HashMap::new(), list: Vec::new() }
    }
    fn slot(&mut self, p: u32, k: u8, bytes: bool) -> usize {
        let n = self.list.len();
        *self.map.entry((p, k)).or_insert_with(|| {
            self.list.push((p, k, if bytes { SData::B(Vec::new()) } else { SData::I(Vec::new()) }));
            n
        })
    }
    fn pi(&mut self, p: u32, k: u8, v: i64) {
        let s = self.slot(p, k, false);
        if let SData::I(x) = &mut self.list[s].2 {
            x.push(v)
        }
    }
    fn pb(&mut self, p: u32, k: u8, b: &[u8]) {
        self.pi(p, k + LEN_OF, b.len() as i64);
        let s = self.slot(p, k, true);
        if let SData::B(x) = &mut self.list[s].2 {
            x.extend_from_slice(b)
        }
    }

    /// Add one document. Raw: `force_raw`, or it is not JSON this codec can give back exactly.
    pub fn add(&mut self, kind: u8, docid: &[u8], bytes: &[u8], force_raw: bool) -> Method {
        let doc = if force_raw { None } else { json::parse(bytes, &mut self.c.keys) };
        let Some(d) = doc else {
            self.pb(DOC_PATH, K_RAW, bytes);
            return Method::Raw;
        };
        self.enc_doc(kind, docid, d);
        Method::Structured
    }

    fn enc_doc(&mut self, kind: u8, docid: &[u8], d: Doc) {
        let ws = !d.pre.is_empty() || !d.post.is_empty();
        self.pi(DOC_PATH, K_DOCSTYLE, d.style as i64 | (ws as i64) << 1);
        if ws {
            self.pb(DOC_PATH, K_DOCWS, &d.pre);
            self.pb(DOC_PATH, K_DOCWS, &d.post);
        }
        let rp = self.c.root(kind);
        self.pi(rp, K_TAG, d.root.tag() as i64);
        let key = (kind, Rc::from(docid));
        let r0 = if self.c.o.refs { self.c.last_root.get(&key).cloned() } else { None };
        self.enc(rp, &d.root, r0.as_ref());
        if self.c.o.refs {
            self.c.last_root.insert(key, d.root);
        }
    }

    fn enc(&mut self, p: u32, v: &V, r: Option<&V>) {
        match v {
            V::Null => {}
            V::Bool(b) => match r {
                Some(V::Bool(rb)) => self.pi(p, K_BOOLREF, (b ^ rb) as i64),
                _ => self.pi(p, K_BOOL, *b as i64),
            },
            V::Int(i) => match r {
                Some(V::Int(ri)) => self.pi(p, K_INTREF, i.wrapping_sub(*ri)),
                _ => self.pi(p, K_INT, *i),
            },
            V::Num(t) => {
                if let Some(V::Num(rt)) = r {
                    if rt == t {
                        self.pi(p, K_NUMSAME, 0);
                        return;
                    }
                    self.pi(p, K_NUMSAME, 1);
                }
                if self.c.o.decimal {
                    if let Some((neg, m, nf)) = decimal(t) {
                        self.pi(p, K_NUMFMT, 1 + (nf as i64) * 2 + neg as i64);
                        self.pi(p, K_NUMMANT, m);
                        return;
                    }
                }
                self.pi(p, K_NUMFMT, 0);
                self.pb(p, K_NUMRAW, t);
            }
            V::Str(s) => {
                if let Some(V::Str(rs)) = r {
                    if rs == s {
                        self.pi(p, K_STRSAME, 0);
                        return;
                    }
                    if self.c.o.digits {
                        if let (Some((t1, d1)), Some((t2, d2))) = (tokenize(s), tokenize(rs)) {
                            if t1 == t2 {
                                self.pi(p, K_STRSAME, 2);
                                for (a, b) in d1.iter().zip(d2.iter()) {
                                    self.pi(p, K_DIGREF, a.v - b.v);
                                    self.pi(p, K_DIGLZ, a.lz as i64);
                                }
                                return;
                            }
                        }
                    }
                    self.pi(p, K_STRSAME, 1);
                }
                self.enc_str(p, s);
            }
            V::Arr(a) => {
                let ra = match r {
                    Some(V::Arr(x)) => Some(x.clone()),
                    _ => None,
                };
                match &ra {
                    Some(x) => self.pi(p, K_LENREF, a.len() as i64 - x.len() as i64),
                    None => self.pi(p, K_LEN, a.len() as i64),
                }
                let c = self.c.elem_child(p);
                let sib = self.c.o.sib;
                for (i, x) in a.iter().enumerate() {
                    self.pi(c, K_TAG, x.tag() as i64);
                    let mut rx = ra.as_ref().and_then(|y| y.get(i));
                    if rx.is_none() && sib && i > 0 {
                        rx = Some(&a[i - 1]);
                    }
                    self.enc(c, x, rx);
                }
            }
            V::Obj(f) => self.enc_obj(p, v, f, r),
        }
    }

    fn enc_str(&mut self, p: u32, s: &Bytes) {
        if self.c.o.dict {
            if let Some(&ix) = self.c.pst[p as usize].sdict.get(s) {
                self.pi(p, K_STRIDX, ix as i64 + 1);
                return;
            }
            self.pi(p, K_STRIDX, 0);
            self.c.dict_add(p, s);
        }
        if self.c.o.digits {
            if let Some((t, runs)) = tokenize(s) {
                let t: Bytes = Rc::from(t);
                let ti = match self.c.pst[p as usize].tpl_ix.get(&t) {
                    Some(&ti) => {
                        self.pi(p, K_STRTPL, ti as i64 + 2);
                        Some(ti)
                    }
                    None if (self.c.pst[p as usize].tvec.len() as u32) < TPL_CAP => {
                        let ti = self.c.tpl_add(p, &t);
                        self.pi(p, K_STRTPL, 1);
                        self.pb(p, K_TPLDEF, &t);
                        Some(ti)
                    }
                    None => None,
                };
                if let Some(ti) = ti {
                    let last = self.c.pst[p as usize].lastdig.remove(&ti);
                    let mut now = Vec::with_capacity(runs.len());
                    for (j, run) in runs.iter().enumerate() {
                        let pred = last.as_ref().map(|l| l[j]).unwrap_or(0);
                        self.pi(p, K_DIG, run.v - pred);
                        self.pi(p, K_DIGLZ, run.lz as i64);
                        now.push(run.v);
                    }
                    self.c.pst[p as usize].lastdig.insert(ti, now);
                    return;
                }
            }
            self.pi(p, K_STRTPL, 0);
        }
        self.pb(p, K_STRRAW, s);
    }

    fn enc_obj(&mut self, p: u32, v: &V, f: &Rc<Vec<(Bytes, V)>>, r0: Option<&V>) {
        // the shape: keys and value types in order
        let same = match r0 {
            Some(V::Obj(rf)) => rf.len() == f.len() && rf.iter().zip(f.iter()).all(|((rk, rx), (k, x))| rk == k && rx.tag() == x.tag()),
            _ => false,
        };
        if same {
            self.pi(p, K_SHAPE, 0);
        } else {
            let shape: Shape = f.iter().map(|(k, x)| (k.clone(), x.tag())).collect();
            match self.c.pst[p as usize].shape_ix.get(&shape) {
                Some(&ix) => self.pi(p, K_SHAPE, ix as i64 + 1),
                None => {
                    let mut def = Vec::new();
                    put_uv(&mut def, shape.len() as u64);
                    for (k, t) in &shape {
                        def.push(*t);
                        put_bytes(&mut def, k);
                    }
                    let ix = self.c.shape_add(p, shape);
                    self.pi(p, K_SHAPE, ix as i64 + 1);
                    self.pb(p, K_SHAPEDEF, &def);
                }
            }
        }
        // the id first, then the best earlier version of this object
        let idp = id_pos(&self.c.o, f.iter().map(|(k, x)| (&**k == ID_KEY, x.tag())));
        let mut held: Option<V> = None;
        let mut idk = None;
        let mut done = vec![false; f.len()];
        if let Some(ix) = idp {
            let cp = self.c.key_child(p, &f[ix].0);
            let rid = r0.and_then(|r| get_hint(r, ID_KEY, ix));
            self.enc(cp, &f[ix].1, rid);
            done[ix] = true;
            held = self.c.lookup_own(p, &f[ix].1);
        } else if self.c.o.derived && self.c.o.ids && r0.is_none() {
            // object fields first; the first of them with an id names this object
            for (i, (k, x)) in f.iter().enumerate() {
                if let V::Obj(_) = x {
                    let cp = self.c.key_child(p, k);
                    self.enc(cp, x, None);
                    done[i] = true;
                    if idk.is_none() {
                        if let Some(id) = x.get(ID_KEY).and_then(id_of) {
                            idk = Some((DERIVED | self.c.pst[cp as usize].name, id));
                        }
                    }
                }
            }
            if let Some(k) = &idk {
                held = self.c.idmap.get(k).cloned();
            }
        }
        let r = held.as_ref().or(r0);
        for (i, (k, x)) in f.iter().enumerate() {
            if done[i] {
                continue;
            }
            let cp = self.c.key_child(p, k);
            let rx = r.and_then(|r| get_hint(r, k, i));
            self.enc(cp, x, rx);
        }
        if let Some(ix) = idp {
            self.c.remember_own(p, &f[ix].1, v);
        } else if let Some(k) = idk {
            self.c.idmap.insert(k, v.clone());
        }
    }

    /// Serialize the block: header (options, paths, stream table) and the compressed groups.
    pub fn finish(self) -> Result<Vec<u8>> {
        let o = self.c.o;
        let mut items: Vec<(u32, u8, u8, u64, Vec<u8>)> = Vec::with_capacity(self.list.len());
        for (p, k, d) in self.list {
            match d {
                SData::I(v) => {
                    let tr = ints_pick(&v);
                    let n = v.len() as u64;
                    items.push((p, k, tr, n, ints_serialize(&v, tr)));
                }
                SData::B(b) => items.push((p, k, 0, b.len() as u64, b)),
            }
        }
        // like streams side by side: by path, then kind
        items.sort_by_key(|x| (x.0.wrapping_add(1), x.1));
        if std::env::var_os("TV_DUMP").is_some() {
            let name = |p: u32| -> String {
                let mut parts = Vec::new();
                let mut q = p;
                while q != u32::MAX && (q as usize) < self.c.path_table.len() {
                    let (par, st) = &self.c.path_table[q as usize];
                    parts.push(match st {
                        Step::Root(k) => format!("#{k}"),
                        Step::Key(k) => String::from_utf8_lossy(k).into_owned(),
                        Step::Elem => "[]".into(),
                    });
                    q = *par;
                }
                parts.reverse();
                if p == DOC_PATH { "DOC".into() } else { parts.join(".") }
            };
            let mut rows: Vec<(usize, String)> = items
                .iter()
                .map(|(p, k, _, n, d)| {
                    let z = compress(C_XZ, d).map(|z| z.len()).unwrap_or(0);
                    (z, format!("{:>9} {:>9} {:>7}  k{:<3} {}", z, d.len(), n, k, name(*p)))
                })
                .collect();
            rows.sort_by(|a, b| b.0.cmp(&a.0));
            let tot: usize = rows.iter().map(|r| r.0).sum();
            eprintln!("streams {}  sum of each-compressed {}", rows.len(), tot);
            for r in rows.iter().take(60) {
                eprintln!("{}", r.1);
            }
        }
        let group_of = |k: u8, n: usize| -> u32 {
            match o.group {
                GROUP_ONE => 0,
                GROUP_EACH => n as u32,
                _ => class_of(k),
            }
        };
        let mut groups: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut gix: HashMap<u32, usize> = HashMap::new();
        let mut table = Vec::new();
        put_uv(&mut table, self.c.path_table.len() as u64);
        for (parent, step) in &self.c.path_table {
            put_uv(&mut table, parent.wrapping_add(1) as u64);
            match step {
                Step::Root(k) => {
                    table.push(0);
                    table.push(*k);
                }
                Step::Key(k) => {
                    table.push(1);
                    put_bytes(&mut table, k);
                }
                Step::Elem => table.push(2),
            }
        }
        put_uv(&mut table, items.len() as u64);
        for (n, (p, k, tr, count, data)) in items.iter().enumerate() {
            let g = group_of(*k, n);
            let gi = *gix.entry(g).or_insert_with(|| {
                groups.push((g, Vec::new()));
                groups.len() - 1
            });
            put_uv(&mut table, p.wrapping_add(1) as u64);
            table.push(*k);
            table.push(*tr);
            put_uv(&mut table, *count);
            put_uv(&mut table, data.len() as u64);
            put_uv(&mut table, gi as u64);
            groups[gi].1.extend_from_slice(data);
        }
        let mut out = Vec::new();
        out.push(1u8); // block layout version
        out.extend_from_slice(&o.bits().to_le_bytes());
        out.push(o.group);
        out.push(o.codec);
        let mut sections = vec![table];
        sections.extend(groups.into_iter().map(|g| g.1));
        put_uv(&mut out, sections.len() as u64);
        for (i, s) in sections.iter().enumerate() {
            let codec = if i == 0 { pick_codec(CODEC_XZ, s)? } else { pick_codec(o.codec, s)? };
            put_uv(&mut out, s.len() as u64);
            out.push(codec.0);
            put_bytes(&mut out, &codec.1);
        }
        Ok(out)
    }
}

fn class_of(k: u8) -> u32 {
    match k {
        K_SHAPE | K_SHAPEDEF | K_LEN | K_LENREF | K_TAG | K_DOCSTYLE | K_DOCWS => 0,
        K_BOOL | K_BOOLREF | K_NUMSAME | K_STRSAME => 1,
        K_INT | K_NUMFMT | K_NUMMANT | K_STRIDX | K_STRTPL | K_DIGLZ => 2,
        K_INTREF | K_DIGREF | K_DIG => 3,
        K_STRRAW | K_TPLDEF | K_NUMRAW => 4,
        K_RAW => 5,
        k if k >= LEN_OF => 6,
        _ => 7,
    }
}

fn pick_codec(mode: u8, raw: &[u8]) -> Result<(u8, Vec<u8>)> {
    if raw.len() < 64 {
        return Ok((C_STORE, raw.to_vec()));
    }
    match mode {
        CODEC_XZ => Ok((C_XZ, compress(C_XZ, raw)?)),
        CODEC_ZSTD => Ok((C_ZSTD, compress(C_ZSTD, raw)?)),
        _ => {
            let mut best = (C_STORE, raw.to_vec());
            // (zstd as a fourth candidate was tried: the files came out no smaller)
            for c in [C_XZ, C_XZ0, C_XZ1] {
                let z = compress(c, raw)?;
                if z.len() < best.1.len() {
                    best = (c, z);
                }
            }
            Ok(best)
        }
    }
}

// ── decoder ──
struct Cur {
    ints: Vec<i64>,
    bytes: Vec<u8>,
    ii: usize,
    bi: usize,
}

pub struct Dec {
    c: Ctx,
    cur: HashMap<(u32, u8), Cur>,
    stored_paths: Vec<(u32, Step)>,
}

impl Dec {
    pub fn open(block: &[u8]) -> Result<Dec> {
        let mut r = Rd::new(block);
        let ver = r.u8()?;
        if ver != 1 {
            bail!("block layout {ver} is not known to this build");
        }
        let bits = u16::from_le_bytes([r.u8()?, r.u8()?]);
        let o = Opts::from_bits(bits, r.u8()?, r.u8()?)?;
        let ns = r.uv()? as usize;
        if ns == 0 || ns > 1 << 24 {
            bail!("bad section count");
        }
        let mut sections = Vec::with_capacity(ns.min(1 << 16));
        for _ in 0..ns {
            let raw_len = r.uv()? as usize;
            let codec = r.u8()?;
            let comp = r.bytes()?;
            sections.push(decompress(codec, comp, raw_len)?);
        }
        if !r.done() {
            bail!("block has bytes after its last section");
        }
        let mut t = Rd::new(&sections[0]);
        let np = t.uv()? as usize;
        let mut stored_paths = Vec::with_capacity(np.min(1 << 20));
        for _ in 0..np {
            let parent = (t.uv()? as u32).wrapping_sub(1);
            let step = match t.u8()? {
                0 => Step::Root(t.u8()?),
                1 => Step::Key(Rc::from(t.bytes()?)),
                2 => Step::Elem,
                x => bail!("bad path step {x}"),
            };
            stored_paths.push((parent, step));
        }
        let nst = t.uv()? as usize;
        let mut offs = vec![0usize; sections.len()];
        let mut cur = HashMap::with_capacity(nst.min(1 << 20));
        for _ in 0..nst {
            let p = (t.uv()? as u32).wrapping_sub(1);
            let k = t.u8()?;
            let tr = t.u8()?;
            let count = t.uv()? as usize;
            let len = t.uv()? as usize;
            let g = t.uv()? as usize + 1;
            if g >= sections.len() {
                bail!("stream in a missing group");
            }
            let o0 = offs[g];
            if len > sections[g].len() - o0 {
                bail!("stream runs past its group");
            }
            let data = &sections[g][o0..o0 + len];
            offs[g] += len;
            let c = if is_bytes_kind(k) {
                if count != len {
                    bail!("bytes stream length mismatch");
                }
                Cur { ints: Vec::new(), bytes: data.to_vec(), ii: 0, bi: 0 }
            } else {
                Cur { ints: ints_parse(data, count, tr)?, bytes: Vec::new(), ii: 0, bi: 0 }
            };
            if cur.insert((p, k), c).is_some() {
                bail!("stream listed twice");
            }
        }
        if !t.done() {
            bail!("stream table has bytes left over");
        }
        for (g, s) in sections.iter().enumerate().skip(1) {
            if offs[g] != s.len() {
                bail!("group {g} has bytes no stream claims");
            }
        }
        Ok(Dec { c: Ctx::new(o), cur, stored_paths })
    }

    fn gi(&mut self, p: u32, k: u8) -> Result<i64> {
        let Some(c) = self.cur.get_mut(&(p, k)) else { bail!("missing stream {k} at path {p}") };
        let Some(&v) = c.ints.get(c.ii) else { bail!("stream {k} at path {p} ran out") };
        c.ii += 1;
        Ok(v)
    }
    fn gb(&mut self, p: u32, k: u8) -> Result<Vec<u8>> {
        let n = self.gi(p, k + LEN_OF)?;
        let Some(c) = self.cur.get_mut(&(p, k)) else { bail!("missing stream {k} at path {p}") };
        if n < 0 || n as usize > c.bytes.len() - c.bi {
            bail!("bytes stream {k} at path {p} ran out");
        }
        let s = c.bytes[c.bi..c.bi + n as usize].to_vec();
        c.bi += n as usize;
        Ok(s)
    }

    /// Next document of the block, given what the index says about it.
    pub fn next(&mut self, kind: u8, docid: &[u8], raw: bool) -> Result<Vec<u8>> {
        if raw {
            return self.gb(DOC_PATH, K_RAW);
        }
        let st = self.gi(DOC_PATH, K_DOCSTYLE)?;
        let (pre, post) = if st & 2 != 0 { (self.gb(DOC_PATH, K_DOCWS)?, self.gb(DOC_PATH, K_DOCWS)?) } else { (Vec::new(), Vec::new()) };
        let rp = self.c.root(kind);
        let tag = self.gi(rp, K_TAG)?;
        let key = (kind, Rc::from(docid));
        let r0 = if self.c.o.refs { self.c.last_root.get(&key).cloned() } else { None };
        let root = self.dec(rp, tag as u8, r0.as_ref(), 0)?;
        let mut out = Vec::new();
        out.extend_from_slice(&pre);
        json::write(&root, (st & 1) as u8, &mut out);
        out.extend_from_slice(&post);
        if self.c.o.refs {
            self.c.last_root.insert(key, root);
        }
        Ok(out)
    }

    /// Every stream used to the end, and the path table equal to the one the decoder built.
    pub fn finish_check(&self) -> Result<()> {
        for ((p, k), c) in &self.cur {
            if c.ii != c.ints.len() || c.bi != c.bytes.len() {
                bail!("stream {k} at path {p} has values left over");
            }
        }
        if self.c.path_table != self.stored_paths {
            bail!("path table differs from the one the decoder built");
        }
        Ok(())
    }

    fn dec(&mut self, p: u32, tag: u8, r: Option<&V>, depth: usize) -> Result<V> {
        if depth > 220 {
            bail!("nesting too deep");
        }
        Ok(match tag {
            json::T_NULL => V::Null,
            json::T_BOOL => match r {
                Some(V::Bool(rb)) => V::Bool((self.gi(p, K_BOOLREF)? != 0) ^ rb),
                _ => V::Bool(self.gi(p, K_BOOL)? != 0),
            },
            json::T_INT => match r {
                Some(V::Int(ri)) => V::Int(self.gi(p, K_INTREF)?.wrapping_add(*ri)),
                _ => V::Int(self.gi(p, K_INT)?),
            },
            json::T_NUM => {
                if let Some(V::Num(rt)) = r {
                    if self.gi(p, K_NUMSAME)? == 0 {
                        return Ok(V::Num(rt.clone()));
                    }
                }
                let f = self.gi(p, K_NUMFMT)?;
                if f == 0 {
                    V::Num(Rc::from(self.gb(p, K_NUMRAW)?))
                } else {
                    let f = f - 1;
                    let m = self.gi(p, K_NUMMANT)?;
                    let t = undecimal(f & 1 == 1, m, (f / 2) as u32).context("bad decimal")?;
                    V::Num(Rc::from(t))
                }
            }
            json::T_STR => {
                if let Some(V::Str(rs)) = r {
                    match self.gi(p, K_STRSAME)? {
                        0 => return Ok(V::Str(rs.clone())),
                        2 => {
                            let (t, d) = tokenize(rs).context("ref string has no digits")?;
                            let mut runs = Vec::with_capacity(d.len());
                            for x in &d {
                                let v = self.gi(p, K_DIGREF)? + x.v;
                                let lz = self.gi(p, K_DIGLZ)?;
                                runs.push((v, lz));
                            }
                            return Ok(V::Str(Rc::from(untokenize(&t, &runs)?)));
                        }
                        1 => {}
                        x => bail!("bad string flag {x}"),
                    }
                }
                V::Str(self.dec_str(p)?)
            }
            json::T_ARR => {
                let ra = match r {
                    Some(V::Arr(x)) => Some(x.clone()),
                    _ => None,
                };
                let n = match &ra {
                    Some(x) => self.gi(p, K_LENREF)? + x.len() as i64,
                    None => self.gi(p, K_LEN)?,
                };
                if n < 0 || n > 1 << 28 {
                    bail!("bad array length");
                }
                let c = self.c.elem_child(p);
                let sib = self.c.o.sib;
                let mut a: Vec<V> = Vec::with_capacity((n as usize).min(1 << 16));
                for i in 0..n as usize {
                    let t = self.gi(c, K_TAG)?;
                    let mut rx = ra.as_ref().and_then(|y| y.get(i)).cloned();
                    if rx.is_none() && sib && i > 0 {
                        rx = Some(a[i - 1].clone());
                    }
                    let v = self.dec(c, t as u8, rx.as_ref(), depth + 1)?;
                    a.push(v);
                }
                V::Arr(Rc::new(a))
            }
            json::T_OBJ => self.dec_obj(p, r, depth)?,
            x => bail!("bad tag {x}"),
        })
    }

    fn dec_str(&mut self, p: u32) -> Result<Bytes> {
        if self.c.o.dict {
            let ix = self.gi(p, K_STRIDX)?;
            if ix > 0 {
                let Some(s) = self.c.pst[p as usize].svec.get(ix as usize - 1) else { bail!("string index out of range") };
                return Ok(s.clone());
            }
        }
        let s: Bytes = if self.c.o.digits {
            let tc = self.gi(p, K_STRTPL)?;
            if tc == 0 {
                Rc::from(self.gb(p, K_STRRAW)?)
            } else {
                let ti = if tc == 1 {
                    let t: Bytes = Rc::from(self.gb(p, K_TPLDEF)?);
                    if (self.c.pst[p as usize].tvec.len() as u32) >= TPL_CAP {
                        bail!("template table full");
                    }
                    self.c.tpl_add(p, &t)
                } else {
                    let ti = (tc - 2) as u32;
                    if ti as usize >= self.c.pst[p as usize].tvec.len() {
                        bail!("template index out of range");
                    }
                    ti
                };
                let t = self.c.pst[p as usize].tvec[ti as usize].clone();
                let nr = n_runs(&t);
                let last = self.c.pst[p as usize].lastdig.remove(&ti);
                if last.as_ref().is_some_and(|l| l.len() != nr) {
                    bail!("digit runs do not match the template");
                }
                let mut runs = Vec::with_capacity(nr);
                let mut now = Vec::with_capacity(nr);
                for j in 0..nr {
                    let pred = last.as_ref().map(|l| l[j]).unwrap_or(0);
                    let v = self.gi(p, K_DIG)? + pred;
                    let lz = self.gi(p, K_DIGLZ)?;
                    runs.push((v, lz));
                    now.push(v);
                }
                self.c.pst[p as usize].lastdig.insert(ti, now);
                Rc::from(untokenize(&t, &runs)?)
            }
        } else {
            Rc::from(self.gb(p, K_STRRAW)?)
        };
        if self.c.o.dict {
            self.c.dict_add(p, &s);
        }
        Ok(s)
    }

    fn dec_obj(&mut self, p: u32, r0: Option<&V>, depth: usize) -> Result<V> {
        let code = self.gi(p, K_SHAPE)?;
        let shape: Rc<Shape> = if code == 0 {
            match r0 {
                Some(V::Obj(rf)) => Rc::new(rf.iter().map(|(k, x)| (k.clone(), x.tag())).collect()),
                _ => bail!("shape 'same as before' without an earlier version"),
            }
        } else {
            let ix = (code - 1) as usize;
            let have = self.c.pst[p as usize].shapes.len();
            if ix < have {
                self.c.pst[p as usize].shapes[ix].clone()
            } else if ix == have {
                let def = self.gb(p, K_SHAPEDEF)?;
                let mut d = Rd::new(&def);
                let n = d.uv()? as usize;
                let mut s: Shape = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    let t = d.u8()?;
                    if t >= json::N_TAGS {
                        bail!("bad tag in shape");
                    }
                    let k = self.c.keys.get(d.bytes()?);
                    s.push((k, t));
                }
                if !d.done() {
                    bail!("shape definition has bytes left over");
                }
                let ix = self.c.shape_add(p, s);
                self.c.pst[p as usize].shapes[ix as usize].clone()
            } else {
                bail!("shape index out of range");
            }
        };
        let idp = id_pos(&self.c.o, shape.iter().map(|(k, t)| (&**k == ID_KEY, *t)));
        let mut vals: Vec<Option<V>> = vec![None; shape.len()];
        let mut held: Option<V> = None;
        let mut idk = None;
        if let Some(ix) = idp {
            let cp = self.c.key_child(p, &shape[ix].0);
            let rid = r0.and_then(|r| get_hint(r, ID_KEY, ix)).cloned();
            let v = self.dec(cp, shape[ix].1, rid.as_ref(), depth + 1)?;
            if id_of(&v).is_none() {
                bail!("id of wrong type");
            }
            held = self.c.lookup_own(p, &v);
            vals[ix] = Some(v);
        } else if self.c.o.derived && self.c.o.ids && r0.is_none() {
            for (i, (k, t)) in shape.iter().enumerate() {
                if *t == json::T_OBJ {
                    let cp = self.c.key_child(p, k);
                    let v = self.dec(cp, *t, None, depth + 1)?;
                    if idk.is_none() {
                        if let Some(id) = v.get(ID_KEY).and_then(id_of) {
                            idk = Some((DERIVED | self.c.pst[cp as usize].name, id));
                        }
                    }
                    vals[i] = Some(v);
                }
            }
            if let Some(k) = &idk {
                held = self.c.idmap.get(k).cloned();
            }
        }
        let r = held.or_else(|| r0.cloned());
        for (i, (k, t)) in shape.iter().enumerate() {
            if vals[i].is_some() {
                continue;
            }
            let cp = self.c.key_child(p, k);
            let rx = r.as_ref().and_then(|r| get_hint(r, k, i)).cloned();
            vals[i] = Some(self.dec(cp, *t, rx.as_ref(), depth + 1)?);
        }
        let f: Vec<(Bytes, V)> = shape.iter().zip(vals).map(|((k, _), v)| (k.clone(), v.unwrap())).collect();
        let v = V::Obj(Rc::new(f));
        if let Some(ix) = idp {
            let id = match &v {
                V::Obj(f) => f[ix].1.clone(),
                _ => unreachable!(),
            };
            self.c.remember_own(p, &id, &v);
        } else if let Some(k) = idk {
            self.c.idmap.insert(k, v.clone());
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(o: Opts, docs: &[(u8, &[u8], &[u8])]) -> Vec<Method> {
        let mut e = Enc::new(o);
        let ms: Vec<Method> = docs.iter().map(|(k, id, b)| e.add(*k, id, b, false)).collect();
        let blk = e.finish().unwrap();
        let mut d = Dec::open(&blk).unwrap();
        for ((k, id, b), m) in docs.iter().zip(&ms) {
            let out = d.next(*k, id, *m == Method::Raw).unwrap();
            assert_eq!(&out[..], *b, "{}", String::from_utf8_lossy(b));
        }
        d.finish_check().unwrap();
        ms
    }

    #[test]
    fn nasty() {
        let docs: Vec<(u8, &[u8], &[u8])> = vec![
            (0, b"a", b"{}"),
            (0, b"a", b"{\"id\":1,\"x\":[1,2,3],\"s\":\"2026-12-19T13:00:00\"}"),
            (0, b"a", b"{\"id\":1,\"x\":[1,2,4,5],\"s\":\"2026-12-19T13:01:00\"}"),
            (0, b"a", b"{\"id\":1,\"x\":[1,2,4,5],\"s\":\"2026-12-19T13:01:00\"}"),
            (0, b"a", b"{\"id\":\"1\",\"x\":null,\"s\":5,\"new\":true}"),
            (1, b"b", b"{\"a\":1,\"a\":2,\"f\":-0.014827655825026292,\"g\":-0,\"h\":1e5,\"big\":123456789012345678901234567890}"),
            (1, b"b", b"{\"a\":1,\"a\":3,\"f\":0.5,\"g\":-0.0,\"h\":1E-5,\"big\":-9223372036854775808}"),
            (1, b"c", b"{\"u\":\"\\u00e5\\\"x\\\\\",\"t\":\"\xc3\xa5\xe2\x82\xac\",\"z\":\"0007-00\"}"),
            (1, b"c", b"{\"u\": [1, 2], \"t\": {\"id\": 9}}\n"),
            (1, b"d", b"{\"a\":1"),
            (1, b"d", b"\x00\xff garbage"),
            (1, b"d", b""),
            (1, b"e", b"  [ ] "),
            (2, b"f", b"[{\"id\":5,\"n\":\"Kalle\"},{\"id\":6,\"n\":\"Olle\"},{\"id\":5,\"n\":\"Kalle\",\"m\":1}]"),
            (2, b"g", b"[\"99999999999999999999999\",\"000\",\"0\",\"a0b00c\"]"),
        ];
        for o in [
            Opts::BEST,
            Opts::PLAIN,
            Opts { refs: true, ids: false, ..Opts::BEST },
            Opts { dict: false, ..Opts::BEST },
            Opts { sib: false, derived: false, ..Opts::BEST },
            Opts { gstr: false, ..Opts::BEST },
        ] {
            let ms = roundtrip(o, &docs);
            assert_eq!(ms[9], Method::Raw);
            assert_eq!(ms[10], Method::Raw);
            assert_eq!(ms[11], Method::Raw);
            assert_eq!(ms[12], Method::Raw); // "[ ]" is neither compact nor python style
            assert_eq!(ms[1], Method::Structured);
        }
    }

    #[test]
    fn decimals() {
        for t in ["0.0349734502343937", "-0.014827655825026292", "12.50", "0.000", "-0.0", "100.5"] {
            match decimal(t.as_bytes()) {
                Some((n, m, f)) => assert_eq!(undecimal(n, m, f).unwrap(), t.as_bytes()),
                None => assert!(t.len() > 19, "{t}"),
            }
        }
        assert!(decimal(b"01.5").is_none());
        assert!(decimal(b"1.5e3").is_none());
    }

    #[test]
    fn corrupt_block_never_panics() {
        // Every flipped byte must give an error or different output, never a panic. A few flips cannot
        // be seen by the codec itself (option bytes this data does not use, slack bits at the end of a
        // compressed group): the block and file sha256 catch those (file::tests::flip_any_byte).
        let doc = b"{\"id\":1,\"x\":[1,2,3],\"s\":\"2026-12-19 13:00:00\",\"name\":\"Good as Caviar\",\"f\":0.0349}";
        let mut e = Enc::new(Opts::BEST);
        e.add(0, b"a", doc, false);
        e.add(0, b"a", doc, false);
        let blk = e.finish().unwrap();
        let mut unseen = 0;
        for i in 0..blk.len() {
            for bit in 0..8 {
                let mut b = blk.clone();
                b[i] ^= 1 << bit;
                let r = std::panic::catch_unwind(|| {
                    Dec::open(&b).and_then(|mut d| {
                        let x = d.next(0, b"a", false)?;
                        let y = d.next(0, b"a", false)?;
                        d.finish_check()?;
                        Ok((x, y))
                    })
                });
                match r {
                    Err(_) => panic!("panic on flip at byte {i} bit {bit}"),
                    Ok(Ok((x, y))) if x[..] == doc[..] && y[..] == doc[..] => unseen += 1,
                    _ => {}
                }
            }
        }
        assert!(unseen * 20 < blk.len() * 8, "{unseen} of {} flips unseen", blk.len() * 8);
    }
}
