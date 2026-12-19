//! An exact JSON reader: it keeps everything needed to give the same bytes back.
//!
//! Strings and object keys are kept as the raw bytes between their quotes (escapes as written), numbers
//! as their text unless the text is a canonical 64-bit integer, objects as ordered lists of pairs (so
//! duplicate keys and key order survive). The layout between tokens must be one of two styles: compact
//! (`{"a":1,"b":[1,2]}`, what ATG sends) or Python's default (`{"a": 1, "b": [1, 2]}`); whitespace before
//! and after the value is kept as is. Anything else (other spacing, broken JSON, deep nesting) is refused,
//! and the caller stores that document's bytes as they are.

use std::collections::HashMap;
use std::rc::Rc;

pub type Bytes = Rc<[u8]>;

#[derive(Clone, Debug)]
pub enum V {
    Null,
    Bool(bool),
    /// a number whose text is exactly what i64's Display gives
    Int(i64),
    /// any other number (fraction, exponent, -0, too big): its text
    Num(Bytes),
    /// raw bytes between the quotes
    Str(Bytes),
    Arr(Rc<Vec<V>>),
    Obj(Rc<Vec<(Bytes, V)>>),
}

impl V {
    pub fn tag(&self) -> u8 {
        match self {
            V::Null => T_NULL,
            V::Bool(_) => T_BOOL,
            V::Int(_) => T_INT,
            V::Num(_) => T_NUM,
            V::Str(_) => T_STR,
            V::Arr(_) => T_ARR,
            V::Obj(_) => T_OBJ,
        }
    }
    /// first value under `key` in an object
    pub fn get(&self, key: &[u8]) -> Option<&V> {
        match self {
            V::Obj(f) => f.iter().find(|(k, _)| &**k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

pub const T_NULL: u8 = 0;
pub const T_BOOL: u8 = 1;
pub const T_INT: u8 = 2;
pub const T_NUM: u8 = 3;
pub const T_STR: u8 = 4;
pub const T_ARR: u8 = 5;
pub const T_OBJ: u8 = 6;
pub const N_TAGS: u8 = 7;

pub const STYLE_COMPACT: u8 = 0;
pub const STYLE_PYTHON: u8 = 1;

#[derive(Debug)]
pub struct Doc {
    pub root: V,
    pub style: u8,
    pub pre: Vec<u8>,
    pub post: Vec<u8>,
}

const MAX_DEPTH: usize = 200;

/// Shares key bytes between documents (keys repeat millions of times).
#[derive(Default)]
pub struct Interner {
    map: HashMap<Box<[u8]>, Bytes>,
}

impl Interner {
    pub fn get(&mut self, b: &[u8]) -> Bytes {
        if let Some(r) = self.map.get(b) {
            return r.clone();
        }
        let r: Bytes = Rc::from(b);
        if self.map.len() < 200_000 {
            self.map.insert(b.into(), r.clone());
        }
        r
    }
}

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

struct P<'a, 'i> {
    s: &'a [u8],
    i: usize,
    keys: &'i mut Interner,
}

impl<'a, 'i> P<'a, 'i> {
    fn ws(&mut self) {
        while self.i < self.s.len() && is_ws(self.s[self.i]) {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn lit(&mut self, w: &[u8]) -> Option<()> {
        if self.s[self.i..].starts_with(w) {
            self.i += w.len();
            Some(())
        } else {
            None
        }
    }
    fn string(&mut self) -> Option<&'a [u8]> {
        // at the opening quote
        self.i += 1;
        let start = self.i;
        loop {
            let rest = &self.s[self.i..];
            let j = rest.iter().position(|&c| c == b'"' || c == b'\\')?;
            self.i += j;
            if self.s[self.i] == b'"' {
                let out = &self.s[start..self.i];
                self.i += 1;
                return Some(out);
            }
            // a backslash: the next byte is taken as it is
            self.i += 2;
            if self.i > self.s.len() {
                return None;
            }
        }
    }
    fn number(&mut self) -> Option<V> {
        let s = self.s;
        let start = self.i;
        let mut i = self.i;
        if s.get(i) == Some(&b'-') {
            i += 1;
        }
        match s.get(i) {
            Some(b'0') => i += 1,
            Some(c) if c.is_ascii_digit() => {
                while s.get(i).is_some_and(|c| c.is_ascii_digit()) {
                    i += 1;
                }
            }
            _ => return None,
        }
        let mut plain = true;
        if s.get(i) == Some(&b'.') {
            plain = false;
            i += 1;
            let d = i;
            while s.get(i).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
            }
            if i == d {
                return None;
            }
        }
        if matches!(s.get(i), Some(b'e') | Some(b'E')) {
            plain = false;
            i += 1;
            if matches!(s.get(i), Some(b'+') | Some(b'-')) {
                i += 1;
            }
            let d = i;
            while s.get(i).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
            }
            if i == d {
                return None;
            }
        }
        self.i = i;
        let text = &s[start..i];
        if plain {
            if let Some(v) = canonical_int(text) {
                return Some(V::Int(v));
            }
        }
        Some(V::Num(Rc::from(text)))
    }
    fn value(&mut self, depth: usize) -> Option<V> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.ws();
        match self.peek()? {
            b'{' => {
                self.i += 1;
                let mut f = Vec::new();
                self.ws();
                if self.peek()? == b'}' {
                    self.i += 1;
                    return Some(V::Obj(Rc::new(f)));
                }
                loop {
                    self.ws();
                    if self.peek()? != b'"' {
                        return None;
                    }
                    let k = self.string()?;
                    let k = self.keys.get(k);
                    self.ws();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.i += 1;
                    let v = self.value(depth + 1)?;
                    f.push((k, v));
                    self.ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            return Some(V::Obj(Rc::new(f)));
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.peek()? == b']' {
                    self.i += 1;
                    return Some(V::Arr(Rc::new(a)));
                }
                loop {
                    a.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Some(V::Arr(Rc::new(a)));
                        }
                        _ => return None,
                    }
                }
            }
            b'"' => {
                let s = self.string()?;
                Some(V::Str(Rc::from(s)))
            }
            b't' => self.lit(b"true").map(|_| V::Bool(true)),
            b'f' => self.lit(b"false").map(|_| V::Bool(false)),
            b'n' => self.lit(b"null").map(|_| V::Null),
            _ => self.number(),
        }
    }
}

/// The value of an integer text if writing that value gives the same text back.
pub fn canonical_int(t: &[u8]) -> Option<i64> {
    if t.is_empty() || t.len() > 20 {
        return None;
    }
    let s = std::str::from_utf8(t).ok()?;
    let v: i64 = s.parse().ok()?;
    if v.to_string().as_bytes() == t {
        Some(v)
    } else {
        None
    }
}

/// Parse a document for exact storage. None: store its bytes as they are.
pub fn parse(bytes: &[u8], keys: &mut Interner) -> Option<Doc> {
    let a = bytes.iter().position(|&c| !is_ws(c))?;
    let b = bytes.len() - bytes.iter().rev().position(|&c| !is_ws(c))?;
    let body = &bytes[a..b];
    let mut p = P { s: body, i: 0, keys };
    let root = p.value(0)?;
    if p.i != body.len() {
        return None;
    }
    let mut out = Vec::with_capacity(body.len());
    for style in [STYLE_COMPACT, STYLE_PYTHON] {
        out.clear();
        write(&root, style, &mut out);
        if out == body {
            return Some(Doc { root, style, pre: bytes[..a].to_vec(), post: bytes[b..].to_vec() });
        }
    }
    None
}

#[cfg(test)]
pub fn write_doc(d: &Doc, out: &mut Vec<u8>) {
    out.extend_from_slice(&d.pre);
    write(&d.root, d.style, out);
    out.extend_from_slice(&d.post);
}

pub fn write(v: &V, style: u8, out: &mut Vec<u8>) {
    let (comma, colon): (&[u8], &[u8]) = if style == STYLE_PYTHON { (b", ", b": ") } else { (b",", b":") };
    match v {
        V::Null => out.extend_from_slice(b"null"),
        V::Bool(true) => out.extend_from_slice(b"true"),
        V::Bool(false) => out.extend_from_slice(b"false"),
        V::Int(i) => {
            let mut b = itoa_buf(*i);
            out.append(&mut b);
        }
        V::Num(t) => out.extend_from_slice(t),
        V::Str(s) => {
            out.push(b'"');
            out.extend_from_slice(s);
            out.push(b'"');
        }
        V::Arr(a) => {
            out.push(b'[');
            for (n, x) in a.iter().enumerate() {
                if n > 0 {
                    out.extend_from_slice(comma);
                }
                write(x, style, out);
            }
            out.push(b']');
        }
        V::Obj(f) => {
            out.push(b'{');
            for (n, (k, x)) in f.iter().enumerate() {
                if n > 0 {
                    out.extend_from_slice(comma);
                }
                out.push(b'"');
                out.extend_from_slice(k);
                out.push(b'"');
                out.extend_from_slice(colon);
                write(x, style, out);
            }
            out.push(b'}');
        }
    }
}

fn itoa_buf(i: i64) -> Vec<u8> {
    i.to_string().into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rt(s: &[u8]) -> Option<Vec<u8>> {
        let mut k = Interner::default();
        let d = parse(s, &mut k)?;
        let mut o = Vec::new();
        write_doc(&d, &mut o);
        Some(o)
    }
    #[test]
    fn exact() {
        for s in [
            &b"{}"[..],
            b"[]",
            b"{\"a\":1,\"a\":2}",
            b"{\"a\": [1, 2, {\"b\": null}], \"c\": true}",
            b"  {\"x\":-0.014827655825026292,\"y\":-0,\"z\":12345678901234567890123}\n",
            b"\"\\u00e5\\\"\\\\\"",
            b"[1e5,1E-5,0.0,-1.50]",
            b"{\"\":\"\"}",
        ] {
            assert_eq!(rt(s).as_deref(), Some(s), "{}", String::from_utf8_lossy(s));
        }
    }
    #[test]
    fn refused() {
        for s in [&b"{"[..], b"{\"a\":1", b"{\"a\" :1}", b"[1 ,2]", b"\xff\xfe", b"", b"   ", b"01", b"[1,]", b"{\"a\":1}x"] {
            assert!(rt(s).is_none(), "{}", String::from_utf8_lossy(s));
        }
    }
}
