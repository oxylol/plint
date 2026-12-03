//! The price table exported by `stocks/search/export.py`: one .npy per field, day by stock, row-major.

use std::fs;
use std::io::{self, Read};
use std::path::Path;

pub struct Market {
    pub t: usize,
    pub n: usize,
    pub days: Vec<i32>,
    pub o: Vec<f32>,
    pub c: Vec<f32>,
    pub ret: Vec<f32>,
    pub ovn: Vec<f32>,
    pub intr: Vec<f32>,
    pub adv: Vec<f32>,
    pub sig: Vec<f32>,
    pub member: Vec<u8>,
    pub gone: Vec<u8>,
    pub syms: Vec<String>,
    pub index: usize,
    pub cash: usize,
    pub slip_bps: f64,
    pub impact: f64,
    pub fx_fee_bps: f64,
    pub start_cash: f64,
}

/// A .npy file: its shape and its raw little-endian data, for the three kinds the export writes.
pub struct Npy {
    pub shape: Vec<usize>,
    pub descr: String,
    pub data: Vec<u8>,
}

pub fn read_npy(path: &Path) -> io::Result<Npy> {
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: not a .npy file", path.display())));
    }
    let hlen = if magic[6] == 1 {
        let mut b = [0u8; 2];
        f.read_exact(&mut b)?;
        u16::from_le_bytes(b) as usize
    } else {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        u32::from_le_bytes(b) as usize
    };
    let mut h = vec![0u8; hlen];
    f.read_exact(&mut h)?;
    let header = String::from_utf8_lossy(&h).to_string();
    let field = |key: &str| -> Option<String> {
        let at = header.find(key)? + key.len();
        let rest = &header[at..];
        let rest = rest.trim_start_matches(|c: char| c == ':' || c == ' ' || c == '\'');
        let end = if key.contains("shape") { rest.find(')')? + 1 } else { rest.find(|c: char| c == '\'' || c == ',')? };
        Some(rest[..end].to_string())
    };
    let descr = field("'descr'").unwrap_or_default();
    if header.contains("'fortran_order': True") {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: Fortran order", path.display())));
    }
    let shape_s = field("'shape'").unwrap_or_default();
    let shape: Vec<usize> = shape_s
        .trim_matches(|c: char| c == '(' || c == ')')
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    let mut data = Vec::new();
    f.read_to_end(&mut data)?;
    Ok(Npy { shape, descr, data })
}

impl Npy {
    pub fn f32(&self) -> Vec<f32> {
        assert!(self.descr.ends_with("f4"), "expected float32, got {}", self.descr);
        self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
    pub fn f64(&self) -> Vec<f64> {
        assert!(self.descr.ends_with("f8"), "expected float64, got {}", self.descr);
        self.data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
    }
    pub fn i32(&self) -> Vec<i32> {
        assert!(self.descr.ends_with("i4"), "expected int32, got {}", self.descr);
        self.data.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
    pub fn u8(&self) -> Vec<u8> {
        assert!(self.descr.ends_with("u1") || self.descr.ends_with("b1"), "expected uint8, got {}", self.descr);
        self.data.clone()
    }
}

/// The few values of meta.json the scorer needs, without a JSON library: a flat object of numbers and
/// strings plus the symbol list.
pub(crate) fn json_num(s: &str, key: &str) -> Option<f64> {
    let at = s.find(&format!("\"{key}\""))? + key.len() + 2;
    let rest = s[at..].trim_start_matches(|c: char| c == ':' || c == ' ');
    let end = rest.find(|c: char| c == ',' || c == '}')?;
    rest[..end].trim().parse().ok()
}

pub(crate) fn json_str(s: &str, key: &str) -> Option<String> {
    let at = s.find(&format!("\"{key}\""))? + key.len() + 2;
    let rest = s[at..].trim_start_matches(|c: char| c == ':' || c == ' ');
    let rest = rest.strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string())
}

pub(crate) fn json_syms(s: &str) -> Vec<String> {
    let at = match s.find("\"syms\"") {
        Some(a) => a,
        None => return vec![],
    };
    let rest = &s[at..];
    let open = rest.find('[').unwrap();
    let close = rest.find(']').unwrap();
    rest[open + 1..close].split(',').map(|x| x.trim().trim_matches('"').to_string()).filter(|x| !x.is_empty()).collect()
}

impl Market {
    pub fn load(dir: &Path) -> io::Result<Market> {
        let meta = fs::read_to_string(dir.join("meta.json"))?;
        let syms = json_syms(&meta);
        let index_sym = json_str(&meta, "index").unwrap_or_else(|| "SPY".into());
        let cash_sym = json_str(&meta, "cash").unwrap_or_else(|| "BIL".into());
        let rd = |name: &str| read_npy(&dir.join(format!("{name}.npy")));
        let days = rd("days")?.i32();
        let o = rd("o")?;
        let (t, n) = (o.shape[0], o.shape[1]);
        let pos = |s: &str| syms.iter().position(|x| x == s).unwrap_or(usize::MAX);
        let m = Market {
            t,
            n,
            days,
            o: o.f32(),
            c: rd("c")?.f32(),
            ret: rd("ret")?.f32(),
            ovn: rd("ovn")?.f32(),
            intr: rd("intr")?.f32(),
            adv: rd("adv")?.f32(),
            sig: rd("sig")?.f32(),
            member: rd("member")?.u8(),
            gone: rd("gone")?.u8(),
            index: pos(&index_sym),
            cash: pos(&cash_sym),
            syms,
            slip_bps: json_num(&meta, "slip_bps").unwrap_or(1.0),
            impact: json_num(&meta, "impact").unwrap_or(1.0),
            fx_fee_bps: json_num(&meta, "fx_fee_bps").unwrap_or(25.0),
            start_cash: json_num(&meta, "start_cash").unwrap_or(10_000.0),
        };
        assert_eq!(m.c.len(), t * n);
        assert_eq!(m.member.len(), t * n);
        assert_eq!(m.gone.len(), n);
        assert_eq!(m.syms.len(), n, "meta.json symbols do not match the arrays");
        assert!(m.index < n, "the index fund is not in the table");
        Ok(m)
    }

    /// The row of the first trading day on or after `d`, and of the last on or before it.
    pub fn row_from(&self, d: i32) -> usize {
        self.days.partition_point(|&x| x < d)
    }
    pub fn row_to(&self, d: i32) -> usize {
        self.days.partition_point(|&x| x <= d).saturating_sub(1)
    }
}
