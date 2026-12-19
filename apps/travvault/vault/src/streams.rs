//! Byte plumbing: LEB128 varints, zigzag, integer streams with a transform, and the compressors.

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};

pub fn put_uv(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn zz(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

pub fn unzz(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

pub fn put_sv(out: &mut Vec<u8>, v: i64) {
    put_uv(out, zz(v))
}

pub fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_uv(out, b.len() as u64);
    out.extend_from_slice(b);
}

/// A reader over a byte slice that never panics: every read checks its bounds.
pub struct Rd<'a> {
    pub b: &'a [u8],
    pub i: usize,
}

impl<'a> Rd<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Rd { b, i: 0 }
    }
    pub fn uv(&mut self) -> Result<u64> {
        let mut v: u64 = 0;
        let mut shift = 0;
        loop {
            let Some(&c) = self.b.get(self.i) else { bail!("varint runs past the end") };
            self.i += 1;
            if shift >= 64 {
                bail!("varint too long");
            }
            v |= ((c & 0x7f) as u64) << shift;
            if c & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
        }
    }
    pub fn sv(&mut self) -> Result<i64> {
        Ok(unzz(self.uv()?))
    }
    pub fn u8(&mut self) -> Result<u8> {
        let Some(&c) = self.b.get(self.i) else { bail!("byte past the end") };
        self.i += 1;
        Ok(c)
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.b.len() - self.i {
            bail!("{} bytes asked, {} left", n, self.b.len() - self.i);
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.uv()?;
        if n > usize::MAX as u64 {
            bail!("length too big");
        }
        self.take(n as usize)
    }
    pub fn u64le(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }
    pub fn done(&self) -> bool {
        self.i == self.b.len()
    }
}

// ── integer stream transforms ──────────────────────────────────────────
pub const TR_PLAIN: u8 = 0; // zigzag varints
pub const TR_DELTA: u8 = 1; // differences to the value before, zigzag varints

pub fn ints_serialize(v: &[i64], tr: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len());
    match tr {
        TR_DELTA => {
            let mut prev = 0i64;
            for &x in v {
                put_sv(&mut out, x.wrapping_sub(prev));
                prev = x;
            }
        }
        _ => {
            for &x in v {
                put_sv(&mut out, x);
            }
        }
    }
    out
}

pub fn ints_parse(b: &[u8], n: usize, tr: u8) -> Result<Vec<i64>> {
    let mut r = Rd::new(b);
    let mut out = Vec::with_capacity(n.min(b.len()));
    let mut prev = 0i64;
    for _ in 0..n {
        let x = r.sv()?;
        match tr {
            TR_PLAIN => out.push(x),
            TR_DELTA => {
                prev = prev.wrapping_add(x);
                out.push(prev)
            }
            _ => bail!("unknown transform {tr}"),
        }
    }
    if !r.done() {
        bail!("integer stream has {} bytes left over", b.len() - r.i);
    }
    Ok(out)
}

fn vlen(u: u64) -> usize {
    (64 - (u | 1).leading_zeros() as usize).div_ceil(7)
}

/// Pick the transform that gives fewer varint bytes (a cheap stand-in for compressing both).
pub fn ints_pick(v: &[i64]) -> u8 {
    let mut plain = 0usize;
    let mut delta = 0usize;
    let mut prev = 0i64;
    for &x in v {
        plain += vlen(zz(x));
        delta += vlen(zz(x.wrapping_sub(prev)));
        prev = x;
    }
    if delta < plain {
        TR_DELTA
    } else {
        TR_PLAIN
    }
}

// ── compressors ────────────────────────────────────────────────────────
pub const C_STORE: u8 = 0;
pub const C_ZSTD: u8 = 1;
pub const C_XZ: u8 = 2; // LZMA lc=3 lp=0 pb=2 (xz's default: text)
pub const C_XZ0: u8 = 3; // LZMA lc=0 lp=0 pb=0 (numbers as varints)
pub const C_XZ1: u8 = 4; // LZMA lc=1 lp=0 pb=0

/// literal context bits, literal position bits, position bits
fn lzma_params(codec: u8) -> Option<(u32, u32, u32)> {
    match codec {
        C_XZ => Some((3, 0, 2)),
        C_XZ0 => Some((0, 0, 0)),
        C_XZ1 => Some((1, 0, 0)),
        _ => None,
    }
}

fn lzma_dict(n: usize) -> u32 {
    (n as u64).next_power_of_two().clamp(1 << 16, 64 << 20) as u32
}

/// the .lzma header: properties byte, the dictionary size, size unknown (end marker)
fn lzma_header(codec: u8, n: usize) -> [u8; 13] {
    let (lc, lp, pb) = lzma_params(codec).unwrap_or((3, 0, 2));
    let mut h = [0xffu8; 13];
    h[0] = ((pb * 5 + lp) * 9 + lc) as u8;
    h[1..5].copy_from_slice(&lzma_dict(n).to_le_bytes());
    h
}

pub fn compress(codec: u8, raw: &[u8]) -> Result<Vec<u8>> {
    Ok(match codec {
        C_STORE => raw.to_vec(),
        C_ZSTD => {
            let mut e = zstd::stream::Encoder::new(Vec::new(), 19)?;
            e.long_distance_matching(true)?;
            e.window_log(27)?;
            e.include_checksum(false)?;
            e.include_contentsize(false)?;
            e.write_all(raw)?;
            e.finish()?
        }
        C_XZ | C_XZ0 | C_XZ1 => {
            // LZMA at xz -9e settings with a dictionary no bigger than the data needs (less memory,
            // same output). The 13-byte .lzma header is left out: it is always lzma_header(codec, len).
            let (lc, lp, pb) = lzma_params(codec).unwrap();
            let mut opts = xz2::stream::LzmaOptions::new_preset(9 | 0x8000_0000)?;
            opts.dict_size(lzma_dict(raw.len()));
            opts.literal_context_bits(lc);
            opts.literal_position_bits(lp);
            opts.position_bits(pb);
            let s = xz2::stream::Stream::new_lzma_encoder(&opts)?;
            let mut e = xz2::write::XzEncoder::new_stream(Vec::new(), s);
            e.write_all(raw)?;
            let mut z = e.finish()?;
            if z.len() < 13 || z[..13] != lzma_header(codec, raw.len()) {
                bail!("unexpected LZMA header");
            }
            z.drain(..13);
            z
        }
        _ => bail!("unknown codec {codec}"),
    })
}

pub fn decompress(codec: u8, comp: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    let out = match codec {
        C_STORE => comp.to_vec(),
        C_ZSTD => {
            let mut d = zstd::stream::Decoder::new(comp)?;
            d.window_log_max(27)?;
            let mut out = Vec::with_capacity(raw_len.min(1 << 30));
            d.take(raw_len as u64 + 1).read_to_end(&mut out).context("zstd")?;
            out
        }
        C_XZ | C_XZ0 | C_XZ1 => {
            let s = xz2::stream::Stream::new_lzma_decoder(1 << 30)?;
            let head = lzma_header(codec, raw_len);
            let mut d = xz2::read::XzDecoder::new_stream(head.as_slice().chain(comp), s);
            let mut out = Vec::with_capacity(raw_len.min(1 << 30));
            (&mut d).take(raw_len as u64 + 1).read_to_end(&mut out).context("lzma")?;
            out
        }
        _ => bail!("unknown codec {codec}"),
    };
    if out.len() != raw_len {
        bail!("decompressed {} bytes, expected {}", out.len(), raw_len);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn varints() {
        let v = vec![0, 1, -1, 63, -64, 64, i64::MAX, i64::MIN, 123456789];
        for tr in [TR_PLAIN, TR_DELTA] {
            let b = ints_serialize(&v, tr);
            assert_eq!(ints_parse(&b, v.len(), tr).unwrap(), v);
        }
        assert!(ints_parse(&[0x80], 1, TR_PLAIN).is_err());
    }
    #[test]
    fn codecs() {
        let raw: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        for c in [C_STORE, C_ZSTD, C_XZ, C_XZ0, C_XZ1] {
            let z = compress(c, &raw).unwrap();
            assert_eq!(decompress(c, &z, raw.len()).unwrap(), raw);
            assert!(decompress(c, &z, raw.len() + 1).is_err());
        }
    }
}
