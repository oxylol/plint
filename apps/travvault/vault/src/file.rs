//! Vault files: a header, blocks of documents (codec.rs), an index of every document, and a footer.
//!
//! ```text
//! "TRVVLT" u16le(version=1)
//! block 0 .. block n-1                  each decodes on its own
//! index                                 compressed (raw LZMA2), see write_index
//! footer (72 bytes): u64le index offset, u64le index stored length, u64le index raw length,
//!                    u8 index codec, 7 zero bytes, sha256 of every byte before the footer, "TRVVEND\0"
//! ```
//! A file is written to a temporary name, read back from disk, every document decoded and its sha256
//! compared with the input's, and only then renamed to its final name.

use crate::codec::{Dec, Enc, Method, Opts};
use crate::spoolidx;
use crate::streams::*;
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 6] = b"TRVVLT";
pub const VERSION: u16 = 1;
pub const END: &[u8; 8] = b"TRVVEND\0";
pub const FOOTER: usize = 72;

pub const M_STRUCT: u8 = 0;
pub const M_RAW: u8 = 1;
/// the spool's index.jsonl, coded against the file's other documents (spoolidx.rs), alone in its block
pub const M_INDEX: u8 = 2;

/// first byte of a block: 1 = codec block (codec.rs), 2 = the spool index
pub const BLOCK_INDEX: u8 = 2;

#[derive(Clone, Debug, Default)]
pub struct Meta {
    pub kind: String,
    pub docid: Vec<u8>,
    /// where the file sits in the layout it came from, e.g. games/V75_2012-01-07_5_5.json
    pub relpath: Vec<u8>,
    /// when it was fetched (ns since 1970 UTC)
    pub fetch_ns: i64,
    /// the file's modification time (ns)
    pub mtime_ns: i64,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub meta: Meta,
    pub len: u64,
    pub sha: [u8; 32],
    pub method: u8,
    #[allow(dead_code)]
    pub block: u32,
}

#[derive(Clone, Debug)]
pub struct BlockInfo {
    pub offset: u64,
    pub len: u64,
    pub first: u32,
    pub ndocs: u32,
    pub sha: [u8; 32],
}

pub enum Src {
    File(PathBuf),
    Mem(Vec<u8>),
}

impl Src {
    pub fn read(&self) -> Result<Vec<u8>> {
        match self {
            Src::File(p) => fs::read(p).with_context(|| format!("reading {}", p.display())),
            Src::Mem(b) => Ok(b.clone()),
        }
    }
}

pub struct Input {
    pub meta: Meta,
    pub src: Src,
    /// documents with the same block number go in one block (in input order)
    pub block: u32,
    /// the spool's index.jsonl (must be alone in the last block)
    pub index: bool,
}

#[derive(Default, Debug, Clone)]
pub struct Summary {
    pub docs: u64,
    pub raw_bytes: u64,
    pub file_bytes: u64,
    pub raw_docs: u64,
    pub raw_docs_bytes: u64,
    pub restarts: u64,
    pub blocks: u64,
    /// documents that are not JSON at all (truncated, empty, other): stored raw by design
    pub not_json: Vec<String>,
}

pub fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Encode one block, decode it back and compare every document; documents that do not come back
/// exactly are stored raw and the block is encoded again.
fn build_block(opts: Opts, kinds: &HashMap<String, u8>, docs: &[&Input], entries: &mut Vec<Entry>, sum: &mut Summary, block_no: u32) -> Result<Vec<u8>> {
    let mut force: Vec<bool> = vec![false; docs.len()];
    let mut tries = 0;
    loop {
        let mut enc = Enc::new(opts);
        let mut es: Vec<Entry> = Vec::with_capacity(docs.len());
        let mut not_json = Vec::new();
        for (i, d) in docs.iter().enumerate() {
            let b = d.src.read()?;
            let k = kinds[&d.meta.kind];
            let m = enc.add(k, &d.meta.docid, &b, force[i]);
            if m == Method::Raw && !force[i] {
                not_json.push(String::from_utf8_lossy(&d.meta.relpath).into_owned());
            }
            es.push(Entry {
                meta: d.meta.clone(),
                len: b.len() as u64,
                sha: sha256(&b),
                method: if m == Method::Raw { M_RAW } else { M_STRUCT },
                block: block_no,
            });
        }
        let blk = enc.finish()?;
        // read it back as a reader would
        let bad = check_block(&blk, kinds, &es);
        match bad {
            Ok(()) => {
                for e in &es {
                    sum.docs += 1;
                    sum.raw_bytes += e.len;
                    if e.method == M_RAW {
                        sum.raw_docs += 1;
                        sum.raw_docs_bytes += e.len;
                    }
                }
                sum.not_json.extend(not_json);
                entries.extend(es);
                return Ok(blk);
            }
            Err((i, why)) => {
                tries += 1;
                sum.restarts += 1;
                eprintln!("  block {block_no}: document {} did not come back exactly ({why}); storing it raw", String::from_utf8_lossy(&docs[i.min(docs.len() - 1)].meta.relpath));
                if tries > 50 || i >= docs.len() {
                    force.iter_mut().for_each(|f| *f = true);
                } else {
                    force[i] = true;
                }
                if tries > 52 {
                    bail!("block {block_no} cannot be stored even raw");
                }
            }
        }
    }
}

fn bodies_of(entries: &[Entry]) -> Vec<spoolidx::Body<'_>> {
    entries
        .iter()
        .filter(|e| e.method != M_INDEX)
        .map(|e| spoolidx::Body { kind: e.meta.kind.as_str(), id: &e.meta.docid, relpath: &e.meta.relpath, len: e.len, sha: e.sha })
        .collect()
}

fn build_index_block(d: &Input, entries: &mut Vec<Entry>, sum: &mut Summary, block_no: u32) -> Result<Vec<u8>> {
    let b = d.src.read()?;
    let payload = spoolidx::encode(&b, &bodies_of(entries))?;
    let mut blk = vec![BLOCK_INDEX];
    put_uv(&mut blk, payload.len() as u64);
    blk.extend_from_slice(&compress(C_XZ, &payload)?);
    if std::env::var_os("TV_DUMP").is_some() {
        eprintln!("index.jsonl: {} bytes, {} lines -> payload {} -> block {}", b.len(), b.iter().filter(|&&c| c == b'\n').count(), payload.len(), blk.len());
    }
    let e = Entry { meta: d.meta.clone(), len: b.len() as u64, sha: sha256(&b), method: M_INDEX, block: block_no };
    let back = decode_index_block(&blk, &bodies_of(entries))?;
    if back != b {
        bail!("index.jsonl did not come back exactly");
    }
    sum.docs += 1;
    sum.raw_bytes += e.len;
    entries.push(e);
    Ok(blk)
}

fn decode_index_block(blk: &[u8], bodies: &[spoolidx::Body]) -> Result<Vec<u8>> {
    let mut r = Rd::new(blk);
    if r.u8()? != BLOCK_INDEX {
        bail!("not an index block");
    }
    let n = r.uv()? as usize;
    if n > 1 << 30 {
        bail!("index block too big");
    }
    let payload = decompress(C_XZ, &blk[r.i..], n)?;
    spoolidx::decode(&payload, bodies)
}

/// Ok, or the index (within the block) of the first document that does not decode to its hash.
fn check_block(blk: &[u8], kinds: &HashMap<String, u8>, es: &[Entry]) -> std::result::Result<(), (usize, String)> {
    let mut d = Dec::open(blk).map_err(|e| (0, format!("{e:#}")))?;
    for (i, e) in es.iter().enumerate() {
        let out = d.next(kinds[&e.meta.kind], &e.meta.docid, e.method == M_RAW).map_err(|x| (i, format!("{x:#}")))?;
        if out.len() as u64 != e.len || sha256(&out) != e.sha {
            return Err((i, "bytes differ".into()));
        }
    }
    d.finish_check().map_err(|x| (es.len(), format!("{x:#}")))?;
    Ok(())
}

fn write_index(info: &str, kinds: &[String], blocks: &[BlockInfo], entries: &[Entry]) -> Vec<u8> {
    let mut o = Vec::new();
    o.push(1u8);
    put_bytes(&mut o, info.as_bytes());
    put_uv(&mut o, kinds.len() as u64);
    for k in kinds {
        put_bytes(&mut o, k.as_bytes());
    }
    put_uv(&mut o, blocks.len() as u64);
    for b in blocks {
        put_uv(&mut o, b.offset);
        put_uv(&mut o, b.len);
        put_uv(&mut o, b.ndocs as u64);
        o.extend_from_slice(&b.sha);
    }
    put_uv(&mut o, entries.len() as u64);
    let kix: HashMap<&str, u8> = kinds.iter().enumerate().map(|(i, k)| (k.as_str(), i as u8)).collect();
    for e in entries {
        o.push(kix[e.meta.kind.as_str()]);
    }
    for e in entries {
        o.push(e.method);
    }
    for e in entries {
        put_uv(&mut o, e.len);
    }
    let mut prev = 0i64;
    for e in entries {
        put_sv(&mut o, e.meta.fetch_ns.wrapping_sub(prev));
        prev = e.meta.fetch_ns;
    }
    for e in entries {
        put_sv(&mut o, e.meta.mtime_ns.wrapping_sub(e.meta.fetch_ns));
    }
    for e in entries {
        put_bytes(&mut o, &e.meta.docid);
    }
    for e in entries {
        put_bytes(&mut o, &e.meta.relpath);
    }
    for e in entries {
        o.extend_from_slice(&e.sha);
    }
    o
}

fn read_index(b: &[u8]) -> Result<(String, Vec<String>, Vec<BlockInfo>, Vec<Entry>)> {
    let mut r = Rd::new(b);
    if r.u8()? != 1 {
        bail!("index version not known");
    }
    let info = String::from_utf8(r.bytes()?.to_vec())?;
    let nk = r.uv()? as usize;
    if nk > 255 {
        bail!("too many kinds");
    }
    let mut kinds = Vec::new();
    for _ in 0..nk {
        kinds.push(String::from_utf8(r.bytes()?.to_vec())?);
    }
    let nb = r.uv()? as usize;
    let mut blocks = Vec::with_capacity(nb.min(1 << 16));
    let mut first = 0u32;
    for _ in 0..nb {
        let offset = r.uv()?;
        let len = r.uv()?;
        let ndocs = r.uv()? as u32;
        let sha: [u8; 32] = r.take(32)?.try_into().unwrap();
        blocks.push(BlockInfo { offset, len, first, ndocs, sha });
        first = first.checked_add(ndocs).context("doc count overflow")?;
    }
    let n = r.uv()? as usize;
    if n != first as usize {
        bail!("index: blocks hold {first} documents, index lists {n}");
    }
    let mut es: Vec<Entry> = Vec::with_capacity(n.min(1 << 22));
    let mut bi = 0u32;
    let mut left = blocks.first().map(|b| b.ndocs).unwrap_or(0);
    for _ in 0..n {
        while left == 0 {
            bi += 1;
            left = blocks.get(bi as usize).context("index: block table short")?.ndocs;
        }
        left -= 1;
        let k = r.u8()? as usize;
        let kind = kinds.get(k).context("index: kind out of range")?.clone();
        es.push(Entry { meta: Meta { kind, ..Default::default() }, len: 0, sha: [0; 32], method: 0, block: bi });
    }
    for e in es.iter_mut() {
        e.method = r.u8()?;
        if e.method > M_INDEX {
            bail!("index: unknown method");
        }
    }
    for e in es.iter_mut() {
        e.len = r.uv()?;
    }
    let mut prev = 0i64;
    for e in es.iter_mut() {
        prev = prev.wrapping_add(r.sv()?);
        e.meta.fetch_ns = prev;
    }
    for e in es.iter_mut() {
        e.meta.mtime_ns = e.meta.fetch_ns.wrapping_add(r.sv()?);
    }
    for e in es.iter_mut() {
        e.meta.docid = r.bytes()?.to_vec();
    }
    for e in es.iter_mut() {
        e.meta.relpath = r.bytes()?.to_vec();
    }
    for e in es.iter_mut() {
        e.sha = r.take(32)?.try_into().unwrap();
    }
    if !r.done() {
        bail!("index has bytes left over");
    }
    Ok((info, kinds, blocks, es))
}

/// Pack the inputs into `dest` (written as dest.tmp, checked from disk, then renamed).
pub fn write_file(dest: &Path, inputs: &[Input], opts: Opts, info: &str) -> Result<Summary> {
    let mut kinds: Vec<String> = Vec::new();
    let mut kix: HashMap<String, u8> = HashMap::new();
    for i in inputs {
        if !kix.contains_key(&i.meta.kind) {
            if kinds.len() >= 255 {
                bail!("more than 255 kinds in one file");
            }
            kix.insert(i.meta.kind.clone(), kinds.len() as u8);
            kinds.push(i.meta.kind.clone());
        }
    }
    // blocks in order of first appearance
    let mut order: Vec<u32> = Vec::new();
    let mut by_block: HashMap<u32, Vec<&Input>> = HashMap::new();
    for i in inputs {
        by_block.entry(i.block).or_insert_with(|| {
            order.push(i.block);
            Vec::new()
        });
        by_block.get_mut(&i.block).unwrap().push(i);
    }
    if dest.exists() {
        bail!("{} exists: vault files are never rewritten", dest.display());
    }
    let tmp = dest.with_extension("tmp");
    let mut f = fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut hasher = Sha256::new();
    let mut head = Vec::new();
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&VERSION.to_le_bytes());
    f.write_all(&head)?;
    hasher.update(&head);
    let mut off = head.len() as u64;
    let mut sum = Summary::default();
    let mut entries: Vec<Entry> = Vec::with_capacity(inputs.len());
    let mut blocks: Vec<BlockInfo> = Vec::new();
    for (bn, b) in order.iter().enumerate() {
        let docs = &by_block[b];
        let first = entries.len() as u32;
        let blk = if docs.iter().any(|d| d.index) {
            if docs.len() != 1 || bn + 1 != order.len() {
                bail!("index.jsonl must be alone in the last block");
            }
            build_index_block(docs[0], &mut entries, &mut sum, bn as u32)?
        } else {
            build_block(opts, &kix, docs, &mut entries, &mut sum, bn as u32)?
        };
        f.write_all(&blk)?;
        hasher.update(&blk);
        blocks.push(BlockInfo { offset: off, len: blk.len() as u64, first, ndocs: docs.len() as u32, sha: sha256(&blk) });
        off += blk.len() as u64;
    }
    let idx = write_index(info, &kinds, &blocks, &entries);
    let z = compress(C_XZ, &idx)?;
    f.write_all(&z)?;
    hasher.update(&z);
    let mut foot = Vec::with_capacity(FOOTER);
    foot.extend_from_slice(&off.to_le_bytes());
    foot.extend_from_slice(&(z.len() as u64).to_le_bytes());
    foot.extend_from_slice(&(idx.len() as u64).to_le_bytes());
    foot.push(C_XZ);
    foot.extend_from_slice(&[0u8; 7]);
    foot.extend_from_slice(&hasher.finalize());
    foot.extend_from_slice(END);
    f.write_all(&foot)?;
    f.sync_all()?;
    drop(f);
    sum.blocks = blocks.len() as u64;
    // read back from disk and check every document against the input's hash
    let rd = Reader::open(&tmp)?;
    let n = rd.verify(|_, _| {})?;
    if n != entries.len() as u64 {
        bail!("read back {n} documents, wrote {}", entries.len());
    }
    for (a, b) in rd.entries.iter().zip(&entries) {
        if a.sha != b.sha || a.len != b.len || a.meta.relpath != b.meta.relpath || a.meta.mtime_ns != b.meta.mtime_ns || a.meta.fetch_ns != b.meta.fetch_ns || a.meta.docid != b.meta.docid {
            bail!("index read back differs for {}", String::from_utf8_lossy(&b.meta.relpath));
        }
    }
    sum.file_bytes = fs::metadata(&tmp)?.len();
    fs::rename(&tmp, dest)?;
    Ok(sum)
}

pub struct Reader {
    pub path: PathBuf,
    pub info: String,
    #[allow(dead_code)]
    pub version: u16,
    pub kinds: Vec<String>,
    pub blocks: Vec<BlockInfo>,
    pub entries: Vec<Entry>,
    pub size: u64,
    footer_sha: [u8; 32],
    body_len: u64,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Reader> {
        let mut f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let size = f.metadata()?.len();
        if size < (8 + FOOTER) as u64 {
            bail!("{}: too short to be a vault file", path.display());
        }
        let mut head = [0u8; 8];
        f.read_exact(&mut head)?;
        if &head[..6] != MAGIC {
            bail!("{}: not a vault file", path.display());
        }
        let version = u16::from_le_bytes([head[6], head[7]]);
        if version != VERSION {
            bail!("{}: format version {version}; this build reads {VERSION}", path.display());
        }
        f.seek(SeekFrom::Start(size - FOOTER as u64))?;
        let mut foot = vec![0u8; FOOTER];
        f.read_exact(&mut foot)?;
        if &foot[64..72] != END {
            bail!("{}: footer missing (file cut short?)", path.display());
        }
        let mut r = Rd::new(&foot);
        let ioff = r.u64le()?;
        let ilen = r.u64le()?;
        let iraw = r.u64le()?;
        let codec = r.u8()?;
        if foot[25..32].iter().any(|&b| b != 0) {
            bail!("{}: footer damaged (reserved bytes not zero)", path.display());
        }
        let footer_sha: [u8; 32] = foot[32..64].try_into().unwrap();
        let body_len = size - FOOTER as u64;
        if ioff.checked_add(ilen) != Some(body_len) || iraw > 1 << 32 {
            bail!("{}: footer does not fit the file", path.display());
        }
        f.seek(SeekFrom::Start(ioff))?;
        let mut z = vec![0u8; ilen as usize];
        f.read_exact(&mut z)?;
        let idx = decompress(codec, &z, iraw as usize).with_context(|| format!("{}: index", path.display()))?;
        let (info, kinds, blocks, entries) = read_index(&idx).with_context(|| format!("{}: index", path.display()))?;
        let mut end = 8u64;
        for b in &blocks {
            if b.offset != end {
                bail!("{}: blocks not back to back", path.display());
            }
            end = b.offset + b.len;
        }
        if end != ioff {
            bail!("{}: blocks do not end where the index starts", path.display());
        }
        Ok(Reader { path: path.to_path_buf(), info, version, kinds, blocks, entries, size, footer_sha, body_len })
    }

    fn kind_ix(&self, k: &str) -> u8 {
        self.kinds.iter().position(|x| x == k).unwrap() as u8
    }

    pub fn read_block_bytes(&self, bi: usize) -> Result<Vec<u8>> {
        let b = &self.blocks[bi];
        let mut f = fs::File::open(&self.path)?;
        f.seek(SeekFrom::Start(b.offset))?;
        let mut blk = vec![0u8; b.len as usize];
        f.read_exact(&mut blk)?;
        if sha256(&blk) != b.sha {
            bail!("{}: block {bi} does not match its checksum (damaged file)", self.path.display());
        }
        Ok(blk)
    }

    /// Decode block `bi`, calling `each(entry, bytes)` for its documents in order (hashes checked).
    pub fn each_in_block(&self, bi: usize, mut each: impl FnMut(&Entry, &[u8]) -> Result<bool>) -> Result<()> {
        let blk = self.read_block_bytes(bi)?;
        let b = &self.blocks[bi];
        if blk.first() == Some(&BLOCK_INDEX) {
            let es = &self.entries[b.first as usize..(b.first + b.ndocs) as usize];
            if es.len() != 1 || es[0].method != M_INDEX {
                bail!("{}: index block holds other documents", self.path.display());
            }
            let out = decode_index_block(&blk, &bodies_of(&self.entries[..b.first as usize])).with_context(|| format!("{}: index.jsonl", self.path.display()))?;
            if out.len() as u64 != es[0].len || sha256(&out) != es[0].sha {
                bail!("{}: index.jsonl does not match its sha256", self.path.display());
            }
            each(&es[0], &out)?;
            return Ok(());
        }
        let mut d = Dec::open(&blk).with_context(|| format!("{}: block {bi}", self.path.display()))?;
        let es = &self.entries[b.first as usize..(b.first + b.ndocs) as usize];
        let mut all = true;
        for e in es {
            let out = d.next(self.kind_ix(&e.meta.kind), &e.meta.docid, e.method == M_RAW).with_context(|| format!("{}: {}", self.path.display(), String::from_utf8_lossy(&e.meta.relpath)))?;
            if out.len() as u64 != e.len || sha256(&out) != e.sha {
                bail!("{}: {} does not match its sha256", self.path.display(), String::from_utf8_lossy(&e.meta.relpath));
            }
            if !each(e, &out)? {
                all = false;
                break;
            }
        }
        if all {
            d.finish_check().with_context(|| format!("{}: block {bi}", self.path.display()))?;
        }
        Ok(())
    }

    /// Whole-file checksum, then every document decoded and checked. Returns the document count.
    pub fn verify(&self, mut each: impl FnMut(&Entry, &[u8])) -> Result<u64> {
        let mut f = fs::File::open(&self.path)?;
        let mut h = Sha256::new();
        let mut left = self.body_len;
        let mut buf = vec![0u8; 1 << 20];
        while left > 0 {
            let n = (left as usize).min(buf.len());
            f.read_exact(&mut buf[..n])?;
            h.update(&buf[..n]);
            left -= n as u64;
        }
        let got: [u8; 32] = h.finalize().into();
        if got != self.footer_sha {
            bail!("{}: file checksum does not match (damaged file)", self.path.display());
        }
        let mut n = 0u64;
        for bi in 0..self.blocks.len() {
            self.each_in_block(bi, |e, b| {
                each(e, b);
                n += 1;
                Ok(true)
            })?;
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("travvault-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn inputs() -> Vec<Input> {
        let mut v = Vec::new();
        let docs: Vec<(&str, &str, &[u8])> = vec![
            ("game", "V4_x", b"{\"id\":\"V4_x\",\"pools\":{\"V4\":{\"id\":\"V4_x\",\"turnover\":100}},\"odds\":[1,2,3]}"),
            ("game", "V4_x", b"{\"id\":\"V4_x\",\"pools\":{\"V4\":{\"id\":\"V4_x\",\"turnover\":150}},\"odds\":[1,2,4]}"),
            ("race", "r1", b"{\"truncated\":"),
            ("race", "r2", b""),
        ];
        for (i, (k, id, b)) in docs.into_iter().enumerate() {
            let rel = format!("2026-12-17/{k}/{id}/{i}.json");
            v.push(Input { meta: Meta { kind: k.into(), docid: id.into(), relpath: rel.into_bytes(), fetch_ns: 1_700_000_000_000_000_000 + i as i64, mtime_ns: 1_700_000_000_123_456_789 }, src: Src::Mem(b.to_vec()), block: 0, index: false });
        }
        let idx = "{\"t\":\"2026-12-17T10:00:00Z\",\"kind\":\"game\",\"id\":\"V4_x\",\"url\":\"https://www.atg.se/services/racinginfo/v1/api/games/V4_x\",\"status\":200,\"bytes\":5,\"sha256\":\"00\",\"file\":\"elsewhere\"}\nnot json\n";
        v.push(Input { meta: Meta { kind: "_index".into(), docid: b"index".to_vec(), relpath: b"2026-12-17/index.jsonl".to_vec(), fetch_ns: 1, mtime_ns: 2 }, src: Src::Mem(idx.as_bytes().to_vec()), block: 1, index: true });
        v
    }

    #[test]
    fn roundtrip_and_never_rewrite() {
        let d = tmpdir("rt");
        let f = d.join("a.tvlt");
        let ins = inputs();
        let s = write_file(&f, &ins, Opts::BEST, "{\"x\":1}").unwrap();
        assert_eq!(s.docs, 5);
        assert_eq!(s.raw_docs, 2);
        let r = Reader::open(&f).unwrap();
        assert_eq!(r.info, "{\"x\":1}");
        let mut got = Vec::new();
        r.verify(|e, b| got.push((e.meta.relpath.clone(), e.meta.mtime_ns, e.meta.fetch_ns, b.to_vec()))).unwrap();
        for (g, i) in got.iter().zip(&ins) {
            assert_eq!(g.0, i.meta.relpath);
            assert_eq!(g.1, i.meta.mtime_ns);
            assert_eq!(g.2, i.meta.fetch_ns);
            assert_eq!(g.3, i.src.read().unwrap());
        }
        assert!(write_file(&f, &ins, Opts::BEST, "").is_err(), "an existing file must never be rewritten");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn flip_any_byte() {
        let d = tmpdir("flip");
        let f = d.join("a.tvlt");
        write_file(&f, &inputs(), Opts::BEST, "").unwrap();
        let good = fs::read(&f).unwrap();
        let g = d.join("b.tvlt");
        for i in 0..good.len() {
            let mut b = good.clone();
            b[i] ^= 0x01;
            fs::write(&g, &b).unwrap();
            let r = Reader::open(&g).and_then(|r| r.verify(|_, _| {}));
            assert!(r.is_err(), "flipped byte {i} of {} went unnoticed", good.len());
        }
        fs::remove_dir_all(&d).unwrap();
    }
}
