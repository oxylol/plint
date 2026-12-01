//! What the server answers: the page, the renders, and its health.
//!
//! - `POST /api/say` `{text, rate?, pitch?, effect?}`: the WAV (16-bit, mono, 44.1 kHz), with the
//!   render time and the audio length in the headers `X-Tract-Render-Ms` and `X-Tract-Audio-Ms`.
//!   `effect` (true unless given as false) says which sound: the throat with the film's layer on
//!   it, or the throat alone.
//! - `POST /api/say?stream=1`, same input (`effect` is not read: both sounds come): the render as
//!   it is made, which the page plays while the rest is still being made. 200, chunked,
//!   `Content-Type: application/x-tract-stream`, and in the body, one after the other:
//!     1. one line of JSON ending in "\n", sent before any synthesis: the plan `{phones, f0_hz,
//!        f0_rate, duration_ms, sample_rate}` and `frames` (how many frames follow), `channels`
//!        (2) and `waited_ms` (in line, before this line);
//!     2. exactly `frames` frames of 16-bit little-endian PCM, two channels interleaved: LEFT is
//!        the throat alone (dry), RIGHT the same with the effect (wet), sample for sample. They
//!        leave in pieces of 20 ms of audio (880 frames), each as soon as it is made;
//!     3. one last line of JSON `{frames, render_ms, waited_ms}`.
//!   Everything that can be refused is refused before the first byte, as JSON with its status
//!   like the other routes (a song error, too long, busy). After that the status is spent: if the
//!   voice fails halfway the body ends there, short of the announced frames and without the last
//!   line, which is how a client tells. A client that leaves stops the render (the next write to
//!   it fails) and its place in line is free at once.
//! - `POST /api/say?plan=1`, same input as the first: one render, as JSON: the plan (below) and
//!   the WAV in base64 under `wav`.
//! - `POST /api/plan`, same input: the plan alone `{phones, f0_hz, f0_rate, duration_ms,
//!   render_ms, waited_ms, sample_rate}` (it renders too; the audio is thrown away).
//! - `POST /v1/audio/speech` `{input, voice?, response_format?, speed?, effect?}`: OpenAI's speech
//!   route, as VoiceStudio has it, for Ultron: the WAV. There is one voice, so `voice` (and
//!   `model`) are ignored; `response_format` must be `wav` if given; `speed` is the rate (kept in
//!   0.5-2); `effect` as above.
//! - `GET /health`: `{ok, engine, jobs, running, queue, queue_max, threads}`.
//! - `GET /` and the page's files from TRACT_SITE.
//!
//! Errors are JSON `{error, line?, column?}`: 400 for bad input and a song that cannot be sung
//! (with its line and column), 413 for a text over 1000 characters, 503 when the line is full,
//! 500 when the voice fails.
//!
//! A render waits for its place, is planned (fast, no synthesis; where a song error shows) and
//! then synthesised: one at a time, and a stream keeps its place until it ends.

use std::net::TcpStream;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::engine::{self, Effect, Plan, RenderError, RenderOptions, Voice, SAMPLE_RATE};
use crate::http::{self, Request, Response, Streamed};
use crate::queue::{Gate, Permit, Refused};
use crate::wav;

/// Longest text, in characters.
pub const MAX_CHARS: usize = 1000;
/// Longest wait in line before giving up with a 503.
pub const PATIENCE: Duration = Duration::from_secs(240);
/// A stream's audio leaves in pieces of this many frames: 20 ms, eight of the voice's blocks.
pub const STREAM_PIECE: usize = 880;
pub const STREAM_TYPE: &str = "application/x-tract-stream";

pub struct App {
    pub voice: Voice,
    pub gate: Gate,
    pub site: PathBuf,
    /// For a scratch server only: serve `/_plint/` from this folder and slip the theme into the
    /// page the way Caddy does. Unset on Plint, where Caddy does it.
    pub dev_theme: Option<PathBuf>,
    /// Synthesis threads a render.
    pub threads: usize,
}

/// What a request asks to be said.
struct Ask {
    text: String,
    rate: f64,
    pitch: f64,
    /// With the film's layer (the whole-file routes; a stream carries both sounds).
    effect: bool,
}

struct Done {
    plan: Plan,
    samples: Vec<f64>,
    render_ms: u64,
    audio_ms: u64,
    waited_ms: u64,
}

/// Why a render did not start: an answer to give, or nobody left to give one to.
enum Stop {
    Answer(Response),
    Left,
}

const INJECT: &str = "<link rel=\"stylesheet\" href=\"/_plint/plint.css\"><link rel=\"stylesheet\" href=\"/_plint/apps/tract.css\"><script src=\"/_plint/plint.js\" data-app=\"tract\" defer></script></head>";

fn method_not_allowed(allow: &str) -> Response {
    Response::error(405, format!("use {allow} here")).with("Allow", allow)
}

impl App {
    /// The answer to a request; `None` when there is nothing left to send: the client left while
    /// it waited, or the answer was a stream and has gone out on `conn` already.
    pub fn handle(&self, req: &Request, conn: &TcpStream) -> Option<Response> {
        let post = req.method == "POST";
        let get = req.method == "GET" || req.method == "HEAD";
        let on = |name: &str| matches!(req.query_param(name).as_deref(), Some("1" | "true" | ""));
        Some(match req.path.as_str() {
            "/health" if get => self.health(),
            "/health" => method_not_allowed("GET, HEAD"),
            "/api/say" | "/api/plan" | "/v1/audio/speech" if !post => method_not_allowed("POST"),
            "/api/say" if on("stream") => return self.stream(req, conn),
            "/api/say" => return self.say(req, if on("plan") { Out::Both } else { Out::Wav }, "say", conn),
            "/api/plan" => return self.say(req, Out::Plan, "plan", conn),
            "/v1/audio/speech" => return self.say(req, Out::Wav, "speech", conn),
            p if p.starts_with("/api/") || p.starts_with("/v1/") => Response::error(404, format!("no such route: {p}")),
            _ if get => self.file(req),
            _ => method_not_allowed("GET, HEAD"),
        })
    }

    fn health(&self) -> Response {
        let (running, queue) = self.gate.snapshot();
        Response::json(200, &json!({
            "ok": true, "engine": engine::NAME, "jobs": self.gate.jobs(), "running": running,
            "queue": queue, "queue_max": self.gate.max_waiting(), "threads": self.threads,
        }))
    }

    /// What to answer when a render did not start, said in the log too.
    fn stopped(route: &str, chars: usize, why: Stop) -> Option<Response> {
        match why {
            Stop::Left => {
                eprintln!("{route}: {chars} chars, the client left while it waited, not rendered");
                None
            }
            Stop::Answer(r) => {
                let what = String::from_utf8_lossy(&r.body).chars().take(160).collect::<String>();
                eprintln!("{route}: {chars} chars, {} {what}", r.status);
                Some(r)
            }
        }
    }

    fn options(&self, ask: &Ask) -> RenderOptions {
        RenderOptions { rate: ask.rate, pitch_st: ask.pitch, threads: self.threads, ..Default::default() }
    }

    /// Wait for a place among the renders, then plan the text (in that order, so the line stays
    /// first come, first served whatever the texts are).
    fn enter(&self, ask: &Ask, opts: &RenderOptions, conn: &TcpStream) -> Result<(Plan, Permit<'_>), Stop> {
        let permit = match self.gate.enter(PATIENCE) {
            Ok(p) => p,
            Err(why) => {
                let (running, queue) = self.gate.snapshot();
                let msg = match why {
                    Refused::Full => format!("busy: {running} rendering and {queue} waiting; try again in a moment"),
                    Refused::Timeout => format!("busy: waited {} s in line; try again later", PATIENCE.as_secs()),
                };
                return Err(Stop::Answer(Response::error(503, msg).with("Retry-After", "5")));
            }
        };
        if permit.waited > Duration::ZERO && http::client_gone(conn) {
            return Err(Stop::Left);
        }
        match catch_unwind(AssertUnwindSafe(|| engine::plan(&ask.text, opts))) {
            Ok(Ok(plan)) => Ok((plan, permit)),
            Ok(Err(e)) => Err(Stop::Answer(render_error(&e))),
            Err(p) => Err(Stop::Answer(Response::error(500, format!("the voice failed on this text: {}", panic_text(p.as_ref()))))),
        }
    }

    fn say(&self, req: &Request, out: Out, route: &str, conn: &TcpStream) -> Option<Response> {
        let ask = match if route == "speech" { parse_openai(&req.body) } else { parse_say(&req.body) } {
            Ok(a) => a,
            Err(r) => return Some(r),
        };
        let chars = ask.text.chars().count();
        let d = match self.render(&ask, conn) {
            Ok(d) => d,
            Err(why) => return Self::stopped(route, chars, why),
        };
        eprintln!(
            "{route}: {chars} chars, {:.2} s of audio in {} ms ({:.2} s a second), waited {} ms",
            d.audio_ms as f64 / 1000.0,
            d.render_ms,
            d.render_ms as f64 / d.audio_ms.max(1) as f64,
            d.waited_ms
        );
        Some(match out {
            Out::Wav => Response::new(200, "audio/wav", wav::wav16(&d.samples, SAMPLE_RATE))
                .with("Cache-Control", "no-store")
                .with("Content-Disposition", "inline; filename=\"tract.wav\"")
                .with("X-Tract-Render-Ms", d.render_ms.to_string())
                .with("X-Tract-Audio-Ms", d.audio_ms.to_string())
                .with("X-Tract-Waited-Ms", d.waited_ms.to_string()),
            Out::Plan => Response::json(200, &Value::Object(done_plan(&d))),
            Out::Both => {
                let mut o = done_plan(&d);
                o.insert("wav".into(), Value::String(wav::base64(&wav::wav16(&d.samples, SAMPLE_RATE))));
                Response::json(200, &Value::Object(o))
            }
        })
    }

    /// A whole render: plan, wait for a place, synthesise, and put the effect on if asked.
    fn render(&self, ask: &Ask, conn: &TcpStream) -> Result<Done, Stop> {
        let opts = self.options(ask);
        let (plan, permit) = self.enter(ask, &opts, conn)?;
        let waited_ms = permit.waited.as_millis() as u64;
        let t0 = Instant::now();
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut dry = Vec::with_capacity(plan.total_samples);
            engine::synthesize(&self.voice, &plan, &opts, &mut |part: &[f64]| {
                dry.extend_from_slice(part);
                ControlFlow::Continue(())
            });
            if !ask.effect {
                return dry;
            }
            let mut wet = Vec::with_capacity(dry.len());
            Effect::new(SAMPLE_RATE).process(&dry, &mut wet);
            wet
        }));
        let render_ms = t0.elapsed().as_millis() as u64;
        drop(permit);
        match res {
            Ok(samples) => {
                let audio_ms = audio_ms(samples.len());
                Ok(Done { plan, samples, render_ms, audio_ms, waited_ms })
            }
            Err(p) => Err(Stop::Answer(Response::error(500, format!("the voice failed on this text: {}", panic_text(p.as_ref()))))),
        }
    }

    /// `POST /api/say?stream=1`: the plan in a line, the two sounds as they are made, a last line.
    fn stream(&self, req: &Request, conn: &TcpStream) -> Option<Response> {
        let route = "stream";
        let ask = match parse_say(&req.body) {
            Ok(a) => a,
            Err(r) => return Some(r),
        };
        let chars = ask.text.chars().count();
        let opts = self.options(&ask);
        let (plan, permit) = match self.enter(&ask, &opts, conn) {
            Ok(x) => x,
            Err(why) => return Self::stopped(route, chars, why),
        };
        let total = plan.total_samples;
        if total == 0 {
            drop(permit);
            return Self::stopped(route, chars, Stop::Answer(Response::error(400, "there is nothing to say in this text")));
        }
        let waited_ms = permit.waited.as_millis() as u64;
        let mut first = plan_json(&plan, audio_ms(total));
        first.insert("frames".into(), json!(total));
        first.insert("channels".into(), json!(2));
        first.insert("waited_ms".into(), json!(waited_ms));
        let head = [("Content-Type", STREAM_TYPE.to_string()), ("Cache-Control", "no-store".to_string())];
        let left = |after: usize| eprintln!("{route}: {chars} chars, the client left after {:.2} of {:.2} s, the render stopped", secs(after), secs(total));
        let mut out = match Streamed::start(conn, 200, &head, req.http10) {
            Ok(o) => o,
            Err(_) => {
                left(0);
                return None;
            }
        };
        if out.send(format!("{}\n", Value::Object(first)).as_bytes()).is_err() {
            left(0);
            return None;
        }

        let t0 = Instant::now();
        let mut effect = Effect::new(SAMPLE_RATE);
        let (mut wet, mut pcm) = (Vec::new(), Vec::with_capacity((STREAM_PIECE + 110) * 4));
        let (mut made, mut sent, mut gone, mut first_ms) = (0usize, 0usize, false, None);
        let res = catch_unwind(AssertUnwindSafe(|| {
            engine::synthesize(&self.voice, &plan, &opts, &mut |dry: &[f64]| {
                effect.process(dry, &mut wet);
                // never more than was announced, whatever the voice gives
                for (i, &d) in dry.iter().enumerate().take(total - made) {
                    pcm.extend_from_slice(&wav::s16(d).to_le_bytes());
                    pcm.extend_from_slice(&wav::s16(wet.get(i).copied().unwrap_or(0.0)).to_le_bytes());
                }
                made += dry.len().min(total - made);
                if pcm.len() >= STREAM_PIECE * 4 || made == total {
                    first_ms.get_or_insert_with(|| t0.elapsed().as_millis() as u64);
                    if out.send(&pcm).is_err() {
                        gone = true;
                        return ControlFlow::Break(());
                    }
                    sent = made;
                    pcm.clear();
                }
                ControlFlow::Continue(())
            })
        }));
        let render_ms = t0.elapsed().as_millis() as u64;
        drop(permit);
        if gone {
            left(sent);
            return None;
        }
        if !pcm.is_empty() && out.send(&pcm).is_err() {
            left(sent);
            return None;
        }
        if res.is_err() || made < total {
            // the status went out long ago: the body ends here, short, and the client can tell
            let why = match &res {
                Err(p) => format!("the voice failed: {}", panic_text(p.as_ref())),
                Ok(()) => "the voice gave fewer samples than it planned".to_string(),
            };
            eprintln!("{route}: {chars} chars, cut short after {:.2} of {:.2} s: {why}", secs(made), secs(total));
            let _ = out.finish();
            return None;
        }
        let last = json!({ "frames": made, "render_ms": render_ms, "waited_ms": waited_ms });
        if out.send(format!("{last}\n").as_bytes()).and_then(|_| out.finish()).is_err() {
            left(sent);
            return None;
        }
        eprintln!(
            "{route}: {chars} chars, {:.2} s of audio in {render_ms} ms ({:.2} s a second), the first of it after {} ms, waited {waited_ms} ms",
            secs(total),
            render_ms as f64 / audio_ms(total).max(1) as f64,
            first_ms.unwrap_or(render_ms),
        );
        None
    }

    /// A file of the page (or of the theme, on a scratch server).
    fn file(&self, req: &Request) -> Response {
        let (root, rel) = match (&self.dev_theme, req.path.strip_prefix("/_plint/")) {
            (Some(t), Some(rest)) => (t.as_path(), rest),
            _ => (self.site.as_path(), req.path.trim_start_matches('/')),
        };
        let rel = if rel.is_empty() { "index.html" } else { rel };
        let not_found = || Response::new(404, "text/plain; charset=utf-8", b"not found\n".to_vec());
        let Some(path) = inside(root, rel) else { return not_found() };
        let Ok(meta) = std::fs::metadata(&path) else { return not_found() };
        let Ok(mut body) = std::fs::read(&path) else { return not_found() };
        let mtime = meta.modified().ok().and_then(|m| m.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
        let etag = format!("W/\"{:x}-{:x}\"", meta.len(), mtime);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if req.header("if-none-match").is_some_and(|v| v.split(',').any(|t| t.trim() == etag)) {
            return Response::new(304, content_type(&ext), Vec::new()).with("ETag", etag).with("Cache-Control", "no-cache");
        }
        if self.dev_theme.is_some() && ext == "html" {
            let s = String::from_utf8_lossy(&body).replacen("</head>", INJECT, 1);
            body = s.into_bytes();
        }
        Response::new(200, content_type(&ext), body).with("ETag", etag).with("Cache-Control", "no-cache")
    }
}

enum Out {
    Wav,
    Plan,
    Both,
}

/// The file at `rel` under `root`, if it is a file inside it: no "..", no hidden names, no way
/// out through a link.
fn inside(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.contains('\\') || rel.contains('\0') || rel.ends_with('/') {
        return None;
    }
    let p = Path::new(rel);
    for c in p.components() {
        match c {
            Component::Normal(s) if !s.to_string_lossy().starts_with('.') => {}
            _ => return None,
        }
    }
    let root = root.canonicalize().ok()?;
    let full = root.join(p).canonicalize().ok()?;
    (full.starts_with(&root) && full.is_file()).then_some(full)
}

fn content_type(ext: &str) -> &'static str {
    match ext {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json; charset=utf-8",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "wav" => "audio/wav",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn round(x: f64, places: i32) -> f64 {
    let f = 10f64.powi(places);
    if x.is_finite() { (x * f).round() / f } else { 0.0 }
}

/// The length of so many samples, in whole ms and in seconds.
fn audio_ms(samples: usize) -> u64 {
    (samples as f64 * 1000.0 / SAMPLE_RATE as f64).round() as u64
}
fn secs(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default()
}

/// The voice's own refusal: a song that cannot be sung is the asker's (400, with its place).
fn render_error(e: &RenderError) -> Response {
    let mut o = Map::new();
    o.insert("error".into(), Value::String(e.message.clone()));
    if let Some(l) = e.line {
        o.insert("line".into(), json!(l));
    }
    if let Some(c) = e.column {
        o.insert("column".into(), json!(c));
    }
    Response::json(if e.line.is_some() { 400 } else { 500 }, &Value::Object(o))
}

/// What a plan says before any audio: the phones, the pitch, the length.
fn plan_json(plan: &Plan, audio_ms: u64) -> Map<String, Value> {
    let phones: Vec<Value> = plan.phones.iter().map(|p| json!({
        "symbol": p.symbol, "ipa": p.ipa, "word": p.word,
        "start_ms": round(p.start_ms, 1), "dur_ms": round(p.dur_ms, 1), "sung": p.sung,
    })).collect();
    let f0: Vec<Value> = plan.f0_hz.iter().map(|&f| json!(round(f as f64, 1))).collect();
    let mut o = Map::new();
    o.insert("phones".into(), Value::Array(phones));
    o.insert("f0_hz".into(), Value::Array(f0));
    o.insert("f0_rate".into(), json!(400));
    o.insert("duration_ms".into(), json!(audio_ms));
    o.insert("sample_rate".into(), json!(SAMPLE_RATE));
    o
}

/// The plan of a finished render, with its times.
fn done_plan(d: &Done) -> Map<String, Value> {
    let mut o = plan_json(&d.plan, d.audio_ms);
    o.insert("render_ms".into(), json!(d.render_ms));
    o.insert("waited_ms".into(), json!(d.waited_ms));
    o
}

fn body_object(body: &[u8]) -> Result<Map<String, Value>, Response> {
    if body.is_empty() {
        return Err(Response::error(400, "send a JSON body"));
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(Response::error(400, "the body must be a JSON object")),
        Err(e) => Err(Response::error(400, format!("the body is not JSON: {e}"))),
    }
}

/// The text under `key`: a string of 1 to 1000 characters with something in it.
fn text_of(o: &Map<String, Value>, key: &str) -> Result<String, Response> {
    let t = match o.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(Response::error(400, format!("\"{key}\" must be a string"))),
        None => return Err(Response::error(400, format!("say what? send \"{key}\""))),
    };
    let n = t.chars().count();
    if n > MAX_CHARS {
        return Err(Response::error(413, format!("the text is {n} characters; at most {MAX_CHARS}")));
    }
    if t.trim().is_empty() {
        return Err(Response::error(400, "the text is empty"));
    }
    Ok(t)
}

fn number_of(o: &Map<String, Value>, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64, Response> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(v) if (lo..=hi).contains(&v) => Ok(v),
            _ => Err(Response::error(400, format!("\"{key}\" must be between {lo} and {hi}"))),
        },
        Some(_) => Err(Response::error(400, format!("\"{key}\" must be a number"))),
    }
}

fn bool_of(o: &Map<String, Value>, key: &str, default: bool) -> Result<bool, Response> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(Response::error(400, format!("\"{key}\" must be true or false"))),
    }
}

fn parse_say(body: &[u8]) -> Result<Ask, Response> {
    let o = body_object(body)?;
    Ok(Ask {
        text: text_of(&o, "text")?,
        rate: number_of(&o, "rate", 1.0, 0.5, 2.0)?,
        pitch: number_of(&o, "pitch", 0.0, -12.0, 12.0)?,
        effect: bool_of(&o, "effect", true)?,
    })
}

fn parse_openai(body: &[u8]) -> Result<Ask, Response> {
    let o = body_object(body)?;
    match o.get("response_format") {
        None | Some(Value::Null) => {}
        Some(Value::String(f)) if f.eq_ignore_ascii_case("wav") => {}
        Some(f) => return Err(Response::error(400, format!("only wav is made here, not {f}"))),
    }
    if let Some(v) = o.get("voice") {
        if !v.is_string() && !v.is_null() {
            return Err(Response::error(400, "\"voice\" must be a string"));
        }
    }
    let speed = number_of(&o, "speed", 1.0, 0.25, 4.0)?;
    Ok(Ask { text: text_of(&o, "input")?, rate: speed.clamp(0.5, 2.0), pitch: 0.0, effect: bool_of(&o, "effect", true)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside_the_site() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(inside(root, "Cargo.toml").is_some());
        assert!(inside(root, "src/main.rs").is_some());
        for bad in ["../Cargo.toml", "src/../../Cargo.toml", "/etc/passwd", ".git", "src/.hidden", "src/", "a\\b", "src"] {
            assert!(inside(root, bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn inputs_are_checked() {
        assert!(parse_say(br#"{"text":"hello"}"#).is_ok());
        assert_eq!(parse_say(br#"{"text":"   "}"#).err().unwrap().status, 400);
        assert_eq!(parse_say(br#"{"text":5}"#).err().unwrap().status, 400);
        assert_eq!(parse_say(br#"{"text":"a","rate":9}"#).err().unwrap().status, 400);
        assert_eq!(parse_say(br#"{"text":"a","pitch":"up"}"#).err().unwrap().status, 400);
        assert_eq!(parse_say(b"[1]").err().unwrap().status, 400);
        assert_eq!(parse_say(b"{").err().unwrap().status, 400);
        let long = format!(r#"{{"text":"{}"}}"#, "é".repeat(1001));
        assert_eq!(parse_say(long.as_bytes()).err().unwrap().status, 413);
        let just = format!(r#"{{"text":"{}"}}"#, "é".repeat(1000));
        assert!(parse_say(just.as_bytes()).is_ok());
        let a = parse_openai(br#"{"model":"x","input":"hi","voice":"Ultron","response_format":"wav","speed":3}"#).ok().unwrap();
        assert_eq!(a.rate, 2.0);
        assert_eq!(parse_openai(br#"{"input":"hi","response_format":"mp3"}"#).err().unwrap().status, 400);
        assert!(a.effect && parse_say(br#"{"text":"a"}"#).ok().unwrap().effect);
        assert!(!parse_say(br#"{"text":"a","effect":false}"#).ok().unwrap().effect);
        assert!(!parse_openai(br#"{"input":"a","effect":false}"#).ok().unwrap().effect);
        assert_eq!(parse_say(br#"{"text":"a","effect":"off"}"#).err().unwrap().status, 400);
    }
}
