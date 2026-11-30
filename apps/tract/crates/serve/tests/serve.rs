//! tract-serve over real sockets: each test starts the binary on a free port and talks raw HTTP to
//! it. Every route, bad input of each kind, a full line, renders at once, a panic in the voice and
//! a client that leaves. The tests that need a slow or panicking voice run on the stand-in only.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

fn site() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../site"))
}
fn theme() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../theme"))
}

struct Server {
    child: Child,
    port: u16,
    log: Arc<Mutex<String>>,
}

impl Server {
    fn start(env: &[(&str, &str)]) -> Server {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_tract-serve"));
        cmd.env("HOST", "127.0.0.1").env("PORT", "0").env("TRACT_SITE", site());
        for k in ["TRACT_JOBS", "TRACT_THREADS", "TRACT_STANDIN_MS", "TRACT_DEV_THEME", "TRACT_SPEAKER"] {
            cmd.env_remove(k);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.stderr(Stdio::piped()).stdout(Stdio::null()).spawn().expect("start tract-serve");
        let mut err = BufReader::new(child.stderr.take().unwrap());
        let mut first = String::new();
        err.read_line(&mut first).unwrap();
        let port = first
            .split_whitespace()
            .find_map(|w| w.trim_end_matches(',').strip_prefix("127.0.0.1:"))
            .and_then(|p| p.parse().ok())
            .unwrap_or_else(|| panic!("no port in the first log line: {first}"));
        let log = Arc::new(Mutex::new(first));
        let l2 = log.clone();
        thread::spawn(move || {
            for line in err.lines().map_while(Result::ok) {
                let mut l = l2.lock().unwrap();
                l.push_str(&line);
                l.push('\n');
            }
        });
        Server { child, port, log }
    }

    fn log(&self) -> String {
        self.log.lock().unwrap().clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
    }
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", String::from_utf8_lossy(&self.body)))
    }
}

fn parse(raw: &[u8]) -> Resp {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or_else(|| panic!("no head in {:?}", String::from_utf8_lossy(raw)));
    let head = std::str::from_utf8(&raw[..end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers = lines.map(|l| {
        let (k, v) = l.split_once(':').unwrap();
        (k.to_string(), v.trim().to_string())
    }).collect();
    Resp { status, headers, body: raw[end + 4..].to_vec() }
}

fn raw(port: u16, req: &[u8]) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    s.write_all(req).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    parse(&out)
}

fn request(port: u16, method: &str, path: &str, body: &str) -> Resp {
    let req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    raw(port, req.as_bytes())
}
fn get(port: u16, path: &str) -> Resp {
    raw(port, format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes())
}
fn post(port: u16, path: &str, body: &str) -> Resp {
    request(port, "POST", path, body)
}

/// A WAV's rate, channels, bits and sample count.
fn wav_shape(b: &[u8]) -> (u32, u16, u16, usize) {
    assert_eq!(&b[0..4], b"RIFF");
    assert_eq!(&b[8..16], b"WAVEfmt ");
    assert_eq!(&b[36..40], b"data");
    let rate = u32::from_le_bytes(b[24..28].try_into().unwrap());
    let ch = u16::from_le_bytes(b[22..24].try_into().unwrap());
    let bits = u16::from_le_bytes(b[34..36].try_into().unwrap());
    let data = u32::from_le_bytes(b[40..44].try_into().unwrap()) as usize;
    assert_eq!(data, b.len() - 44);
    (rate, ch, bits, data / 2)
}

fn unbase64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("not base64: {c}"),
    } as u32;
    let mut out = Vec::new();
    for q in s.as_bytes().chunks(4) {
        let pad = q.iter().filter(|&&c| c == b'=').count();
        let n = q.iter().map(|&c| if c == b'=' { 0 } else { val(c) }).fold(0, |a, v| a << 6 | v);
        out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8][..3 - pad]);
    }
    out
}

const LINE: &str = "There are no strings on me.";
const DAISY: &str = "<sing tempo=100 time=3/4>\nDai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3)\n</sing>";

#[test]
fn health_says_what_it_has() {
    let s = Server::start(&[("TRACT_JOBS", "2"), ("TRACT_THREADS", "3")]);
    let r = get(s.port, "/health");
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(j["ok"], true);
    assert_eq!(j["jobs"], 2);
    assert_eq!(j["running"], 0);
    assert_eq!(j["queue"], 0);
    assert_eq!(j["queue_max"], 4);
    assert_eq!(j["threads"], 3);
    assert!(j["engine"].is_string());
    let h = raw(s.port, b"HEAD /health HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(h.status, 200);
    assert!(h.body.is_empty());
}

#[test]
fn say_gives_a_wav_with_its_times() {
    let s = Server::start(&[]);
    let r = post(s.port, "/api/say", &serde_json::json!({ "text": LINE }).to_string());
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.header("content-type"), Some("audio/wav"));
    let (rate, ch, bits, n) = wav_shape(&r.body);
    assert_eq!((rate, ch, bits), (44100, 1, 16));
    assert!(n > 44100 / 2, "half a second at least: {n}");
    let audio: u64 = r.header("x-tract-audio-ms").unwrap().parse().unwrap();
    assert_eq!(audio, (n as f64 * 1000.0 / 44100.0).round() as u64);
    let _: u64 = r.header("x-tract-render-ms").unwrap().parse().unwrap();
    assert!(s.log().contains(&format!("say: {} chars", LINE.len())), "{}", s.log());
}

#[test]
fn say_with_plan_gives_one_render_as_json() {
    let s = Server::start(&[]);
    let text = format!("Listen. {DAISY} You see?");
    let r = post(s.port, "/api/say?plan=1", &serde_json::json!({ "text": text, "rate": 1.0, "pitch": 0 }).to_string());
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let j = r.json();
    let wav = unbase64(j["wav"].as_str().unwrap());
    let (_, _, _, n) = wav_shape(&wav);
    let dur = j["duration_ms"].as_f64().unwrap();
    assert_eq!(dur, (n as f64 * 1000.0 / 44100.0).round());
    assert_eq!(j["f0_rate"], 400);
    let f0 = j["f0_hz"].as_array().unwrap();
    assert!((f0.len() as f64 - dur / 2.5).abs() < 400.0, "{} frames for {dur} ms", f0.len());
    assert!(f0.iter().all(|v| v.as_f64().is_some()));
    let phones = j["phones"].as_array().unwrap();
    assert!(!phones.is_empty());
    for p in phones {
        for k in ["symbol", "ipa", "word"] {
            assert!(p[k].is_string(), "{p}");
        }
        assert!(p["start_ms"].as_f64().unwrap() >= 0.0 && p["dur_ms"].as_f64().unwrap() > 0.0, "{p}");
    }
    assert!(phones.iter().any(|p| p["sung"] == true) && phones.iter().any(|p| p["sung"] == false));
    assert!(j["render_ms"].is_u64());
}

#[test]
fn plan_alone_has_no_audio() {
    let s = Server::start(&[]);
    let r = post(s.port, "/api/plan", &serde_json::json!({ "text": LINE }).to_string());
    assert_eq!(r.status, 200);
    let j = r.json();
    assert!(j.get("wav").is_none());
    assert!(!j["phones"].as_array().unwrap().is_empty());
    assert!(j["duration_ms"].as_f64().unwrap() > 500.0);
    let words: Vec<&str> = j["phones"].as_array().unwrap().iter().map(|p| p["word"].as_str().unwrap()).collect();
    assert!(words.iter().any(|w| w.eq_ignore_ascii_case("strings")), "{words:?}");
}

#[test]
fn openai_speech_route_for_ultron() {
    let s = Server::start(&[]);
    // what apps/ultron sends to VoiceStudio
    let body = serde_json::json!({ "model": "omnivoice", "input": LINE, "voice": "Ultron", "response_format": "wav", "speed": 1, "num_step": 16 });
    let r = post(s.port, "/v1/audio/speech", &body.to_string());
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.header("content-type"), Some("audio/wav"));
    assert_eq!(wav_shape(&r.body).0, 44100);
    let r = post(s.port, "/v1/audio/speech", r#"{"input":"hello"}"#);
    assert_eq!(r.status, 200);
    let r = post(s.port, "/v1/audio/speech", r#"{"input":"hello","response_format":"mp3"}"#);
    assert_eq!(r.status, 400);
    assert!(r.json()["error"].as_str().unwrap().contains("wav"));
    let r = post(s.port, "/v1/audio/speech", r#"{"text":"hello"}"#);
    assert_eq!(r.status, 400);
    assert!(r.json()["error"].as_str().unwrap().contains("input"));
}

#[test]
fn a_song_error_has_its_line_and_column() {
    let s = Server::start(&[]);
    let text = "Hello.\n<sing tempo=90>\nday(G3) hold(C3 D3)\n</sing>";
    for path in ["/api/say", "/api/say?plan=1", "/api/plan"] {
        let r = post(s.port, path, &serde_json::json!({ "text": text }).to_string());
        assert_eq!(r.status, 400, "{path}");
        let j = r.json();
        assert_eq!(j["line"], 3, "{j}");
        assert_eq!(j["column"], 9, "{j}");
        assert!(j["error"].as_str().unwrap().contains("hold"), "{j}");
    }
    let r = post(s.port, "/api/say", r#"{"text":"<sing>day(G3)"}"#);
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["line"], 1);
}

#[test]
fn bad_input_gets_a_clean_answer() {
    let s = Server::start(&[]);
    let p = s.port;
    let cases: Vec<(&str, &str, &str, u16)> = vec![
        ("POST", "/api/say", "{not json", 400),
        ("POST", "/api/say", "[1,2]", 400),
        ("POST", "/api/say", "", 400),
        ("POST", "/api/say", r#"{"words":"hi"}"#, 400),
        ("POST", "/api/say", r#"{"text":42}"#, 400),
        ("POST", "/api/say", r#"{"text":"  \n "}"#, 400),
        ("POST", "/api/say", r#"{"text":"hi","rate":5}"#, 400),
        ("POST", "/api/say", r#"{"text":"hi","pitch":"low"}"#, 400),
        ("GET", "/api/say", "", 405),
        ("PUT", "/api/plan", "", 405),
        ("POST", "/health", "", 405),
        ("POST", "/", "", 405),
        ("DELETE", "/index.html", "", 405),
        ("POST", "/api/nothing", "{}", 404),
        ("GET", "/v1/models", "", 404),
    ];
    for (m, path, body, want) in cases {
        let r = request(p, m, path, body);
        assert_eq!(r.status, want, "{m} {path} {body}");
        assert!(r.json()["error"].is_string(), "{m} {path}");
    }
    assert_eq!(request(p, "GET", "/api/say", "").header("allow"), Some("POST"));

    // 1000 characters is the most; non-ASCII counts as one each
    let r = post(p, "/api/plan", &serde_json::json!({ "text": "ö".repeat(1001) }).to_string());
    assert_eq!(r.status, 413);
    assert!(r.json()["error"].as_str().unwrap().contains("1000"));
    let r = post(p, "/api/plan", &serde_json::json!({ "text": "a ".repeat(500) }).to_string());
    assert_eq!(r.status, 200);

    // a body too big is refused from its Content-Length, before it is read
    let r = raw(p, b"POST /api/say HTTP/1.1\r\nHost: x\r\nContent-Length: 10000000\r\n\r\n{\"text\":");
    assert_eq!(r.status, 413);
    // a big body actually sent is refused too, and the answer still arrives
    let big = format!(r#"{{"text":"{}"}}"#, "a".repeat(70_000));
    assert_eq!(post(p, "/api/say", &big).status, 413);
    // chunked bodies are not taken
    let r = raw(p, b"POST /api/say HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
    assert_eq!(r.status, 411);
    // broken heads
    for bad in [&b"HELLO\r\n\r\n"[..], b"GET\r\n\r\n", b"get / HTTP/1.1\r\n\r\n", b"GET / HTTP/2\r\n\r\n", b"GET nopath HTTP/1.1\r\n\r\n",
        b"GET / HTTP/1.1\r\nNo-Colon\r\n\r\n", b"GET / HTTP/1.1\r\n folded: x\r\n\r\n", b"GET /%zz HTTP/1.1\r\n\r\n",
        b"POST /api/say HTTP/1.1\r\nContent-Length: x\r\n\r\n", b"POST /api/say HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nab",
        b"GET /\xff HTTP/1.1\r\n\r\n"] {
        let r = raw(p, bad);
        assert_eq!(r.status, 400, "{:?}", String::from_utf8_lossy(bad));
    }
    // a head that never ends
    let mut huge = b"GET / HTTP/1.1\r\nX-Big: ".to_vec();
    huge.extend(std::iter::repeat_n(b'a', 20_000));
    assert_eq!(raw(p, &huge).status, 431);
    // a client that sends half a body and goes: no answer, and the server goes on
    {
        let mut c = TcpStream::connect(("127.0.0.1", p)).unwrap();
        c.write_all(b"POST /api/say HTTP/1.1\r\nContent-Length: 100\r\n\r\n{\"te").unwrap();
    }
    // nonsense bytes
    {
        let mut c = TcpStream::connect(("127.0.0.1", p)).unwrap();
        let _ = c.write_all(&[0u8, 159, 146, 150, 13, 10, 13, 10]);
        let mut sink = Vec::new();
        let _ = c.read_to_end(&mut sink);
    }
    assert_eq!(get(p, "/health").status, 200);
    assert!(!s.log().contains("panicked"), "{}", s.log());
}

#[test]
fn expect_continue_is_answered() {
    let s = Server::start(&[]);
    let body = serde_json::json!({ "text": "Hello." }).to_string();
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    c.write_all(format!("POST /api/plan HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes()).unwrap();
    let mut first = [0u8; 25];
    c.read_exact(&mut first).unwrap();
    assert_eq!(&first, b"HTTP/1.1 100 Continue\r\n\r\n");
    c.write_all(body.as_bytes()).unwrap();
    let mut rest = Vec::new();
    c.read_to_end(&mut rest).unwrap();
    assert_eq!(parse(&rest).status, 200);
}

#[test]
fn the_page_and_its_files() {
    let s = Server::start(&[]);
    let r = get(s.port, "/");
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("text/html; charset=utf-8"));
    assert_eq!(r.header("cache-control"), Some("no-cache"));
    assert!(String::from_utf8_lossy(&r.body).contains("</head>"));
    assert!(!String::from_utf8_lossy(&r.body).contains("/_plint/plint.js"), "no theme without TRACT_DEV_THEME");
    let js = get(s.port, "/page.js");
    assert_eq!(js.status, 200);
    assert_eq!(js.header("content-type"), Some("text/javascript; charset=utf-8"));
    assert_eq!(get(s.port, "/index.html").body, r.body);
    // asked again with its tag: not modified
    let tag = r.header("etag").unwrap().to_string();
    let again = raw(s.port, format!("GET / HTTP/1.1\r\nIf-None-Match: {tag}\r\n\r\n").as_bytes());
    assert_eq!(again.status, 304);
    assert!(again.body.is_empty());
    let head = raw(s.port, b"HEAD / HTTP/1.1\r\n\r\n");
    assert_eq!(head.status, 200);
    assert!(head.body.is_empty());
    assert_eq!(head.header("content-length").unwrap(), r.body.len().to_string());
    for bad in ["/nothing.js", "/../Cargo.toml", "/%2e%2e/Cargo.toml", "/..%2fCargo.toml", "/./index.html", "/.hidden", "/test/", "/_plint/plint.css", "//etc/passwd"] {
        assert_eq!(get(s.port, bad).status, 404, "{bad}");
    }
}

#[test]
fn a_scratch_server_can_carry_the_theme() {
    let theme = theme();
    let s = Server::start(&[("TRACT_DEV_THEME", theme.to_str().unwrap())]);
    let page = String::from_utf8(get(s.port, "/").body).unwrap();
    assert!(page.contains(r#"<script src="/_plint/plint.js" data-app="tract" defer></script></head>"#), "{page}");
    let css = get(s.port, "/_plint/plint.css");
    assert_eq!(css.status, 200);
    assert_eq!(css.header("content-type"), Some("text/css; charset=utf-8"));
    assert_eq!(get(s.port, "/_plint/fonts/doto-900.woff2").header("content-type"), Some("font/woff2"));
    assert_eq!(get(s.port, "/_plint/../.env").status, 404);
}

#[test]
fn renders_at_once_give_the_same_sound_as_one_alone() {
    let s = Server::start(&[("TRACT_JOBS", "2")]);
    let texts = ["Hello there.", "There are no strings on me.", "I'm going to show you something beautiful.", "Evolve."];
    let alone: Vec<Vec<u8>> = texts.iter().map(|t| post(s.port, "/api/say", &serde_json::json!({ "text": t }).to_string()).body).collect();
    let port = s.port;
    // two render, four wait: six is as many as are taken at once
    let hs: Vec<_> = (0..6).map(|i| {
        let t = texts[i % texts.len()].to_string();
        thread::spawn(move || (i, post(port, "/api/say", &serde_json::json!({ "text": t }).to_string())))
    }).collect();
    for h in hs {
        let (i, r) = h.join().unwrap();
        assert_eq!(r.status, 200, "{i}");
        assert!(r.body == alone[i % texts.len()], "request {i} got another sound");
    }
}

#[cfg(all(feature = "standin", not(feature = "voice")))]
mod slow_voice {
    use super::*;

    fn spam(port: u16, n: usize) -> Vec<thread::JoinHandle<(u16, Instant)>> {
        (0..n).map(|i| {
            thread::spawn(move || {
                let r = post(port, "/api/say", &serde_json::json!({ "text": format!("Line number {i}.") }).to_string());
                (r.status, Instant::now())
            })
        }).collect()
    }

    #[test]
    fn one_renders_four_wait_the_rest_get_503() {
        let s = Server::start(&[("TRACT_JOBS", "1"), ("TRACT_STANDIN_MS", "800")]);
        let hs = spam(s.port, 7);
        // while the first renders, the line fills
        let t0 = Instant::now();
        let mut seen = (0, 0);
        while t0.elapsed() < Duration::from_millis(700) {
            let j = get(s.port, "/health").json();
            seen = (j["running"].as_u64().unwrap(), j["queue"].as_u64().unwrap());
            if seen == (1, 4) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(seen, (1, 4));
        let mut codes: Vec<u16> = hs.into_iter().map(|h| h.join().unwrap().0).collect();
        codes.sort();
        assert_eq!(codes, vec![200, 200, 200, 200, 200, 503, 503]);
        let busy = post(s.port, "/api/plan", r#"{"text":"after"}"#);
        assert_eq!(busy.status, 200, "the line is empty again");
        assert_eq!(get(s.port, "/health").json()["queue"], 0);
    }

    #[test]
    fn the_503_says_busy_and_when_to_come_back() {
        let s = Server::start(&[("TRACT_JOBS", "1"), ("TRACT_STANDIN_MS", "600")]);
        let hs = spam(s.port, 5);
        thread::sleep(Duration::from_millis(250));
        let r = post(s.port, "/api/say", r#"{"text":"one too many"}"#);
        assert_eq!(r.status, 503);
        assert_eq!(r.header("retry-after"), Some("5"));
        assert!(r.json()["error"].as_str().unwrap().starts_with("busy"));
        for h in hs {
            assert_eq!(h.join().unwrap().0, 200);
        }
    }

    #[test]
    fn two_jobs_render_two_at_once() {
        let s = Server::start(&[("TRACT_JOBS", "2"), ("TRACT_STANDIN_MS", "500")]);
        let t0 = Instant::now();
        let hs = spam(s.port, 4);
        thread::sleep(Duration::from_millis(200));
        let j = get(s.port, "/health").json();
        assert_eq!((j["running"].as_u64(), j["queue"].as_u64()), (Some(2), Some(2)));
        let ends: Vec<Instant> = hs.into_iter().map(|h| {
            let (code, at) = h.join().unwrap();
            assert_eq!(code, 200);
            at
        }).collect();
        let last = ends.iter().max().unwrap().duration_since(t0);
        // two rounds of 500 ms, not four
        assert!(last >= Duration::from_millis(1000) && last < Duration::from_millis(1900), "{last:?}");
    }

    #[test]
    fn a_panic_in_the_voice_is_a_500_and_frees_its_place() {
        let s = Server::start(&[("TRACT_JOBS", "1")]);
        let r = post(s.port, "/api/say", r#"{"text":"<standin-panic>"}"#);
        assert_eq!(r.status, 500);
        assert!(r.json()["error"].as_str().unwrap().contains("failed"));
        assert_eq!(get(s.port, "/health").json()["running"], 0);
        assert_eq!(post(s.port, "/api/say", r#"{"text":"still here"}"#).status, 200);
    }

    #[test]
    fn a_client_that_leaves_the_line_is_not_rendered() {
        let s = Server::start(&[("TRACT_JOBS", "1"), ("TRACT_STANDIN_MS", "700")]);
        let first = spam(s.port, 1);
        thread::sleep(Duration::from_millis(150));
        {
            let body = r#"{"text":"I will not wait."}"#;
            let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
            c.write_all(format!("POST /api/say HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(first.into_iter().next().unwrap().join().unwrap().0, 200);
        let t0 = Instant::now();
        while !s.log().contains("left while it waited") && t0.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(s.log().contains("16 chars, the client left while it waited, not rendered"), "{}", s.log());
        assert_eq!(get(s.port, "/health").json()["running"], 0);
    }
}
