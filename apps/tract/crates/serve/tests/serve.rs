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

    /// Whether the log says this, now or within two seconds (its lines come through a pipe and a
    /// thread, a moment after the answer they belong to).
    fn logged(&self, what: &str) -> bool {
        let t0 = Instant::now();
        while !self.log().contains(what) {
            if t0.elapsed() > Duration::from_secs(2) {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
        true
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

/// A streamed answer, read piece by piece as it comes.
struct Live {
    r: BufReader<TcpStream>,
    t0: Instant,
    status: u16,
    headers: Vec<(String, String)>,
    /// The body ended with its closing chunk (not just a closed connection).
    ended: bool,
}

impl Live {
    /// Send a POST and read the head of the answer.
    fn open(port: u16, path: &str, body: &str) -> Live {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let t0 = Instant::now();
        s.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut r = BufReader::new(s);
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let mut line = Vec::new();
            assert!(r.read_until(b'\n', &mut line).unwrap() > 0, "the head was cut: {:?}", String::from_utf8_lossy(&head));
            head.extend(line);
        }
        let p = parse(&head);
        Live { r, t0, status: p.status, headers: p.headers, ended: false }
    }

    fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
    }

    /// The next chunk and when it came; `None` at the end of the body.
    fn chunk(&mut self) -> Option<(Duration, Vec<u8>)> {
        let mut size = String::new();
        if self.r.read_line(&mut size).unwrap_or(0) == 0 {
            return None;
        }
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or_else(|_| panic!("not a chunk size: {size:?}"));
        let mut data = vec![0u8; n + 2];
        self.r.read_exact(&mut data).ok()?;
        assert_eq!(&data[n..], b"\r\n");
        data.truncate(n);
        if n == 0 {
            self.ended = true;
            return None;
        }
        Some((self.t0.elapsed(), data))
    }

    /// Every chunk that is left.
    fn rest(&mut self) -> Vec<(Duration, Vec<u8>)> {
        std::iter::from_fn(|| self.chunk()).collect()
    }
}

/// A stream's body in its three parts: the first line, the PCM (as much as came), the last line.
fn stream_parts(body: &[u8]) -> (Value, Vec<u8>, Option<Value>) {
    let nl = body.iter().position(|&c| c == b'\n').expect("no first line");
    let first: Value = serde_json::from_slice(&body[..nl]).expect("the first line is not JSON");
    let want = first["frames"].as_u64().expect("no frames in the first line") as usize * 4;
    let rest = &body[nl + 1..];
    let pcm = rest[..want.min(rest.len())].to_vec();
    let last = (rest.len() > want).then(|| serde_json::from_slice(&rest[want..]).expect("the last line is not JSON"));
    (first, pcm, last)
}

fn joined(chunks: &[(Duration, Vec<u8>)]) -> Vec<u8> {
    chunks.iter().flat_map(|(_, c)| c.iter().copied()).collect()
}

/// One channel of interleaved 16-bit stereo, as the bytes a mono WAV would hold.
fn channel(pcm: &[u8], ch: usize) -> Vec<u8> {
    pcm.chunks_exact(4).flat_map(|f| [f[ch * 2], f[ch * 2 + 1]]).collect()
}

fn say_body(text: &str) -> String {
    serde_json::json!({ "text": text }).to_string()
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
    assert!(s.logged(&format!("say: {} chars", LINE.len())), "{}", s.log());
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
    // (asked as a stream and left at its head: the real voice takes a minute over 500 words)
    assert_eq!(Live::open(p, "/api/say?stream=1", &say_body(&"a ".repeat(500))).status, 200);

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

#[test]
fn a_stream_is_the_plan_then_both_sounds_then_the_times() {
    let s = Server::start(&[]);
    let mut l = Live::open(s.port, "/api/say?stream=1", &say_body(LINE));
    assert_eq!(l.status, 200);
    assert_eq!(l.header("content-type"), Some("application/x-tract-stream"));
    assert_eq!(l.header("transfer-encoding"), Some("chunked"));
    assert_eq!(l.header("cache-control"), Some("no-store"));
    assert!(l.header("content-length").is_none());
    let chunks = l.rest();
    assert!(l.ended, "the body ends with its closing chunk");
    // the first chunk is the first line and nothing else: it left before any sound was made
    assert_eq!(chunks[0].1.last(), Some(&b'\n'));
    assert_eq!(chunks[0].1.iter().filter(|&&c| c == b'\n').count(), 1);
    let body = joined(&chunks);
    let (first, pcm, last) = stream_parts(&body);
    let frames = first["frames"].as_u64().unwrap() as usize;
    assert!(frames > 44100 / 2, "half a second at least: {frames}");
    assert_eq!(pcm.len(), frames * 4, "exactly the frames that were announced");
    assert_eq!(first["channels"], 2);
    assert_eq!(first["sample_rate"], 44100);
    assert_eq!(first["f0_rate"], 400);
    assert_eq!(first["duration_ms"].as_f64().unwrap(), (frames as f64 * 1000.0 / 44100.0).round());
    assert_eq!(first["waited_ms"], 0);
    assert!(first.get("render_ms").is_none() && first.get("wav").is_none());
    assert!(!first["f0_hz"].as_array().unwrap().is_empty());
    let words: Vec<&str> = first["phones"].as_array().unwrap().iter().map(|p| p["word"].as_str().unwrap()).collect();
    assert!(words.iter().any(|w| w.eq_ignore_ascii_case("strings")), "{words:?}");
    let last = last.expect("the last line");
    assert_eq!(last["frames"].as_u64(), Some(frames as u64));
    assert!(last["render_ms"].is_u64() && last["waited_ms"].is_u64(), "{last}");
    // the sound leaves in pieces of 50 ms at most
    for (_, c) in &chunks[1..chunks.len() - 1] {
        assert!(c.len() <= 2205 * 4, "a piece of {} bytes", c.len());
        assert_eq!(c.len() % 4, 0);
    }
    // left is the throat alone and right is with the effect: the whole-file answers of each kind
    let dry = post(s.port, "/api/say", &serde_json::json!({ "text": LINE, "effect": false }).to_string());
    let wet = post(s.port, "/api/say", &serde_json::json!({ "text": LINE, "effect": true }).to_string());
    assert_eq!(wav_shape(&dry.body), (44100, 1, 16, frames));
    assert!(dry.body[44..] == channel(&pcm, 0)[..], "left is not the dry WAV");
    assert!(wet.body[44..] == channel(&pcm, 1)[..], "right is not the wet WAV");
    // the effect is on unless it is switched off, on Ultron's route too
    assert!(post(s.port, "/api/say", &say_body(LINE)).body == wet.body);
    assert!(post(s.port, "/v1/audio/speech", &serde_json::json!({ "input": LINE }).to_string()).body == wet.body);
    assert!(post(s.port, "/v1/audio/speech", &serde_json::json!({ "input": LINE, "effect": false }).to_string()).body == dry.body);
    assert!(s.logged(&format!("stream: {} chars", LINE.len())), "{}", s.log());
    assert_eq!(get(s.port, "/health").json()["running"], 0);
}

#[test]
fn a_stream_is_refused_before_its_first_byte_like_any_answer() {
    let s = Server::start(&[]);
    let p = s.port;
    let r = post(p, "/api/say?stream=1", &say_body("Hello.\n<sing tempo=90>\nday(G3) hold(C3 D3)\n</sing>"));
    assert_eq!(r.status, 400);
    assert_eq!(r.header("content-type"), Some("application/json; charset=utf-8"));
    assert!(r.header("content-length").is_some() && r.header("transfer-encoding").is_none());
    assert_eq!((r.json()["line"].as_u64(), r.json()["column"].as_u64()), (Some(3), Some(9)));
    assert_eq!(post(p, "/api/say?stream=1", &say_body(&"ö".repeat(1001))).status, 413);
    assert_eq!(post(p, "/api/say?stream=1", "{not json").status, 400);
    assert_eq!(post(p, "/api/say?stream=1", r#"{"text":"hi","effect":"on"}"#).status, 400);
    assert_eq!(post(p, "/api/say", r#"{"text":"hi","effect":1}"#).status, 400);
    assert_eq!(post(p, "/v1/audio/speech", r#"{"input":"hi","effect":"no"}"#).status, 400);
    assert_eq!(request(p, "GET", "/api/say?stream=1", "").status, 405);
    assert_eq!(get(p, "/health").json()["running"], 0);
}

#[test]
fn a_client_without_chunks_gets_the_stream_to_the_close() {
    let s = Server::start(&[]);
    let body = say_body("Hello there.");
    let r = raw(s.port, format!("POST /api/say?stream=1 HTTP/1.0\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes());
    assert_eq!(r.status, 200);
    assert!(r.header("transfer-encoding").is_none());
    let (first, pcm, last) = stream_parts(&r.body);
    assert_eq!(pcm.len() as u64, first["frames"].as_u64().unwrap() * 4);
    assert!(last.is_some());
}

#[cfg(all(feature = "standin", not(feature = "voice")))]
mod slow_voice {
    use super::*;

    /// About three seconds of humming.
    const LONG: &str = "Everyone creates the thing they dread. Men of peace create engines of war.";

    #[test]
    fn the_plan_comes_at_once_and_the_sound_as_it_is_made() {
        let s = Server::start(&[("TRACT_STANDIN_MS", "600")]);
        // half a second of work a second of audio, after the 600 ms before the first sample
        let mut l = Live::open(s.port, "/api/say?stream=1", &say_body(&format!("<standin-rtf=0.5>{LONG}")));
        let (at_plan, first) = l.chunk().unwrap();
        assert!(at_plan < Duration::from_millis(400), "the plan came after {at_plan:?}");
        let (first, _, _) = stream_parts(&first);
        let audio = Duration::from_millis(first["duration_ms"].as_u64().unwrap());
        assert!(audio > Duration::from_secs(2), "{audio:?}");
        assert_eq!(get(s.port, "/health").json()["running"], 1, "the stream has its place while it is made");
        let pieces = l.rest();
        assert!(l.ended);
        let (at_first, at_last) = (pieces[0].0, pieces[pieces.len() - 1].0);
        assert!(at_first >= Duration::from_millis(600) && at_first < Duration::from_millis(900), "the first sound came after {at_first:?}");
        // the sound is spread over the time it takes to make, not held back to the end
        let spread = at_last - at_first;
        assert!(spread > audio.mul_f64(0.4) && spread < audio.mul_f64(0.8), "{spread:?} for {audio:?}");
        let half = pieces.iter().position(|(t, _)| *t > at_first + spread / 2).unwrap();
        assert!(half > pieces.len() / 3 && half < pieces.len() * 2 / 3, "piece {half} of {} at half time", pieces.len());
        assert_eq!(get(s.port, "/health").json()["running"], 0);
    }

    #[test]
    fn the_two_sounds_of_the_stand_in_differ() {
        let s = Server::start(&[]);
        let body = joined(&Live::open(s.port, "/api/say?stream=1", &say_body(LINE)).rest());
        let (_, pcm, _) = stream_parts(&body);
        assert!(channel(&pcm, 0) != channel(&pcm, 1));
        let dry = post(s.port, "/api/say", &serde_json::json!({ "text": LINE, "effect": false }).to_string());
        assert!(dry.body != post(s.port, "/api/say", &say_body(LINE)).body);
    }

    #[test]
    fn a_client_that_leaves_a_stream_stops_the_render_and_frees_its_place() {
        let s = Server::start(&[("TRACT_JOBS", "1")]);
        // as slow as it plays: three seconds, if nobody stopped it
        let mut l = Live::open(s.port, "/api/say?stream=1", &say_body(&format!("<standin-rtf=1>{LONG}")));
        for _ in 0..4 {
            l.chunk().unwrap();
        }
        assert_eq!(get(s.port, "/health").json()["running"], 1);
        drop(l);
        let t0 = Instant::now();
        while get(s.port, "/health").json()["running"] != 0 && t0.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(t0.elapsed() < Duration::from_millis(600), "the place was held for {:?} after the client left", t0.elapsed());
        assert!(s.logged("the client left after 0."), "{}", s.log());
        assert!(s.logged("the render stopped"), "{}", s.log());
        let r = post(s.port, "/api/say", &say_body("Still here."));
        assert_eq!((r.status, r.header("x-tract-waited-ms")), (200, Some("0")));
    }

    #[test]
    fn a_stream_keeps_its_place_until_it_ends() {
        let s = Server::start(&[("TRACT_JOBS", "1")]);
        let port = s.port;
        let mut l = Live::open(port, "/api/say?stream=1", &say_body(&format!("<standin-rtf=0.4>{LONG}")));
        let plan_line = l.chunk().unwrap().1;
        // one behind it waits for the whole stream, and a stream behind that says how long it waited
        let behind = thread::spawn(move || post(port, "/api/plan", &say_body("Behind.")).json());
        thread::sleep(Duration::from_millis(100));
        let mut second = Live::open(port, "/api/say?stream=1", &say_body("And one more."));
        let body = [plan_line, joined(&l.rest())].concat();
        let (first, _, last) = stream_parts(&body);
        let took = last.unwrap()["render_ms"].as_u64().unwrap();
        assert!(took > 800, "{took}");
        assert_eq!(first["waited_ms"], 0);
        let waited = behind.join().unwrap()["waited_ms"].as_u64().unwrap();
        assert!(waited > 500 && waited <= took + 200, "waited {waited} of {took}");
        let (first2, pcm2, last2) = stream_parts(&joined(&second.rest()));
        // it came 100 ms after the one behind, so it waited that much less, and then for that one too
        let waited2 = first2["waited_ms"].as_u64().unwrap();
        assert!(waited2 > 500 && waited2 + 250 > waited, "the second stream waited {waited2}, the one before it {waited}");
        assert_eq!(pcm2.len() as u64, first2["frames"].as_u64().unwrap() * 4);
        assert_eq!(last2.unwrap()["waited_ms"], first2["waited_ms"]);
    }

    #[test]
    fn a_full_line_refuses_a_stream_with_a_503() {
        let s = Server::start(&[("TRACT_JOBS", "1"), ("TRACT_STANDIN_MS", "600")]);
        let hs = spam(s.port, 5);
        thread::sleep(Duration::from_millis(250));
        let r = post(s.port, "/api/say?stream=1", &say_body("One too many."));
        assert_eq!(r.status, 503);
        assert_eq!(r.header("retry-after"), Some("5"));
        assert!(r.json()["error"].as_str().unwrap().starts_with("busy"));
        for h in hs {
            assert_eq!(h.join().unwrap().0, 200);
        }
    }

    #[test]
    fn a_voice_that_fails_halfway_ends_the_stream_short() {
        let s = Server::start(&[("TRACT_JOBS", "1")]);
        let mut l = Live::open(s.port, "/api/say?stream=1", &say_body(&format!("<standin-panic-mid>{LONG}")));
        assert_eq!(l.status, 200);
        let body = joined(&l.rest());
        assert!(l.ended, "the body is closed, not torn");
        let (first, pcm, last) = stream_parts(&body);
        let want = first["frames"].as_u64().unwrap() as usize * 4;
        assert!(pcm.len() < want && pcm.len() > want / 3 && pcm.len() % 4 == 0, "{} of {want}", pcm.len());
        assert!(last.is_none());
        assert!(s.logged("cut short after"), "{}", s.log());
        // before the first sample: the plan and nothing after it
        let (_, pcm, last) = stream_parts(&joined(&Live::open(s.port, "/api/say?stream=1", &say_body("<standin-panic>")).rest()));
        assert!(pcm.is_empty() && last.is_none());
        // a whole answer has not gone out yet, so it can still say 500
        assert_eq!(post(s.port, "/api/say", &say_body(&format!("<standin-panic-mid>{LONG}"))).status, 500);
        assert_eq!(get(s.port, "/health").json()["running"], 0);
        assert_eq!(post(s.port, "/api/say?stream=1", &say_body("Still here.")).status, 200);
    }

    #[test]
    fn a_stall_in_the_voice_is_a_gap_in_the_stream_and_nothing_else() {
        let s = Server::start(&[]);
        let mut l = Live::open(s.port, "/api/say?stream=1", &say_body(&format!("<standin-stall=400>{LINE}")));
        let chunks = l.rest();
        let gap = chunks.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap();
        assert!(gap >= Duration::from_millis(380), "{gap:?}");
        let (first, pcm, last) = stream_parts(&joined(&chunks));
        assert_eq!(pcm.len() as u64, first["frames"].as_u64().unwrap() * 4);
        assert!(last.is_some() && l.ended);
        // the marks are not said: the same sound as the line without them
        let plain = joined(&Live::open(s.port, "/api/say?stream=1", &say_body(LINE)).rest());
        assert!(stream_parts(&plain).1 == pcm);
    }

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
