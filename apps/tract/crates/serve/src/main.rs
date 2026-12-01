//! tract-serve: Tract's page and its voice over HTTP. The routes are in `app.rs`.
//!
//! Environment:
//!   HOST, PORT        where to listen (127.0.0.1, 5280)
//!   TRACT_SITE        the page's folder (apps/tract/site)
//!   TRACT_SPEAKER     the speaker file (the voice's own default)
//!   TRACT_JOBS        renders at once (1); up to 4 more wait in line, the rest get a 503
//!   TRACT_THREADS     synthesis threads a render (3; 0 is the voice's own choice)
//!   TRACT_DEV_THEME   scratch servers only: theme/ served as /_plint/ and slipped into the page
//! and, with the stand-in voice only, TRACT_STANDIN_MS and TRACT_STANDIN_RTF (`standin.rs`).

mod app;
mod engine;
mod http;
mod queue;
#[cfg(all(feature = "standin", not(feature = "voice")))]
mod standin;
mod wav;

use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use app::App;
use engine::Voice;
use queue::Gate;

/// Connections served at once; more are answered 503 straight away.
const MAX_CONNECTIONS: usize = 64;
/// Renders that may wait in line.
const MAX_WAITING: usize = 4;
/// The calling thread runs the acoustics; give it the room a main thread has.
const STACK: usize = 8 << 20;

fn fail(msg: String) -> ! {
    eprintln!("tract-serve: {msg}");
    std::process::exit(1)
}

fn env_num(name: &str, default: usize, lo: usize, hi: usize) -> usize {
    match std::env::var(name) {
        Err(_) => default,
        Ok(v) if v.trim().is_empty() => default,
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if (lo..=hi).contains(&n) => n,
            _ => fail(format!("{name}={v}: give a whole number from {lo} to {hi}")),
        },
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn main() {
    let host = std::env::var("HOST").ok().filter(|h| !h.is_empty()).unwrap_or_else(|| "127.0.0.1".into());
    // 0 takes any free port (the tests do); the first line of the log says which
    let port = env_num("PORT", 5280, 0, 65535) as u16;
    let site = env_path("TRACT_SITE").unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../site")));
    let speaker = env_path("TRACT_SPEAKER").unwrap_or_else(Voice::default_speaker);
    let jobs = env_num("TRACT_JOBS", 1, 1, 16);
    let threads = env_num("TRACT_THREADS", 3, 0, 64);
    let dev_theme = env_path("TRACT_DEV_THEME");

    if !site.join("index.html").is_file() {
        fail(format!("no index.html in TRACT_SITE ({})", site.display()));
    }
    let voice = Voice::load(&speaker).unwrap_or_else(|e| fail(format!("the voice did not load: {e}")));
    let listener = TcpListener::bind((host.as_str(), port)).unwrap_or_else(|e| fail(format!("cannot listen on {host}:{port}: {e}")));
    let at = listener.local_addr().map(|a| a.to_string()).unwrap_or_else(|_| format!("{host}:{port}"));
    eprintln!(
        "tract-serve on {at}, voice {} ({}), page {}, {jobs} render(s) at once and {MAX_WAITING} in line, {threads} thread(s) a render{}",
        engine::NAME,
        speaker.display(),
        site.display(),
        dev_theme.as_ref().map(|t| format!(", theme from {} (scratch)", t.display())).unwrap_or_default()
    );

    let app = Arc::new(App { voice, gate: Gate::new(jobs, MAX_WAITING), site, dev_theme, threads });
    let open = Arc::new(AtomicUsize::new(0));
    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(e) => {
                // out of file handles and the like: wait a moment rather than spin
                eprintln!("accept: {e}");
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
        };
        if open.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
            let r = http::Response::error(503, "too many connections; try again in a moment").with("Retry-After", "2");
            let _ = http::write_response(&mut stream, &r, false);
            continue;
        }
        open.fetch_add(1, Ordering::SeqCst);
        let (app, counted) = (app.clone(), Counted(open.clone()));
        // if the thread cannot start, the closure (and the count it holds) is dropped with it
        let _ = std::thread::Builder::new().name("conn".into()).stack_size(STACK).spawn(move || {
            let _counted = counted;
            serve(&app, stream);
        });
    }
}

/// One open connection; counted down when dropped, a panic included.
struct Counted(Arc<AtomicUsize>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn serve(app: &App, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    match http::read_request(&mut stream) {
        Ok(req) => {
            // a whole answer comes back to be written; a streamed one has gone out already
            let answer = app.handle(&req, &stream);
            if let Some(r) = answer {
                let _ = http::write_response(&mut stream, &r, req.method == "HEAD");
            }
        }
        Err(e) => {
            let Some((status, msg)) = e.answer() else { return };
            let _ = http::write_response(&mut stream, &http::Response::error(status, msg), false);
        }
    }
    http::linger_close(&mut stream);
}
