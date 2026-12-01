//! One-time sign-in for the TV app, run on Plint.
//!
//!   login url playback            print the approval link for playing music (librespot's client id)
//!   login url webapi <client-id>  print the approval link for the library (Filip's own developer app)
//!   login code <kind> '<url>'     finish: the address his browser landed on (127.0.0.1, which fails to
//!                                 load on a phone; he copies it) carries the one-time code
//!
//! Writes to data/tv-music (never in git): `cache/credentials.json` (librespot's reusable login) and
//! `webapi.json` (client id + refresh token). `plint tv` pushes them to the stick.
use base64::Engine;
use rand::Rng;
use serde_json::{Value, json};
use sha2::Digest;
use std::{fs, path::PathBuf, time::SystemTime};

const PLAYBACK_CLIENT: &str = "65b708073fc0480ea92a077233ca87bd"; // librespot's, Spotify's desktop client
const PLAYBACK_REDIRECT: &str = "http://127.0.0.1:5588/login";
const WEBAPI_REDIRECT: &str = "http://127.0.0.1:8989/login";
/// What librespot itself asks for (src/main.rs, OAUTH_SCOPES).
const PLAYBACK_SCOPES: &str = "app-remote-control playlist-modify playlist-modify-private playlist-modify-public \
    playlist-read playlist-read-collaborative playlist-read-private streaming ugc-image-upload user-follow-modify \
    user-follow-read user-library-modify user-library-read user-modify user-modify-playback-state \
    user-modify-private user-personalized user-read-birthdate user-read-currently-playing user-read-email \
    user-read-play-history user-read-playback-position user-read-playback-state user-read-private \
    user-read-recently-played user-top-read";
/// What the app reads and changes over the Web API: library, playlists, history, likes.
const WEBAPI_SCOPES: &str = "user-read-private user-library-read user-library-modify playlist-read-private \
    playlist-read-collaborative user-read-recently-played user-top-read user-follow-read \
    user-read-playback-state user-modify-playback-state";

fn dir() -> PathBuf {
    PathBuf::from("/opt/plint/data/tv-music")
}

fn now() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs()
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

fn url(kind: &str, client: Option<&str>) {
    let (client, redirect, scopes) = match kind {
        "playback" => (PLAYBACK_CLIENT.to_string(), PLAYBACK_REDIRECT, PLAYBACK_SCOPES),
        "webapi" => (client.unwrap_or_else(|| die("login url webapi <client-id>")).to_string(), WEBAPI_REDIRECT, WEBAPI_SCOPES),
        _ => die("kind is playback or webapi"),
    };
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    let mut rng = rand::rng();
    let verifier: String = (0..96).map(|_| CHARS[rng.random_range(0..CHARS.len())] as char).collect();
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha2::Sha256::digest(verifier.as_bytes()));
    fs::create_dir_all(dir()).unwrap();
    let pending = json!({"client_id": client, "redirect": redirect, "verifier": verifier, "made": now()});
    fs::write(dir().join(format!("pending-{kind}.json")), pending.to_string()).unwrap();
    let q = |s: &str| s.replace(' ', "%20").replace(':', "%3A").replace('/', "%2F");
    println!(
        "https://accounts.spotify.com/authorize?response_type=code&client_id={client}&redirect_uri={}\
         &code_challenge_method=S256&code_challenge={challenge}&scope={}",
        q(redirect), q(scopes)
    );
}

fn code(kind: &str, pasted: &str) {
    let path = dir().join(format!("pending-{kind}.json"));
    let pending: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap_or_else(|_| die("no link made for that: run `login url` first")))
        .unwrap();
    let code = pasted.split(['?', '&']).find_map(|p| p.strip_prefix("code=")).unwrap_or_else(|| {
        die(if pasted.contains("error=") { "Spotify said no (the address holds an error)" } else { "no code= in that address" })
    });
    let form = [
        ("grant_type", "authorization_code"),
        ("code", code),
        ("redirect_uri", pending["redirect"].as_str().unwrap()),
        ("client_id", pending["client_id"].as_str().unwrap()),
        ("code_verifier", pending["verifier"].as_str().unwrap()),
    ];
    let res = reqwest::blocking::Client::new().post("https://accounts.spotify.com/api/token").form(&form).send()
        .unwrap_or_else(|e| die(&format!("could not reach Spotify: {e}")));
    let status = res.status();
    let token: Value = res.json().unwrap_or(Value::Null);
    if !status.is_success() {
        die(&format!("Spotify refused the code ({status}): {}", token["error_description"].as_str().unwrap_or("")));
    }
    let access = token["access_token"].as_str().unwrap().to_string();
    match kind {
        "webapi" => {
            let saved = json!({
                "client_id": pending["client_id"], "refresh_token": token["refresh_token"],
                "access_token": access, "expires_at": now() + token["expires_in"].as_u64().unwrap_or(3600),
                "scope": token["scope"],
            });
            fs::write(dir().join("webapi.json"), serde_json::to_string_pretty(&saved).unwrap()).unwrap();
            let me: Value = reqwest::blocking::Client::new().get("https://api.spotify.com/v1/me").bearer_auth(&access)
                .send().and_then(|r| r.json()).unwrap_or(Value::Null);
            println!("library approved for {} ({})", me["display_name"].as_str().unwrap_or("?"), me["product"].as_str().unwrap_or("?"));
        }
        "playback" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                use librespot_core::{authentication::Credentials, cache::Cache, config::SessionConfig, session::Session};
                let cache = Cache::new(Some(dir().join("cache")), None, None, None).unwrap();
                let session = Session::new(SessionConfig::default(), Some(cache));
                session.connect(Credentials::with_access_token(access), true).await
                    .unwrap_or_else(|e| die(&format!("Spotify would not start a playback session: {e}")));
                println!("playback approved for {}; reusable login in data/tv-music/cache", session.username());
            });
        }
        _ => die("kind is playback or webapi"),
    }
    fs::remove_file(path).ok();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["url", kind] => url(kind, None),
        ["url", kind, client] => url(kind, Some(client)),
        ["code", kind, pasted] => code(kind, pasted),
        _ => die("login url playback | login url webapi <client-id> | login code <kind> '<address>'"),
    }
}
