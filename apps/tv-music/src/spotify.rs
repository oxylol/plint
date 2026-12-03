//! The Spotify backend. Two connections, as Spotifast does it (github.com/crmne/spotifast, MIT; its Home
//! query and the list of what Spotify allows are borrowed from there):
//!
//! - the Web API, with Filip's own developer app (`webapi.json`): library, albums, artists, search,
//!   saving, the queue. Apps made since Nov 2024 cannot read Spotify's own playlists or recommendations;
//! - librespot's session (`cache/credentials.json`): playing (a Connect device, "Bedroom TV", that his
//!   phone can also control), Spotify's own playlists, the library's folders, and Home's Made for you and
//!   top mixes through the private Home query.
//!
//! Home and the library are kept on disk so the app shows them at once on the next start.
use crate::backend::{Backend, Event, Request, Wake};
use crate::model::*;
use librespot_connect::{ConnectConfig, LoadContextOptions, LoadRequest, LoadRequestOptions, Options, PlayingTrack, Spirc};
use librespot_core::{SessionConfig, SpotifyId, authentication::Credentials, cache::Cache, config::DeviceType, session::Session};
use librespot_playback::config::PlayerConfig;
use librespot_playback::mixer::{Mixer, MixerConfig, softmixer::SoftMixer};
use librespot_playback::player::{Player, PlayerEvent};
use protobuf::Message;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime};

/// The same id every start, so Spotify sees one device, not a new one each time. Tests on Plint
/// (`desk --spotify`) are another device: the same id from two places throws the stick off Spotify.
const DEVICE_ID: &str = if cfg!(target_os = "android") { "8c1f4e2a9b7d3c6e5f0a1b2c3d4e5f6a7b8c9d0e" } else { "8c1f4e2a9b7d3c6e5f0a1b2c3d4e5f6a7b8c9d0f" };
const DEVICE_NAME: &str = if cfg!(target_os = "android") { "Plint Spotify" } else { "Plint Spotify (test on Plint)" };
const API: &str = "https://api.spotify.com/v1";
const PATHFINDER: &str = "https://api-partner.spotify.com/pathfinder/v2/query";
const MADE_FOR_YOU: &str = "spotify:section:0JQ5DAUnp4wcj0bCb3wh3S";
const TOP_MIXES: &str = "spotify:section:0JQ5DAnM3wGh0gz1MXnu89";
/// Spotifast's persisted query for a Home section (src/made_for_you.rs, 2026-12-01). Spotify can retire it;
/// then the two shelves stay empty until it is updated.
const HOME_SECTION_HASH: &str = "eb3fba2d388cf4fc4d696b1757a58584e9538a3b515ea742e9cc9465807340be";
const LIKED: &str = "spotify:collection:tracks";

fn now() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// ── the Web API ──────────────────────────────────────────────
#[derive(Serialize, Deserialize, Clone)]
struct WebToken {
    client_id: String,
    refresh_token: String,
    access_token: String,
    expires_at: u64,
    #[serde(default)]
    scope: Value,
}

struct Api {
    http: reqwest::Client,
    tok: tokio::sync::Mutex<WebToken>,
    path: PathBuf,
}

type R<T> = Result<T, String>;

impl Api {
    async fn token(&self, force: bool) -> R<String> {
        let mut t = self.tok.lock().await;
        if force || t.expires_at < now() + 60 {
            let form = [("grant_type", "refresh_token"), ("refresh_token", t.refresh_token.as_str()), ("client_id", t.client_id.as_str())];
            let res = self.http.post("https://accounts.spotify.com/api/token").form(&form).send().await.map_err(|e| format!("sign-in: {e}"))?;
            let ok = res.status().is_success();
            let v: Value = res.json().await.unwrap_or(Value::Null);
            if !ok {
                return Err(format!("Spotify refused the library sign-in: {}", v["error_description"].as_str().unwrap_or("?")));
            }
            t.access_token = v["access_token"].as_str().unwrap_or_default().to_string();
            t.expires_at = now() + v["expires_in"].as_u64().unwrap_or(3600);
            if let Some(r) = v["refresh_token"].as_str() {
                t.refresh_token = r.to_string();
            }
            let _ = std::fs::write(&self.path, serde_json::to_string_pretty(&*t).unwrap_or_default());
        }
        Ok(t.access_token.clone())
    }

    async fn call(&self, method: reqwest::Method, path: &str, body: Option<Value>) -> R<Value> {
        let url = if path.starts_with("http") { path.to_string() } else { format!("{API}{path}") };
        let mut force = false;
        for _ in 0..3 {
            let tok = self.token(force).await?;
            let mut req = self.http.request(method.clone(), &url).bearer_auth(tok);
            if let Some(b) = &body {
                req = req.json(b);
            } else if method != reqwest::Method::GET {
                req = req.header("Content-Length", "0");
            }
            let res = req.send().await.map_err(|e| format!("Spotify did not answer: {e}"))?;
            match res.status().as_u16() {
                200..=299 => return Ok(res.json().await.unwrap_or(Value::Null)),
                401 => force = true,
                429 => {
                    let wait = res.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(|s| s.parse().ok()).unwrap_or(5u64);
                    log::warn!("rate limited {wait}s on {path}");
                    if wait > 10 {
                        return Err("Spotify is busy, try again in a moment".into());
                    }
                    tokio::time::sleep(Duration::from_secs(wait)).await;
                }
                s => return Err(format!("Spotify said {s} to {}", path.split('?').next().unwrap_or(path))),
            }
        }
        Err("Spotify would not answer".into())
    }

    async fn get(&self, path: &str) -> R<Value> {
        self.call(reqwest::Method::GET, path, None).await
    }

    /// Every page of a paged list (up to `max` pages), the items in order.
    async fn pages(&self, first: &str, key: Option<&str>, max: usize) -> R<Vec<Value>> {
        let mut out = vec![];
        let mut url = first.to_string();
        for _ in 0..max {
            let v = self.get(&url).await?;
            let v = match key {
                Some(k) => v[k].clone(),
                None => v,
            };
            out.extend(v["items"].as_array().cloned().unwrap_or_default());
            match v["next"].as_str() {
                Some(n) => url = n.to_string(),
                None => break,
            }
        }
        Ok(out)
    }
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The cover nearest 300 pixels across.
fn img(images: &Value) -> Option<String> {
    let arr = images.as_array()?;
    let mut best: Option<(i64, String)> = None;
    for i in arr {
        let url = i["url"].as_str()?.to_string();
        let w = i["width"].as_i64().unwrap_or(300);
        let d = (w - 300).abs();
        if best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, url));
        }
    }
    best.map(|b| b.1)
}

fn names(v: &Value) -> String {
    v.as_array().map(|a| a.iter().filter_map(|x| x["name"].as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default()
}

fn track_of(v: &Value) -> Option<Track> {
    if v.is_null() || v["is_local"].as_bool() == Some(true) || v["type"].as_str().is_some_and(|t| t != "track") {
        return None;
    }
    Some(Track {
        uri: v["uri"].as_str()?.to_string(),
        name: v["name"].as_str().unwrap_or("?").to_string(),
        artists: v["artists"].as_array().map(|a| a.iter().map(|x| (x["name"].as_str().unwrap_or("").to_string(), x["uri"].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default(),
        album: (v["album"]["name"].as_str().unwrap_or("").to_string(), v["album"]["uri"].as_str().unwrap_or("").to_string()),
        image: img(&v["album"]["images"]),
        duration_ms: v["duration_ms"].as_u64().unwrap_or(0) as u32,
        explicit: v["explicit"].as_bool().unwrap_or(false),
        playable: v["is_playable"].as_bool().unwrap_or(true),
    })
}

fn card_of(v: &Value) -> Option<Card> {
    if v.is_null() {
        return None;
    }
    let uri = v["uri"].as_str()?.to_string();
    let title = v["name"].as_str().unwrap_or("").to_string();
    let (kind, subtitle) = match v["type"].as_str()? {
        "playlist" => (Kind::Playlist, match v["owner"]["display_name"].as_str().unwrap_or("") {
            "spotify" => "Spotify".to_string(),
            o => o.to_string(),
        }),
        "album" => (Kind::Album, names(&v["artists"])),
        "artist" => (Kind::Artist, "Artist".to_string()),
        _ => return None,
    };
    Some(Card { uri, kind, title, subtitle, image: img(&v["images"]) })
}

fn liked_card(n: Option<u64>) -> Card {
    Card { uri: LIKED.into(), kind: Kind::Liked, title: "Liked Songs".into(), subtitle: n.map(|n| format!("Playlist • {n} songs")).unwrap_or("Playlist".into()), image: None }
}

fn id_of(uri: &str) -> &str {
    uri.rsplit(':').next().unwrap_or(uri)
}

// ── the session's private reads ──────────────────────────────
struct ListRead {
    name: String,
    description: String,
    image: Option<String>,
    owner: String,
    uris: Vec<String>,
}

fn picture_url(a: &librespot_protocol::playlist4_external::ListAttributes) -> Option<String> {
    // a mosaic or uploaded cover; the sizes carry ready URLs, the bare picture is an image id
    let sized = a.picture_size.iter().find(|p| p.target_name() == "default").or_else(|| a.picture_size.first()).map(|p| p.url().to_string());
    sized.filter(|u| !u.is_empty()).or_else(|| a.picture.as_ref().map(|p| format!("https://i.scdn.co/image/{}", p.iter().map(|b| format!("{b:02x}")).collect::<String>())))
}

async fn session_playlist(s: &Session, id: &str) -> R<ListRead> {
    let sid = SpotifyId::from_base62(id).map_err(|e| e.to_string())?;
    let bytes = s.spclient().get_playlist(&sid).await.map_err(|e| format!("playlist: {e}"))?;
    let l = librespot_protocol::playlist4_external::SelectedListContent::parse_from_bytes(&bytes).map_err(|e| e.to_string())?;
    let a = l.attributes.get_or_default();
    Ok(ListRead {
        name: a.name().to_string(),
        description: a.description().to_string(),
        image: picture_url(a),
        owner: l.owner_username().to_string(),
        uris: l.contents.get_or_default().items.iter().map(|i| i.uri().to_string()).collect(),
    })
}

/// The library's playlists in Filip's order, with folders: (top level, folder id → contents).
async fn rootlist(s: &Session) -> R<(Vec<Card>, HashMap<String, Vec<Card>>)> {
    let bytes = s.spclient().get_rootlist(0, Some(1000)).await.map_err(|e| format!("library list: {e}"))?;
    let l = librespot_protocol::playlist4_external::SelectedListContent::parse_from_bytes(&bytes).map_err(|e| e.to_string())?;
    let c = l.contents.get_or_default();
    let mut stack: Vec<(String, String, Vec<Card>)> = vec![(String::new(), String::new(), vec![])];
    let mut folders = HashMap::new();
    for (i, item) in c.items.iter().enumerate() {
        let uri = item.uri();
        if let Some(rest) = uri.strip_prefix("spotify:start-group:") {
            let (id, name) = rest.split_once(':').unwrap_or((rest, "Folder"));
            stack.push((id.to_string(), decode(name), vec![]));
        } else if uri.starts_with("spotify:end-group:") {
            if stack.len() > 1 {
                let (id, name, cards) = stack.pop().unwrap();
                let fid = format!("spotify:folder:{id}");
                let n = cards.len();
                folders.insert(fid.clone(), cards);
                stack.last_mut().unwrap().2.push(Card { uri: fid, kind: Kind::Folder, title: name, subtitle: format!("Folder • {n} playlists"), image: None });
            }
        } else if uri.starts_with("spotify:playlist:") {
            let meta = c.meta_items.get(i);
            let a = meta.map(|m| m.attributes.get_or_default());
            stack.last_mut().unwrap().2.push(Card {
                uri: uri.to_string(),
                kind: Kind::Playlist,
                title: a.map(|a| a.name().to_string()).unwrap_or_default(),
                subtitle: meta.map(|m| m.owner_username().to_string()).unwrap_or_default(),
                image: a.and_then(picture_url),
            });
        }
    }
    while stack.len() > 1 {
        let (_, _, cards) = stack.pop().unwrap();
        stack.last_mut().unwrap().2.extend(cards);
    }
    Ok((stack.pop().unwrap().2, folders))
}

fn decode(s: &str) -> String {
    let s = s.replace('+', " ");
    let b = s.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One of Home's personal shelves (Made for you, Your top mixes) through the private Home query.
async fn home_section(sh: &Shared, section: &str) -> R<Vec<Card>> {
    let s = &sh.session;
    let login = s.login5().auth_token().await.map_err(|e| format!("home login: {e}"))?;
    let client_token = s.spclient().client_token().await.map_err(|e| format!("home token: {e}"))?;
    let grant = sh.api.token(false).await?;
    let body = json!({
        "operationName": "homeSection",
        "variables": {"uri": section, "country": s.country(), "timeZone": "Europe/Stockholm", "sp_t": grant,
                      "sectionItemsLimit": 20, "sectionItemsOffset": 0},
        "extensions": {"persistedQuery": {"version": 1, "sha256Hash": HOME_SECTION_HASH}}
    });
    let res = sh.api.http.post(PATHFINDER).bearer_auth(&login.access_token).header("client-token", client_token).json(&body).send().await.map_err(|e| e.to_string())?;
    if !res.status().is_success() {
        return Err(format!("Home said {}", res.status()));
    }
    let v: Value = res.json().await.map_err(|e| e.to_string())?;
    let mut cards = vec![];
    for sec in v.pointer("/data/homeSections/sections").and_then(Value::as_array).cloned().unwrap_or_default() {
        for item in sec.pointer("/sectionItems/items").and_then(Value::as_array).cloned().unwrap_or_default() {
            let Some(d) = item.pointer("/content/data") else { continue };
            if d["__typename"].as_str() != Some("Playlist") {
                continue;
            }
            let Some(uri) = d["uri"].as_str() else { continue };
            let image = d.pointer("/images/items/0/sources").and_then(Value::as_array).and_then(|s| {
                s.iter().filter_map(|x| x["url"].as_str()).find(|u| u.starts_with("https://")).map(str::to_string)
            });
            let desc = d["description"].as_str().unwrap_or("");
            cards.push(Card {
                uri: uri.to_string(),
                kind: Kind::Playlist,
                title: d["name"].as_str().unwrap_or("").to_string(),
                subtitle: strip_tags(desc),
                image,
            });
        }
    }
    Ok(cards)
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut tag = false;
    for c in s.chars() {
        match c {
            '<' => tag = true,
            '>' => tag = false,
            _ if !tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&").replace("&#x27;", "'").replace("&quot;", "\"")
}

// ── the backend ──────────────────────────────────────────────
/// One connection to Spotify. When it is lost (the network drops, Spotify closes it) a new one is made,
/// with a new Shared; the Web API and the caches carry over.
struct Shared {
    api: Arc<Api>,
    session: Session,
    spirc: Spirc,
    tx: mpsc::Sender<Event>,
    wake: Wake,
    state: Mutex<PlayerState>,
    /// uri → (title, cover), from everything seen, for headers and "Playing from"
    names: Arc<Mutex<HashMap<String, (String, Option<String>)>>>,
    folders: Arc<Mutex<HashMap<String, Vec<Card>>>>,
    dir: PathBuf,
}

impl Shared {
    fn send(&self, e: Event) {
        let _ = self.tx.send(e);
        (self.wake)();
    }

    fn remember(&self, cards: &[Card]) {
        let mut n = self.names.lock().unwrap();
        for c in cards {
            if !c.title.is_empty() {
                n.insert(c.uri.clone(), (c.title.clone(), c.image.clone()));
            }
        }
    }

    fn push_state(&self) {
        let s = self.state.lock().unwrap().clone();
        // Android's media session from here, not the screen: the screen sleeps while the app is in the background
        crate::android::now_playing(&s);
        self.send(Event::Player(s));
    }

    fn save<T: Serialize>(&self, name: &str, v: &T) {
        if let Ok(s) = serde_json::to_string(v) {
            let _ = std::fs::write(self.dir.join(name), s);
        }
    }
}

pub struct Paths {
    /// Private: webapi.json, cache/credentials.json, home.json, library.json
    pub data: PathBuf,
}

pub fn signed_in(p: &Paths) -> bool {
    p.data.join("webapi.json").exists() && p.data.join("cache/credentials.json").exists()
}

pub fn start(wake: Wake, paths: Paths, silent: bool) -> Backend {
    let (tx, rx_req) = mpsc::channel::<Request>();
    let (tx_ev, rx) = mpsc::channel::<Event>();
    std::thread::Builder::new()
        .name("spotify".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("runtime");
            rt.block_on(run(wake, paths, silent, rx_req, tx_ev));
        })
        .unwrap();
    Backend { tx, rx }
}

async fn run(wake: Wake, paths: Paths, silent: bool, rx_req: mpsc::Receiver<Request>, tx: mpsc::Sender<Event>) {
    let send = |e: Event| {
        let _ = tx.send(e);
        wake();
    };
    // what was on screen last time, at once
    for (f, home) in [("home.json", true), ("library.json", false)] {
        if let Ok(s) = std::fs::read_to_string(paths.data.join(f)) {
            if home {
                if let Ok(v) = serde_json::from_str::<Vec<Shelf>>(&s) {
                    send(Event::Home(v));
                }
            } else if let Ok(v) = serde_json::from_str::<Vec<Card>>(&s) {
                send(Event::Library(v));
            }
        }
    }
    let web: Option<WebToken> = std::fs::read_to_string(paths.data.join("webapi.json")).ok().and_then(|s| serde_json::from_str(&s).ok());
    let cache = Cache::new(Some(paths.data.join("cache")), None, None, None).ok();
    let creds: Option<Credentials> = cache.as_ref().and_then(|c| c.credentials());
    let (Some(web), Some(creds)) = (web, creds) else {
        send(Event::SignIn(None));
        // nothing can work; answer requests with silence until restarted after sign-in
        while rx_req.recv().is_ok() {}
        return;
    };
    // the client the sign-in was made with (tools/login); on the stick librespot passes as Linux for the
    // same reason (vendor/librespot-core/PLINT.md)
    let config = SessionConfig { client_id: "65b708073fc0480ea92a077233ca87bd".into(), device_id: DEVICE_ID.into(), autoplay: Some(true), ..Default::default() };
    let mixer: Arc<dyn Mixer> = match SoftMixer::open(MixerConfig::default()) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            send(Event::Toast(format!("sound: {e}")));
            return;
        }
    };
    let http = reqwest::Client::builder().timeout(Duration::from_secs(20)).build().unwrap();
    let api = Arc::new(Api { http, tok: tokio::sync::Mutex::new(web), path: paths.data.join("webapi.json") });
    let names: Arc<Mutex<HashMap<String, (String, Option<String>)>>> = Arc::default();
    let folders: Arc<Mutex<HashMap<String, Vec<Card>>>> = Arc::default();

    // the connection of the moment; None while (re)connecting
    let (now_tx, now_rx) = tokio::sync::watch::channel::<Option<Arc<Shared>>>(None);
    // a request that found the connection closed says so here, so a new one is made at once
    let lost = Arc::new(tokio::sync::Notify::new());

    // requests from the screen, each on its own task so a slow page never holds up play/pause
    let (qtx, mut qrx) = tokio::sync::mpsc::unbounded_channel::<Request>();
    std::thread::spawn(move || {
        while let Ok(r) = rx_req.recv() {
            if qtx.send(r).is_err() {
                return;
            }
        }
    });
    let (lost2, tx2, wake2) = (lost.clone(), tx.clone(), wake.clone());
    tokio::spawn(async move {
        while let Some(r) = qrx.recv().await {
            let (mut now, lost, tx, wake) = (now_rx.clone(), lost2.clone(), tx2.clone(), wake2.clone());
            tokio::spawn(async move {
                // made while reconnecting: it runs once the connection is back, if that is soon
                let sh = tokio::time::timeout(Duration::from_secs(20), async { now.wait_for(|s| s.is_some()).await.map(|s| s.clone()) }).await;
                let Ok(Ok(Some(sh))) = sh else {
                    let _ = tx.send(Event::Toast("Can't reach Spotify right now".into()));
                    wake();
                    return;
                };
                if let Err(e) = handle(&sh, r).await {
                    log::warn!("{e}");
                    if e.contains("channel closed") {
                        lost.notify_one();
                        sh.send(Event::Toast("Lost Spotify, reconnecting…".into()));
                    } else {
                        sh.send(Event::Toast(e));
                    }
                }
            });
        }
    });

    let mut first = true;
    let mut tries = 0u32;
    loop {
        let session = Session::new(config.clone(), cache.clone());
        let player = Player::new(PlayerConfig::default(), session.clone(), mixer.get_soft_volume(), move || crate::audio::sink(silent));
        let events = player.get_player_event_channel();
        let connect = ConnectConfig { name: DEVICE_NAME.into(), device_type: DeviceType::Tv, initial_volume: u16::MAX, ..Default::default() };
        match Spirc::new(connect, session.clone(), creds.clone(), player.clone(), mixer.clone()).await {
            Ok((spirc, task)) => {
                tries = 0;
                let sh = Arc::new(Shared {
                    api: api.clone(),
                    session: session.clone(),
                    spirc,
                    tx: tx.clone(),
                    wake: wake.clone(),
                    state: Mutex::new(PlayerState::default()),
                    names: names.clone(),
                    folders: folders.clone(),
                    dir: paths.data.clone(),
                });
                if first {
                    sh.send(Event::SignIn(Some(session.username())));
                    log::info!("signed in as {} ({})", session.username(), session.country());
                } else {
                    // what played went with the old connection: the bar says nothing plays
                    sh.push_state();
                    log::info!("reconnected to Spotify");
                }
                first = false;
                now_tx.send_replace(Some(sh.clone()));
                let mut task = tokio::spawn(task);
                let mut task_done = false;
                tokio::select! {
                    _ = &mut task => {
                        task_done = true;
                        log::warn!("lost Spotify: the Connect link ended")
                    }
                    _ = player_events(&sh, events) => log::warn!("lost Spotify: the player stopped"),
                    _ = lost.notified() => log::warn!("lost Spotify: a request found the connection closed"),
                    _ = ended(&session) => log::warn!("lost Spotify: the session ended"),
                }
                now_tx.send_replace(None);
                let _ = sh.spirc.shutdown();
                session.shutdown();
                if !task_done {
                    // let the old link say goodbye, but not for long when the network is gone
                    let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
                }
            }
            Err(e) if matches!(e.kind, librespot_core::error::ErrorKind::Unauthenticated | librespot_core::error::ErrorKind::PermissionDenied) => {
                log::error!("connect: {e}");
                send(Event::Toast(format!("Spotify refused the sign-in: {e}")));
                send(Event::SignIn(None));
                return;
            }
            Err(e) => {
                log::warn!("connect: {e}");
                if tries == 0 {
                    send(Event::Toast("Could not reach Spotify, trying again".into()));
                }
                session.shutdown();
            }
        }
        drop(player);
        // straight away the first time (the link was just lost), then slower while Spotify stays out of reach
        let wait = [0, 2, 5, 10, 30][(tries as usize).min(4)];
        tries += 1;
        tokio::time::sleep(Duration::from_secs(wait)).await;
    }
}

/// Returns when the session has ended (it is checked every few seconds).
async fn ended(session: &Session) {
    while !session.is_invalid() {
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
}

/// The player's events into the screen's picture of what plays. Returns when the player is gone.
async fn player_events(sh: &Arc<Shared>, mut events: librespot_playback::player::PlayerEventChannel) {
    while let Some(ev) = events.recv().await {
        let mut changed = true;
        let mut fetch = false;
        {
            let mut s = sh.state.lock().unwrap();
            match ev {
                PlayerEvent::TrackChanged { audio_item } => {
                    let a = *audio_item;
                    let (artists, album) = match &a.unique_fields {
                        librespot_metadata::audio::UniqueFields::Track { artists, album, .. } => (
                            artists.0.iter().map(|x| (x.name.clone(), x.id.to_uri().unwrap_or_default())).collect(),
                            album.clone(),
                        ),
                        _ => (vec![], String::new()),
                    };
                    let image = a.covers.iter().min_by_key(|c| (c.width - 300).abs()).map(|c| c.url.clone());
                    s.track = Some(Track { uri: a.uri.clone(), name: a.name.clone(), artists, album: (album, String::new()), image, duration_ms: a.duration_ms, explicit: a.is_explicit, playable: true });
                    s.position_ms = 0;
                    s.at = Some(Instant::now());
                    fetch = true;
                }
                PlayerEvent::Playing { position_ms, .. } => {
                    s.playing = true;
                    s.position_ms = position_ms;
                    s.at = Some(Instant::now());
                }
                PlayerEvent::Paused { position_ms, .. } => {
                    s.playing = false;
                    s.position_ms = position_ms;
                    s.at = Some(Instant::now());
                }
                PlayerEvent::Seeked { position_ms, .. } | PlayerEvent::PositionCorrection { position_ms, .. } | PlayerEvent::PositionChanged { position_ms, .. } => {
                    s.position_ms = position_ms;
                    s.at = Some(Instant::now());
                }
                PlayerEvent::Stopped { .. } => s.playing = false,
                PlayerEvent::ShuffleChanged { shuffle } => s.shuffle = shuffle,
                PlayerEvent::RepeatChanged { context, track } => {
                    s.repeat = if track { Repeat::Track } else if context { Repeat::Context } else { Repeat::Off }
                }
                PlayerEvent::Unavailable { .. } => {
                    drop(s);
                    sh.send(Event::Toast("That song can't be played".into()));
                    continue;
                }
                _ => changed = false,
            }
        }
        if changed {
            sh.push_state();
        }
        if fetch {
            let sh = sh.clone();
            tokio::spawn(async move { after_track_change(&sh).await });
        }
    }
}

/// After a new song: is it liked, where is it playing from, what comes next.
async fn after_track_change(sh: &Arc<Shared>) {
    let uri = match sh.state.lock().unwrap().track.as_ref() {
        Some(t) => t.uri.clone(),
        None => return,
    };
    // the per-kind checks (/me/tracks/contains...) are closed to new apps (403); /me/library is the open one
    if let Ok(v) = sh.api.get(&format!("/me/library/contains?uris={}", enc(&uri))).await {
        sh.state.lock().unwrap().liked = v[0].as_bool().unwrap_or(false);
    }
    if let Some(t) = tracks_by_uri(sh, std::slice::from_ref(&uri)).await.into_iter().next() {
        {
            let mut s = sh.state.lock().unwrap();
            if let Some(cur) = s.track.as_mut().filter(|c| c.uri == uri) {
                cur.album = t.album;
                if cur.image.is_none() {
                    cur.image = t.image;
                }
            }
        }
    }
    if let Ok(v) = sh.api.get("/me/player").await {
        if let Some(ctx) = v["context"]["uri"].as_str() {
            let title = sh.names.lock().unwrap().get(ctx).map(|n| n.0.clone());
            let mut s = sh.state.lock().unwrap();
            s.context_uri = ctx.to_string();
            if let Some(t) = title {
                s.context_title = t;
            }
        }
    }
    refresh_queue(sh).await;
    sh.push_state();
}

async fn refresh_queue(sh: &Shared) {
    match sh.api.get("/me/player/queue").await {
        Ok(v) => {
            let next: Vec<Track> = v["queue"].as_array().map(|a| a.iter().filter_map(track_of).collect()).unwrap_or_default();
            log::info!("queue: {} next", next.len());
            let mut s = sh.state.lock().unwrap();
            s.queue.clear();
            s.next = next;
        }
        Err(e) => log::warn!("queue: {e}"),
    }
}

async fn handle(sh: &Arc<Shared>, r: Request) -> R<()> {
    let sp = &sh.spirc;
    let e = |x: librespot_core::Error| x.to_string();
    match r {
        Request::Home => {
            let shelves = home(sh).await;
            if !shelves.is_empty() {
                sh.save("home.json", &shelves);
                sh.send(Event::Home(shelves));
            }
        }
        Request::Library => {
            let items = library(sh).await?;
            sh.save("library.json", &items);
            sh.send(Event::Library(items));
        }
        Request::Page(uri) => {
            let p = page(sh, &uri).await?;
            sh.remember(&[Card { uri: p.uri.clone(), kind: p.kind, title: p.title.clone(), subtitle: String::new(), image: p.image.clone() }]);
            sh.send(Event::Page(p));
        }
        Request::Search(q) => {
            let v = sh.api.get(&format!("/search?q={}&type=track,artist,album,playlist&limit=10", enc(&q))).await?;
            let cards = |k: &str| v[k]["items"].as_array().map(|a| a.iter().filter_map(card_of).collect::<Vec<_>>()).unwrap_or_default();
            let r = SearchResults {
                query: q,
                tracks: v["tracks"]["items"].as_array().map(|a| a.iter().filter_map(track_of).take(6).collect()).unwrap_or_default(),
                artists: cards("artists"),
                albums: cards("albums"),
                playlists: cards("playlists"),
            };
            sh.remember(&r.artists);
            sh.remember(&r.albums);
            sh.remember(&r.playlists);
            sh.send(Event::Search(r));
        }
        Request::Play { context, index, track, shuffle, tracks } => {
            let ctx = if context == LIKED { format!("spotify:user:{}:collection", sh.session.username()) } else { context.clone() };
            let opts = LoadRequestOptions {
                start_playing: true,
                seek_to: 0,
                context_options: Some(LoadContextOptions::Options(Options { shuffle, repeat: false, repeat_track: false })),
                playing_track: track.clone().map(PlayingTrack::Uri).or(index.map(|i| PlayingTrack::Index(i as u32))),
            };
            sp.activate().map_err(e)?;
            let req = if !tracks.is_empty() {
                LoadRequest::from_tracks(tracks, opts)
            } else if ctx.starts_with("spotify:track:") {
                LoadRequest::from_tracks(vec![ctx], opts)
            } else {
                LoadRequest::from_context_uri(ctx, opts)
            };
            sp.load(req).map_err(e)?;
            let title = sh.names.lock().unwrap().get(&context).map(|n| n.0.clone()).unwrap_or_default();
            let mut s = sh.state.lock().unwrap();
            s.context_uri = context;
            s.context_title = title;
        }
        Request::PlayPause => sp.play_pause().map_err(e)?,
        Request::Resume => sp.play().map_err(e)?,
        Request::Pause => sp.pause().map_err(e)?,
        Request::Next => sp.next().map_err(e)?,
        Request::Prev => sp.prev().map_err(e)?,
        Request::Seek(ms) => sp.set_position_ms(ms).map_err(e)?,
        Request::Shuffle(on) => sp.shuffle(on).map_err(e)?,
        Request::Repeat(r) => {
            sp.repeat(r == Repeat::Context).map_err(e)?;
            sp.repeat_track(r == Repeat::Track).map_err(e)?;
        }
        Request::Save(uri, on) => {
            let m = if on { reqwest::Method::PUT } else { reqwest::Method::DELETE };
            // songs and albums (following a playlist needs a playlist-modify sign-in, so pages offer no button)
            let path = if uri.starts_with("spotify:track:") || uri.starts_with("spotify:album:") {
                format!("/me/library?uris={}", enc(&uri))
            } else {
                return Ok(());
            };
            sh.api.call(m, &path, None).await?;
            {
                let mut s = sh.state.lock().unwrap();
                if s.track.as_ref().is_some_and(|t| t.uri == uri) {
                    s.liked = on;
                }
            }
            sh.push_state();
            sh.send(Event::Toast(if on { "Saved to your library".into() } else { "Removed from your library".into() }));
        }
        Request::AddToQueue(t) | Request::PlayNext(t) => {
            // the Web API only adds to the end of the queue: "Play next" is the same as "Add to queue"
            sh.api.call(reqwest::Method::POST, &format!("/me/player/queue?uri={}&device_id={DEVICE_ID}", enc(&t.uri)), None).await?;
            sh.send(Event::Toast("Added to queue".into()));
            sh.state.lock().unwrap().queue.push(t);
            sh.push_state();
            // Spotify's queue shows it a moment later
            tokio::time::sleep(Duration::from_millis(2500)).await;
            refresh_queue(sh).await;
            sh.push_state();
        }
        Request::Lyrics(uri) => {
            let l = lyrics(sh, &uri).await;
            sh.send(Event::Lyrics(l));
        }
        Request::SkipTo(uri) => {
            let n = sh.state.lock().unwrap().next.iter().position(|t| t.uri == uri);
            if let Some(n) = n {
                for _ in 0..=n {
                    sp.next().map_err(e)?;
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
            }
        }
    }
    Ok(())
}

async fn home(sh: &Arc<Shared>) -> Vec<Shelf> {
    let (recent, mfy, mixes, lib) = tokio::join!(recently_played(sh), home_section(sh, MADE_FOR_YOU), home_section(sh, TOP_MIXES), sh.api.get("/me/playlists?limit=20"));
    let mut shelves = vec![];
    match recent {
        Ok(c) if !c.is_empty() => shelves.push(Shelf { title: "Recently played".into(), cards: c }),
        Err(e) => log::warn!("recently played: {e}"),
        _ => {}
    }
    for (title, r) in [("Made for you", mfy), ("Your top mixes", mixes)] {
        match r {
            Ok(c) if !c.is_empty() => {
                sh.remember(&c);
                shelves.push(Shelf { title: title.into(), cards: c })
            }
            Err(e) => log::warn!("{title}: {e}"),
            _ => {}
        }
    }
    if let Ok(v) = lib {
        let mut cards: Vec<Card> = v["items"].as_array().map(|a| a.iter().filter_map(card_of).filter(|c| !c.title.is_empty()).collect()).unwrap_or_default();
        cards.insert(0, liked_card(None));
        sh.remember(&cards);
        shelves.push(Shelf { title: "Your playlists".into(), cards });
    }
    shelves
}

/// What was played lately, as the playlists, albums and artists it was played from.
async fn recently_played(sh: &Arc<Shared>) -> R<Vec<Card>> {
    let v = sh.api.get("/me/player/recently-played?limit=50").await?;
    let mut seen = std::collections::HashSet::new();
    let mut cards = vec![];
    let mut want_artists = vec![];
    for item in v["items"].as_array().cloned().unwrap_or_default() {
        let t = &item["track"];
        let ctx_type = item["context"]["type"].as_str().unwrap_or("");
        let ctx_uri = item["context"]["uri"].as_str().unwrap_or("");
        let (uri, card) = match ctx_type {
            "playlist" => (ctx_uri.to_string(), None),
            "artist" => {
                want_artists.push(id_of(ctx_uri).to_string());
                (ctx_uri.to_string(), None)
            }
            "collection" => (LIKED.to_string(), Some(liked_card(None))),
            _ => {
                let al = &t["album"];
                (al["uri"].as_str().unwrap_or("").to_string(), card_of(&json!({"type": "album", "uri": al["uri"], "name": al["name"], "artists": al["artists"], "images": al["images"]})))
            }
        };
        if uri.is_empty() || !seen.insert(uri.clone()) {
            continue;
        }
        cards.push((uri, card));
        if cards.len() >= 12 {
            break;
        }
    }
    let artists: HashMap<String, Card> = if want_artists.is_empty() {
        HashMap::new()
    } else {
        let v = sh.api.get(&format!("/artists?ids={}", want_artists.iter().take(50).cloned().collect::<Vec<_>>().join(","))).await.unwrap_or(Value::Null);
        v["artists"].as_array().map(|a| a.iter().filter_map(card_of).map(|c| (c.uri.clone(), c)).collect()).unwrap_or_default()
    };
    let mut out = vec![];
    for (uri, card) in cards {
        let card = match card {
            Some(c) => Some(c),
            None if uri.starts_with("spotify:artist:") => artists.get(&uri).cloned(),
            None => playlist_card(sh, &uri).await,
        };
        if let Some(c) = card {
            out.push(c);
        }
    }
    sh.remember(&out);
    Ok(out)
}

/// A playlist's name and cover: what we already know, the Web API, or the session (Spotify's own).
async fn playlist_card(sh: &Arc<Shared>, uri: &str) -> Option<Card> {
    if let Some((title, image)) = sh.names.lock().unwrap().get(uri).cloned() {
        return Some(Card { uri: uri.into(), kind: Kind::Playlist, title, subtitle: String::new(), image });
    }
    let id = id_of(uri);
    if let Ok(v) = sh.api.get(&format!("/playlists/{id}?fields=uri,type,name,images,owner(display_name)")).await {
        if let Some(c) = card_of(&v).filter(|c| !c.title.is_empty()) {
            return Some(c);
        }
    }
    let l = session_playlist(&sh.session, id).await.ok()?;
    Some(Card { uri: uri.into(), kind: Kind::Playlist, title: l.name, subtitle: if l.owner == "spotify" { "Spotify".into() } else { l.owner }, image: l.image })
}

async fn library(sh: &Arc<Shared>) -> R<Vec<Card>> {
    let (pls, albums, artists, liked, root) = tokio::join!(
        sh.api.pages("/me/playlists?limit=50", None, 20),
        sh.api.pages("/me/albums?limit=50", None, 20),
        sh.api.pages("/me/following?type=artist&limit=50", Some("artists"), 20),
        sh.api.get("/me/tracks?limit=1"),
        rootlist(&sh.session),
    );
    let web: HashMap<String, Card> = pls?.iter().filter_map(card_of).map(|c| (c.uri.clone(), c)).collect();
    let mut out = vec![liked_card(liked.ok().and_then(|v| v["total"].as_u64()))];
    // fill each card from the Web API where it knows more (the rootlist has no owner names)
    let fill = |c: Card| -> Card {
        match web.get(&c.uri) {
            Some(w) => Card { title: if w.title.is_empty() { c.title } else { w.title.clone() }, subtitle: w.subtitle.clone(), image: w.image.clone().or(c.image), ..c },
            None => c,
        }
    };
    match root {
        Ok((top, folders)) => {
            let mut placed = std::collections::HashSet::new();
            let mut fixed = HashMap::new();
            for (id, cards) in folders {
                let cards: Vec<Card> = cards.into_iter().map(&fill).collect();
                placed.extend(cards.iter().map(|c| c.uri.clone()));
                fixed.insert(id, cards);
            }
            for c in top {
                placed.insert(c.uri.clone());
                out.push(fill(c));
            }
            for (u, c) in &web {
                if !placed.contains(u) {
                    out.push(c.clone());
                }
            }
            *sh.folders.lock().unwrap() = fixed;
        }
        Err(e) => {
            log::warn!("{e}");
            out.extend(web.values().cloned());
        }
    }
    for c in out.iter_mut() {
        if c.title.is_empty() {
            c.title = "Playlist".into();
        }
        if c.subtitle == "spotify" {
            c.subtitle = "Spotify".into();
        }
    }
    out.extend(albums.unwrap_or_default().iter().filter_map(|i| card_of(&i["album"])));
    out.extend(artists.unwrap_or_default().iter().filter_map(card_of));
    sh.remember(&out);
    Ok(out)
}

/// Songs by uri, over the session, twelve at a time (the Web API's several-tracks lookup is closed to
/// new apps: 403). In the order asked.
async fn tracks_by_uri(sh: &Arc<Shared>, uris: &[String]) -> Vec<Track> {
    use librespot_metadata::Metadata;
    let gate = Arc::new(tokio::sync::Semaphore::new(12));
    let mut set = tokio::task::JoinSet::new();
    for (i, u) in uris.iter().filter(|u| u.starts_with("spotify:track:")).enumerate() {
        let (s, gate, u) = (sh.session.clone(), gate.clone(), u.clone());
        set.spawn(async move {
            let _permit = gate.acquire().await;
            let id = librespot_core::SpotifyUri::from_uri(&u).ok()?;
            let t = librespot_metadata::Track::get(&s, &id).await.ok()?;
            Some((i, session_track(&t)))
        });
    }
    let mut got: Vec<(usize, Track)> = set.join_all().await.into_iter().flatten().collect();
    got.sort_by_key(|g| g.0);
    got.into_iter().map(|g| g.1).collect()
}

fn session_track(t: &librespot_metadata::Track) -> Track {
    let cover = t.album.covers.0.iter().find(|c| matches!(c.size, librespot_metadata::image::ImageSize::DEFAULT)).or_else(|| t.album.covers.0.first());
    Track {
        uri: t.id.to_uri().unwrap_or_default(),
        name: t.name.clone(),
        artists: t.artists.0.iter().map(|a| (a.name.clone(), a.id.to_uri().unwrap_or_default())).collect(),
        album: (t.album.name.clone(), t.album.id.to_uri().unwrap_or_default()),
        image: cover.and_then(|c| c.id.to_base16().ok()).map(|h| format!("https://i.scdn.co/image/{h}")),
        duration_ms: t.duration.max(0) as u32,
        explicit: t.is_explicit,
        playable: true,
    }
}

/// Spotify's own lyrics (Musixmatch), over the session: synced line by line where Spotify has the timing.
async fn lyrics(sh: &Shared, uri: &str) -> Lyrics {
    use librespot_metadata::lyrics::{Lyrics as L, SyncType};
    let mut out = Lyrics { track: uri.into(), ..Default::default() };
    let Ok(id) = librespot_core::SpotifyId::from_base62(id_of(uri)) else { return out };
    match L::get(&sh.session, &id).await {
        Ok(l) => {
            out.synced = l.lyrics.sync_type == SyncType::LineSynced;
            out.lines = l.lyrics.lines.iter().map(|x| (x.start_time_ms.parse().unwrap_or(0), x.words.trim().to_string())).collect();
            out.provider = l.lyrics.provider_display_name.clone();
        }
        // a song without lyrics is a 404
        Err(e) if e.kind == librespot_core::error::ErrorKind::NotFound => {}
        Err(e) => {
            log::warn!("lyrics {uri}: {e}");
            out.failed = true;
        }
    }
    out
}

async fn page(sh: &Arc<Shared>, uri: &str) -> R<Page> {
    let id = id_of(uri).to_string();
    if uri == LIKED {
        // the first 50 at once, then the rest page by page (1,600 songs is 32 requests)
        let mut url = "/me/tracks?limit=50".to_string();
        let mut tracks: Vec<Track> = vec![];
        let mut total = 0;
        for n in 0..60 {
            let v = sh.api.get(&url).await?;
            total = v["total"].as_u64().unwrap_or(0);
            tracks.extend(v["items"].as_array().map(|a| a.iter().filter_map(|i| track_of(&i["track"])).collect::<Vec<_>>()).unwrap_or_default());
            let next = v["next"].as_str().map(str::to_string);
            let page = Page { uri: uri.into(), kind: Kind::Liked, title: "Liked Songs".into(), subtitle: format!("{total} songs"), tracks: tracks.clone(), ..Default::default() };
            match next {
                Some(nx) => {
                    // show what has come so far: after the first page, then every fifth
                    if n % 5 == 0 {
                        sh.send(Event::Page(page));
                    }
                    url = nx;
                }
                None => return Ok(page),
            }
        }
        return Ok(Page { uri: uri.into(), kind: Kind::Liked, title: "Liked Songs".into(), subtitle: format!("{total} songs"), tracks, ..Default::default() });
    }
    if uri.starts_with("spotify:folder:") {
        let items = sh.folders.lock().unwrap().get(uri).cloned().unwrap_or_default();
        let title = sh.names.lock().unwrap().get(uri).map(|n| n.0.clone()).unwrap_or("Folder".into());
        return Ok(Page { uri: uri.into(), kind: Kind::Folder, title, subtitle: format!("Folder • {} playlists", items.len()), items, ..Default::default() });
    }
    if uri.starts_with("spotify:playlist:") {
        // the user's own and other people's playlists over the Web API; Spotify's own over the session
        if let Ok(v) = sh.api.get(&format!("/playlists/{id}?fields=uri,name,description,images,owner(display_name),tracks(total)")).await {
            let items = sh.api.pages(&format!("/playlists/{id}/tracks?limit=100&fields=items(track(uri,name,type,is_local,is_playable,duration_ms,explicit,artists(name,uri),album(name,uri,images))),next"), None, 20).await;
            if let Ok(items) = items {
                let tracks: Vec<Track> = items.iter().filter_map(|i| track_of(&i["track"])).collect();
                return Ok(Page {
                    uri: uri.into(),
                    kind: Kind::Playlist,
                    title: v["name"].as_str().unwrap_or("").into(),
                    subtitle: format!("{} • {}", v["owner"]["display_name"].as_str().unwrap_or(""), songs(tracks.len())),
                    image: img(&v["images"]),
                    tracks,
                    ..Default::default()
                });
            }
        }
        let l = session_playlist(&sh.session, &id).await?;
        let tracks = tracks_by_uri(sh, &l.uris).await;
        let owner = if l.owner == "spotify" { "Spotify".to_string() } else { l.owner };
        let _ = l.description;
        return Ok(Page { uri: uri.into(), kind: Kind::Playlist, title: l.name, subtitle: format!("{owner} • {}", songs(tracks.len())), image: l.image, tracks, ..Default::default() });
    }
    if uri.starts_with("spotify:album:") {
        let (p1, p2) = (format!("/albums/{id}"), format!("/me/library/contains?uris=spotify:album:{id}"));
        let (v, saved) = tokio::join!(sh.api.get(&p1), sh.api.get(&p2));
        let v = v?;
        let mut raw = v["tracks"]["items"].as_array().cloned().unwrap_or_default();
        if let Some(next) = v["tracks"]["next"].as_str() {
            raw.extend(sh.api.pages(next, None, 10).await.unwrap_or_default());
        }
        let album = json!({"name": v["name"], "uri": v["uri"], "images": v["images"]});
        let tracks = raw
            .iter()
            .filter_map(|t| {
                let mut t = t.clone();
                t["album"] = album.clone();
                track_of(&t)
            })
            .collect::<Vec<_>>();
        let year = v["release_date"].as_str().unwrap_or("").get(..4).unwrap_or("").to_string();
        return Ok(Page {
            uri: uri.into(),
            kind: Kind::Album,
            title: v["name"].as_str().unwrap_or("").into(),
            subtitle: format!("{} • {year} • {}", names(&v["artists"]), songs(tracks.len())),
            image: img(&v["images"]),
            tracks,
            saved: saved.ok().and_then(|s| s[0].as_bool()),
            ..Default::default()
        });
    }
    if uri.starts_with("spotify:artist:") {
        // top tracks are closed to new apps (403): over the session; releases at most 10 a page
        let (p1, p3) = (format!("/artists/{id}"), format!("/artists/{id}/albums?include_groups=album,single&limit=10"));
        let top = async {
            use librespot_metadata::Metadata;
            let au = librespot_core::SpotifyUri::from_uri(uri).ok()?;
            let ar = librespot_metadata::Artist::get(&sh.session, &au).await.ok()?;
            let country = sh.session.country();
            let tt = ar.top_tracks.0.iter().find(|t| t.country == country).or_else(|| ar.top_tracks.0.first())?;
            Some(tt.tracks.0.iter().take(10).filter_map(|u| u.to_uri().ok()).collect::<Vec<String>>())
        };
        let (a, top, albums) = tokio::join!(sh.api.get(&p1), top, sh.api.pages(&p3, None, 4));
        let a = a?;
        let tracks = tracks_by_uri(sh, &top.unwrap_or_default()).await;
        let all: Vec<Value> = albums.unwrap_or_default();
        let pick = |g: &str| Shelf {
            title: if g == "album" { "Albums".into() } else { "Singles and EPs".into() },
            cards: all
                .iter()
                .filter(|x| x["album_type"].as_str() == Some(g) || (g == "single" && x["album_type"].as_str() == Some("compilation")))
                .filter_map(|x| {
                    card_of(x).map(|mut c| {
                        c.subtitle = x["release_date"].as_str().unwrap_or("").get(..4).unwrap_or("").to_string();
                        c
                    })
                })
                .collect(),
        };
        let followers = a["followers"]["total"].as_u64().filter(|n| *n > 0).map(|n| format!("{} followers", group(n))).unwrap_or_default();
        return Ok(Page {
            uri: uri.into(),
            kind: Kind::Artist,
            title: a["name"].as_str().unwrap_or("").into(),
            subtitle: followers,
            image: img(&a["images"]),
            tracks,
            shelves: vec![pick("album"), pick("single")],
            ..Default::default()
        });
    }
    Err(format!("can't open {uri}"))
}

fn songs(n: usize) -> String {
    if n == 1 { "1 song".into() } else { format!("{n} songs") }
}

fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(' ');
        }
        out.push(c);
    }
    out
}
