//! Sample data and a pretend player, so every screen can be built and checked on Plint without Spotify
//! or the TV. Covers are `sample:` images drawn by `images.rs`. Names include long ones and å ä ö on purpose.
use crate::backend::{Backend, Event, Request, Wake};
use crate::model::*;
use std::collections::HashSet;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn card(uri: &str, kind: Kind, title: &str, subtitle: &str) -> Card {
    Card { uri: uri.into(), kind, title: title.into(), subtitle: subtitle.into(), image: Some(format!("sample:{uri}")) }
}

fn pl(id: &str, title: &str, sub: &str) -> Card {
    card(&format!("spotify:playlist:{id}"), Kind::Playlist, title, sub)
}

fn al(id: &str, title: &str, artist: &str) -> Card {
    card(&format!("spotify:album:{id}"), Kind::Album, title, artist)
}

fn ar(id: &str, name: &str) -> Card {
    card(&format!("spotify:artist:{id}"), Kind::Artist, name, "Artist")
}

fn liked() -> Card {
    card("spotify:collection:tracks", Kind::Liked, "Liked Songs", "Playlist • 250 songs")
}

const WORDS: &[&str] = &[
    "Midnight", "Orange", "Garden", "Dog", "Club", "Gimme", "Money", "Rule", "World", "Simple", "Things", "Burn",
    "Teenager", "Major", "Delivery", "Service", "Chance", "Mustard", "Hanging", "Out", "Tuesday", "Stilla",
    "Ödesmättat", "Hjärta", "Vinter", "Kväll", "Paper", "Planes", "Silver", "Lining", "Echo", "Static", "Neon",
];
const ARTISTS: &[(&str, &str)] = &[
    ("Good Kid", "goodkid"), ("The Doozers", "doozers"), ("maxime.", "maxime"), ("austenyo", "austenyo"),
    ("Orange Dog Club", "odc"), ("Lindsey Stirling", "lindsey"), ("Sabrina Carpenter", "sabrina"),
    ("Kent", "kent"), ("Veronica Maggio", "maggio"), ("First Aid Kit", "fak"),
];

/// Made-up lyrics: a line every four and a half seconds; every fifth song has none, every seventh no timing.
fn lyrics(uri: &str) -> Lyrics {
    let h = hash(uri);
    if h % 5 == 0 {
        return Lyrics { track: uri.into(), ..Default::default() };
    }
    let lines = (0..44)
        .map(|i| {
            let w = |k: usize| WORDS[(h as usize / 7 + i * 3 + k) % WORDS.len()];
            let words = match i % 11 {
                5 => "♪".to_string(),
                9 => format!("{} {} and the {} of {}, a line long enough to need a second row on the screen", w(0), w(1), w(2), w(3)),
                _ => format!("{} {} {}", w(0), w(1).to_lowercase(), w(2).to_lowercase()),
            };
            (6_000 + i as u32 * 4_500, words)
        })
        .collect();
    Lyrics { track: uri.into(), synced: h % 7 != 1, lines, provider: "Musixmatch".into(), failed: false }
}

fn hash(s: &str) -> u64 {
    s.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211))
}

fn tracks_for(uri: &str, n: usize) -> Vec<Track> {
    let h = hash(uri);
    (0..n)
        .map(|i| {
            let r = h.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let w = |k: u64| WORDS[((r >> (k * 7)) % WORDS.len() as u64) as usize];
            let a = ARTISTS[((r >> 11) % ARTISTS.len() as u64) as usize];
            let name = if i == 3 {
                "A Remarkably Long Song Title That Will Not Fit On One Line (Extended Version)".to_string()
            } else {
                format!("{} {}", w(1), w(2))
            };
            let album = format!("{} {}", w(3), w(4));
            let album_uri = format!("spotify:album:{}", (r >> 20) % 50);
            let mut artists = vec![(a.0.to_string(), format!("spotify:artist:{}", a.1))];
            if i % 5 == 2 {
                let b = ARTISTS[((r >> 17) % ARTISTS.len() as u64) as usize];
                if b.1 != a.1 {
                    artists.push((b.0.to_string(), format!("spotify:artist:{}", b.1)));
                }
            }
            Track {
                uri: format!("spotify:track:{}{}", h % 10000, i),
                name,
                artists,
                image: Some(format!("sample:{album_uri}")),
                album: (album, album_uri),
                duration_ms: 95_000 + ((r >> 30) % 210_000) as u32,
                explicit: i % 7 == 4,
                playable: i % 23 != 9,
            }
        })
        .collect()
}

fn home() -> Vec<Shelf> {
    vec![
        Shelf {
            title: "Recently played".into(),
            cards: vec![
                liked(),
                pl("dw", "Discover Weekly", "Made for Filip"),
                al("mimi", "Mimi's Delivery Service", "Good Kid"),
                pl("indie", "indie pop rock hanging out tuesday night", "Spotify"),
                ar("goodkid", "Good Kid"),
                al("bmc", "Be More Chill (Original Cast Recording)", "Joe Iconis"),
                pl("dm2", "Daily Mix 2", "The Doozers, maxime. and more"),
                pl("long", "Ödesmättat & stilla – en väldigt lång spellista som inte får plats", "Filip"),
            ],
        },
        Shelf {
            title: "Made for Filip".into(),
            cards: vec![
                pl("dw", "Discover Weekly", "Your weekly mixtape of fresh music"),
                pl("rr", "Release Radar", "Catch all the latest music from artists you follow"),
                pl("dm1", "Daily Mix 1", "Kent, Veronica Maggio and more"),
                pl("dm2", "Daily Mix 2", "The Doozers, maxime. and more"),
                pl("dm3", "Daily Mix 3", "Lindsey Stirling, Sabrina Carpenter"),
                pl("onrepeat", "On Repeat", "Songs you love right now"),
                pl("rewind", "Repeat Rewind", "Past songs you used to play"),
            ],
        },
        Shelf {
            title: "Your top mixes".into(),
            cards: vec![
                pl("mix-indie", "Indie Mix", "Good Kid, Orange Dog Club"),
                pl("mix-chill", "Chill Mix", "maxime., austenyo"),
                pl("mix-2010", "2010s Mix", "Kent, First Aid Kit"),
                pl("mix-theatre", "Musical Theatre Mix", "Joe Iconis and more"),
                pl("mix-swe", "Svensk Mix", "Veronica Maggio, Kent"),
            ],
        },
        Shelf { title: "Your playlists".into(), cards: playlists() },
        Shelf {
            title: "Jump back in".into(),
            cards: vec![
                al("mimi", "Mimi's Delivery Service", "Good Kid"),
                al("garden", "Garden", "austenyo"),
                al("vinter", "Vinterkväll", "Kent"),
                ar("maggio", "Veronica Maggio"),
                ar("fak", "First Aid Kit"),
            ],
        },
    ]
}

fn playlists() -> Vec<Card> {
    vec![
        pl("indie", "indie pop rock hanging out tuesday night", "Filip"),
        pl("simple", "Simple Things", "Filip"),
        pl("burn", "Burn It Up", "Filip"),
        pl("russian", "weird sad russian music", "Filip"),
        pl("long", "Ödesmättat & stilla – en väldigt lång spellista som inte får plats", "Filip"),
        pl("frombad", "From Bad to Worse (And Back Again)", "Filip"),
    ]
}

fn library() -> Vec<Card> {
    let mut v = vec![liked(), card("spotify:folder:mood", Kind::Folder, "Mood", "Folder • 3 playlists")];
    v.extend(playlists());
    v.push(al("mimi", "Mimi's Delivery Service", "Good Kid"));
    v.push(al("bmc", "Be More Chill (Original Cast Recording)", "Joe Iconis"));
    v.push(al("garden", "Garden", "austenyo"));
    v.push(ar("goodkid", "Good Kid"));
    v.push(ar("maggio", "Veronica Maggio"));
    v.push(ar("lindsey", "Lindsey Stirling"));
    v
}

fn page(uri: &str, saved: &HashSet<String>) -> Page {
    let all = library().into_iter().chain(home().into_iter().flat_map(|s| s.cards));
    let c = all.into_iter().find(|c| c.uri == uri).unwrap_or_else(|| {
        let kind = if uri.contains(":album:") { Kind::Album } else if uri.contains(":artist:") { Kind::Artist } else { Kind::Playlist };
        let name = uri.rsplit(':').next().unwrap_or("?");
        card(uri, kind, &format!("{} {}", WORDS[(hash(uri) % 20) as usize], name), "Sample")
    });
    let mut p = Page { uri: c.uri.clone(), kind: c.kind, title: c.title.clone(), image: c.image.clone(), ..Default::default() };
    match c.kind {
        Kind::Liked => {
            p.tracks = tracks_for(uri, 250);
            p.subtitle = "Filip • 250 songs".into();
        }
        Kind::Playlist => {
            p.tracks = tracks_for(uri, 40);
            p.subtitle = format!("{} • 40 songs", c.subtitle);
        }
        Kind::Album => {
            p.tracks = tracks_for(uri, 12);
            p.subtitle = format!("{} • 2024 • 12 songs", c.subtitle);
            p.saved = Some(saved.contains(uri));
        }
        Kind::Artist => {
            p.tracks = tracks_for(uri, 10);
            p.subtitle = "1,204,331 monthly listeners".into();
            p.shelves = vec![
                Shelf {
                    title: "Albums".into(),
                    cards: (0..6).map(|i| al(&format!("{uri}-a{i}"), &format!("{} {}", WORDS[i * 3], WORDS[i + 4]), &format!("{}", 2015 + i))).collect(),
                },
                Shelf {
                    title: "Singles and EPs".into(),
                    cards: (0..5).map(|i| al(&format!("{uri}-s{i}"), WORDS[i + 9], "Single")).collect(),
                },
            ];
        }
        Kind::Folder => {
            p.subtitle = "Folder".into();
            p.items = vec![pl("mood1", "Rainy Day", "Filip"), pl("mood2", "Focus", "Filip"), pl("mood3", "Sunday Morning", "Filip")];
        }
    }
    p
}

fn pool() -> Vec<Track> {
    ["spotify:playlist:indie", "spotify:playlist:dw", "spotify:album:mimi", "spotify:playlist:rr"].iter().flat_map(|u| tracks_for(u, 40)).collect()
}

fn search(q: &str) -> SearchResults {
    let ql = q.to_lowercase();
    let pool = pool();
    let mut tracks: Vec<Track> = pool.iter().filter(|t| t.name.to_lowercase().contains(&ql) || t.artist_names().to_lowercase().contains(&ql)).cloned().collect();
    if tracks.is_empty() {
        tracks = tracks_for(&format!("search:{q}"), 6);
    }
    tracks.truncate(6);
    let lib = library();
    SearchResults {
        query: q.into(),
        tracks,
        // matching artists first, then others, as Spotify's search always shows some
        artists: {
            let mut v: Vec<&(&str, &str)> = ARTISTS.iter().filter(|a| a.0.to_lowercase().contains(&ql)).collect();
            v.extend(ARTISTS.iter().filter(|a| !a.0.to_lowercase().contains(&ql)));
            v.into_iter().take(6).map(|a| ar(a.1, a.0)).collect()
        },
        albums: lib.iter().filter(|c| c.kind == Kind::Album).cloned().collect(),
        playlists: lib.iter().filter(|c| c.kind == Kind::Playlist).cloned().collect(),
    }
}

struct Player {
    s: PlayerState,
    order: Vec<Track>,
    pos: usize,
    saved: HashSet<String>,
}

impl Player {
    fn set_track(&mut self, i: usize) {
        self.pos = i;
        self.s.track = self.order.get(i).cloned();
        self.s.position_ms = 0;
        self.s.at = Some(Instant::now());
        self.s.next = self.order.iter().skip(i + 1).take(30).cloned().collect();
        self.s.liked = self.s.track.as_ref().is_some_and(|t| self.saved.contains(&t.uri));
    }

    fn advance(&mut self, by_hand: bool) {
        if !self.s.queue.is_empty() {
            let t = self.s.queue.remove(0);
            self.s.track = Some(t);
            self.s.position_ms = 0;
            self.s.at = Some(Instant::now());
            return;
        }
        if self.s.repeat == Repeat::Track && !by_hand {
            self.s.position_ms = 0;
            self.s.at = Some(Instant::now());
        } else if self.pos + 1 < self.order.len() {
            self.set_track(self.pos + 1);
        } else if self.s.repeat == Repeat::Context {
            self.set_track(0);
        } else {
            self.s.playing = false;
            self.s.position_ms = self.s.track.as_ref().map(|t| t.duration_ms).unwrap_or(0);
        }
    }

    fn freeze(&mut self) {
        self.s.position_ms = self.s.position_now();
        self.s.at = Some(Instant::now());
    }
}

pub fn start(wake: Wake) -> Backend {
    let (tx, rx_req) = mpsc::channel::<Request>();
    let (tx_ev, rx) = mpsc::channel::<Event>();
    std::thread::Builder::new()
        .name("sample".into())
        .spawn(move || {
            let send = |e: Event| {
                let _ = tx_ev.send(e);
                wake();
            };
            send(Event::SignIn(Some("Filip (sample data)".into())));
            let mut p = Player { s: PlayerState::default(), order: vec![], pos: 0, saved: HashSet::new() };
            loop {
                let req = match rx_req.recv_timeout(Duration::from_millis(250)) {
                    Ok(r) => Some(r),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(_) => return,
                };
                let mut changed = false;
                if let Some(req) = req {
                    // a little delay, as the network would have
                    std::thread::sleep(Duration::from_millis(30));
                    match req {
                        Request::Home => send(Event::Home(home())),
                        Request::Library => send(Event::Library(library())),
                        Request::Page(uri) => send(Event::Page(page(&uri, &p.saved))),
                        Request::Search(q) => send(Event::Search(search(&q))),
                        Request::Play { context, index, track, shuffle, tracks } => {
                            let pg = if context.is_empty() {
                                // songs from search: play those, in that order
                                let pool = pool();
                                let tracks = tracks.iter().filter_map(|u| pool.iter().find(|t| &t.uri == u).cloned()).collect();
                                Page { tracks, ..Default::default() }
                            } else {
                                page(&context, &p.saved)
                            };
                            let index = track.as_ref().and_then(|u| pg.tracks.iter().position(|t| &t.uri == u)).or(index);
                            p.order = pg.tracks.clone();
                            if shuffle {
                                let h = hash(&context);
                                p.order.sort_by_key(|t| hash(&t.uri) ^ h);
                            }
                            p.s.context_uri = context;
                            p.s.context_title = pg.title;
                            p.s.shuffle = shuffle || p.s.shuffle;
                            p.s.playing = true;
                            let i = index.and_then(|i| pg.tracks.get(i)).and_then(|t| p.order.iter().position(|o| o.uri == t.uri)).unwrap_or(0);
                            p.set_track(i);
                            changed = true;
                        }
                        Request::PlayPause if p.s.track.is_some() => {
                            p.freeze();
                            p.s.playing = !p.s.playing;
                            changed = true;
                        }
                        Request::Resume if p.s.track.is_some() => {
                            p.freeze();
                            p.s.playing = true;
                            changed = true;
                        }
                        Request::Pause if p.s.track.is_some() => {
                            p.freeze();
                            p.s.playing = false;
                            changed = true;
                        }
                        Request::Next if p.s.track.is_some() => {
                            p.advance(true);
                            p.s.playing = true;
                            changed = true;
                        }
                        Request::Prev if p.s.track.is_some() => {
                            if p.s.position_now() > 3000 || p.pos == 0 {
                                p.s.position_ms = 0;
                                p.s.at = Some(Instant::now());
                            } else {
                                p.set_track(p.pos - 1);
                            }
                            changed = true;
                        }
                        Request::Seek(ms) => {
                            p.s.position_ms = ms;
                            p.s.at = Some(Instant::now());
                            changed = true;
                        }
                        Request::Shuffle(on) => {
                            p.s.shuffle = on;
                            changed = true;
                        }
                        Request::Repeat(r) => {
                            p.s.repeat = r;
                            changed = true;
                        }
                        Request::Save(uri, on) => {
                            if on { p.saved.insert(uri.clone()) } else { p.saved.remove(&uri) };
                            if p.s.track.as_ref().is_some_and(|t| t.uri == uri) {
                                p.s.liked = on;
                                changed = true;
                            }
                            send(Event::Toast(if on { "Saved to your library".into() } else { "Removed from your library".into() }));
                        }
                        Request::AddToQueue(t) => {
                            p.s.queue.push(t);
                            changed = true;
                            send(Event::Toast("Added to queue".into()));
                        }
                        Request::SkipTo(uri) => {
                            if let Some(i) = p.s.queue.iter().position(|t| t.uri == uri) {
                                p.s.queue.drain(..i);
                                p.advance(true);
                            } else if let Some(i) = p.order.iter().position(|t| t.uri == uri) {
                                p.set_track(i);
                            }
                            p.s.playing = true;
                            changed = true;
                        }
                        Request::PlayNext(t) => {
                            p.s.queue.insert(0, t);
                            changed = true;
                            send(Event::Toast("Plays next".into()));
                        }
                        Request::Lyrics(uri) => send(Event::Lyrics(lyrics(&uri))),
                        _ => {}
                    }
                }
                if p.s.playing && p.s.track.as_ref().is_some_and(|t| p.s.position_now() >= t.duration_ms) {
                    p.advance(false);
                    changed = true;
                }
                if changed {
                    crate::android::now_playing(&p.s);
                    send(Event::Player(p.s.clone()));
                }
            }
        })
        .unwrap();
    Backend { tx, rx }
}
