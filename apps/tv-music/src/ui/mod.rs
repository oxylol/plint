//! The app: a rail (Search, Home, Library) on the left, the screen in the middle, the playing song in a
//! bar at the bottom, Now Playing over everything. The remote moves one focus; OK acts; Back goes back.
pub mod draw;
pub mod feed;
pub mod lyrics;

use crate::backend::{Backend, Event, Request};
use crate::images::{self, Images};
use crate::model::*;
use crate::theme::*;
use draw::*;
use egui::{Align2, Color32, CornerRadius, Painter, Rect, Stroke, StrokeKind, pos2, vec2};
use feed::{Action, Block, Btn, Dir, Feed};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Tab {
    Search,
    Home,
    Library,
}

const TABS: [Tab; 3] = [Tab::Search, Tab::Home, Tab::Library];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Zone {
    Rail,
    Content,
    Bar,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Nav {
    Up,
    Down,
    Left,
    Right,
    Ok,
    Back,
    PlayPause,
    Char(char),
    Del,
}

enum View {
    Page { uri: String, feed: Feed, loaded: bool },
    NowPlaying { row: usize, col: [usize; 3] },
    Queue(Feed),
    Lyrics(lyrics::LyricsView),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Key {
    Ch(char),
    Space,
    Del,
    Clear,
}

const KB: [[char; 6]; 7] = [
    ['a', 'b', 'c', 'd', 'e', 'f'],
    ['g', 'h', 'i', 'j', 'k', 'l'],
    ['m', 'n', 'o', 'p', 'q', 'r'],
    ['s', 't', 'u', 'v', 'w', 'x'],
    ['y', 'z', 'å', 'ä', 'ö', '\''],
    ['1', '2', '3', '4', '5', '6'],
    ['7', '8', '9', '0', '&', '.'],
];
/// The bottom row: (key, first column, columns wide)
const KB_LAST: [(Key, usize, usize); 3] = [(Key::Space, 0, 3), (Key::Del, 3, 2), (Key::Clear, 5, 1)];

fn kb_key(row: usize, col: usize) -> Key {
    if row < KB.len() {
        Key::Ch(KB[row][col])
    } else {
        KB_LAST.iter().find(|k| col >= k.1 && col < k.1 + k.2).map(|k| k.0).unwrap_or(Key::Space)
    }
}

struct Search {
    query: String,
    row: usize,
    col: usize,
    in_results: bool,
    feed: Feed,
    typed_at: Option<Instant>,
    sent: String,
    results: Option<SearchResults>,
}

#[derive(Clone, Debug)]
enum MenuAct {
    PlayNext,
    AddToQueue,
    Album(String, String),
    Artist(String, String),
    Save(bool),
}

struct Menu {
    track: Track,
    items: Vec<(String, MenuAct)>,
    i: usize,
}

/// A test script for the desktop build: keys, waits, screenshots and checks of what has focus.
#[derive(Clone, Debug)]
pub enum Step {
    Key(Nav),
    Wait(u64),
    Shot(String),
    Expect(String),
    Type(String),
}

pub struct Script {
    pub steps: VecDeque<Step>,
    pub results: Arc<Mutex<Vec<String>>>,
    next_at: Instant,
    shooting: Arc<AtomicBool>,
    shot_since: Option<Instant>,
}

impl Script {
    pub fn new(steps: Vec<Step>, results: Arc<Mutex<Vec<String>>>) -> Self {
        Script { steps: steps.into(), results, next_at: Instant::now() + Duration::from_millis(600), shooting: Arc::default(), shot_since: None }
    }
}

pub struct App {
    be: Backend,
    images: Images,
    tab: Tab,
    zone: Zone,
    rail: usize,
    stack: Vec<View>,
    home: Feed,
    home_data: Option<Vec<Shelf>>,
    lib: Feed,
    lib_data: Option<Vec<Card>>,
    lib_filter: usize,
    search: Search,
    pages: HashMap<String, Page>,
    player: PlayerState,
    liked: HashSet<String>,
    menu: Option<Menu>,
    toast: Option<(String, Instant)>,
    signed_in: Option<Option<String>>,
    last_frame: Instant,
    pub script: Option<Script>,
    /// Back pressed on the rail with nothing open: the Android side sends the app to the background.
    pub leave: bool,
    /// Now Playing was opened from the bar: Back returns there.
    np_from_bar: bool,
    /// Lyrics by song uri, asked for when a song starts.
    lyrics: HashMap<String, Lyrics>,
    dt: f32,
    /// The lyrics are still sliding: draw again at once.
    sliding: bool,
}

fn greeting() -> String {
    // local time is not known without a time zone library; Sweden is UTC+1 (+2 in summer)
    let h = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) / 3600 + 1) % 24;
    match h {
        5..=11 => "Good morning",
        12..=17 => "Good afternoon",
        _ => "Good evening",
    }
    .into()
}

impl App {
    pub fn new(be: Backend, images: Images) -> App {
        let _ = be.tx.send(Request::Home);
        let _ = be.tx.send(Request::Library);
        App {
            be,
            images,
            tab: Tab::Home,
            zone: Zone::Content,
            rail: 1,
            stack: vec![],
            home: Feed::new(vec![Block::Greeting(greeting()), Block::Empty("Loading…".into())]),
            home_data: None,
            lib: Feed::new(vec![Block::Empty("Loading…".into())]),
            lib_data: None,
            lib_filter: 0,
            search: Search {
                query: String::new(),
                row: 0,
                col: 0,
                in_results: false,
                feed: Feed::new(vec![Block::Empty("Search for songs, artists, albums and playlists".into())]),
                typed_at: None,
                sent: String::new(),
                results: None,
            },
            pages: HashMap::new(),
            player: PlayerState::default(),
            liked: HashSet::new(),
            menu: None,
            toast: None,
            signed_in: None,
            last_frame: Instant::now(),
            script: None,
            leave: false,
            np_from_bar: false,
            lyrics: HashMap::new(),
            dt: 0.0,
            sliding: false,
        }
    }

    fn send(&self, r: Request) {
        let _ = self.be.tx.send(r);
    }

    fn toast(&mut self, s: impl Into<String>) {
        self.toast = Some((s.into(), Instant::now()));
    }

    // ── data in ──────────────────────────────────────────────
    fn take_events(&mut self) {
        while let Ok(ev) = self.be.rx.try_recv() {
            match ev {
                Event::Home(shelves) => {
                    let mut b = vec![Block::Greeting(greeting())];
                    b.extend(shelves.iter().cloned().map(Block::Shelf));
                    self.home.set(b, self.home_data.is_some());
                    self.home_data = Some(shelves);
                }
                Event::Library(items) => {
                    self.lib_data = Some(items);
                    self.rebuild_lib(true);
                }
                Event::Page(page) => {
                    if page.kind == Kind::Liked {
                        self.liked.extend(page.tracks.iter().map(|t| t.uri.clone()));
                    }
                    let blocks = page_blocks(&page);
                    for v in self.stack.iter_mut() {
                        if let View::Page { uri, feed, loaded, .. } = v {
                            if *uri == page.uri {
                                feed.set(blocks.clone(), *loaded);
                                *loaded = true;
                            }
                        }
                    }
                    self.pages.insert(page.uri.clone(), page);
                }
                Event::Search(r) => {
                    if r.query == self.search.query {
                        let keep = self.search.in_results;
                        self.search.feed.set(search_blocks(&r), keep);
                        if !self.search.feed.can_focus() {
                            self.search.in_results = false;
                        }
                        self.search.results = Some(r);
                    }
                }
                Event::Player(s) => {
                    if let Some(t) = &s.track {
                        if s.liked {
                            self.liked.insert(t.uri.clone());
                        } else {
                            self.liked.remove(&t.uri);
                        }
                    }
                    let new_song = s.track.as_ref().map(|t| &t.uri) != self.player.track.as_ref().map(|t| &t.uri);
                    self.player = s;
                    if new_song {
                        self.ask_lyrics();
                    }
                    for v in self.stack.iter_mut() {
                        if let View::Queue(f) = v {
                            f.set(queue_blocks(&self.player), true);
                        }
                    }
                }
                Event::Lyrics(l) => {
                    self.lyrics.insert(l.track.clone(), l);
                }
                Event::Toast(s) => self.toast(s),
                Event::SignIn(who) => self.signed_in = Some(who),
            }
        }
    }

    /// The playing song's lyrics, unless they are known (a failed lookup is asked again).
    fn ask_lyrics(&self) {
        if let Some(t) = &self.player.track {
            if self.lyrics.get(&t.uri).is_none_or(|l| l.failed) {
                self.send(Request::Lyrics(t.uri.clone()));
            }
        }
    }

    fn rebuild_lib(&mut self, keep: bool) {
        let Some(items) = &self.lib_data else { return };
        let want: &[Kind] = match self.lib_filter {
            0 => &[Kind::Liked, Kind::Folder, Kind::Playlist],
            1 => &[Kind::Album],
            _ => &[Kind::Artist],
        };
        let mut b = vec![Block::Chips { labels: vec!["Playlists", "Albums", "Artists"], selected: self.lib_filter }];
        b.extend(items.iter().filter(|c| want.contains(&c.kind)).cloned().map(Block::Item));
        self.lib.set(b, keep);
    }

    // ── what is on screen ────────────────────────────────────
    fn has_bar(&self) -> bool {
        self.player.track.is_some() && !matches!(self.stack.last(), Some(View::NowPlaying { .. }) | Some(View::Lyrics(_)))
    }

    fn content_rect(&self) -> Rect {
        let bottom = if self.has_bar() { H - 84.0 } else { H };
        Rect::from_min_max(pos2(128.0, 0.0), pos2(W - 48.0, bottom))
    }

    fn results_rect(&self) -> Rect {
        let c = self.content_rect();
        Rect::from_min_max(pos2(560.0, c.top()), c.max)
    }

    /// The feed that is in front, if the screen in front is one.
    fn front_feed(&mut self) -> Option<&mut Feed> {
        match self.stack.last_mut() {
            Some(View::Page { feed, .. }) | Some(View::Queue(feed)) => Some(feed),
            Some(View::NowPlaying { .. }) | Some(View::Lyrics(_)) => None,
            None => match self.tab {
                Tab::Home => Some(&mut self.home),
                Tab::Library => Some(&mut self.lib),
                Tab::Search => self.search.in_results.then_some(&mut self.search.feed),
            },
        }
    }

    // ── the remote ───────────────────────────────────────────
    pub fn handle(&mut self, nav: Nav) {
        if nav == Nav::PlayPause {
            self.send(Request::PlayPause);
            return;
        }
        if self.menu.is_some() {
            self.menu_nav(nav);
            return;
        }
        match self.zone {
            Zone::Rail => match nav {
                Nav::Up | Nav::Down => {
                    let i = if nav == Nav::Up { self.rail.saturating_sub(1) } else { (self.rail + 1).min(2) };
                    if i != self.rail {
                        self.rail = i;
                        self.tab = TABS[i];
                        self.stack.clear();
                    }
                }
                Nav::Right | Nav::Ok => self.enter_content(),
                Nav::Back => {
                    self.leave = true;
                    crate::android::leave();
                }
                _ => {}
            },
            Zone::Bar => match nav {
                Nav::Up => self.enter_content(),
                Nav::Ok => {
                    self.stack.push(View::NowPlaying { row: 1, col: [0, 2, 0] });
                    self.zone = Zone::Content;
                    self.np_from_bar = true;
                }
                Nav::Left => self.zone = Zone::Rail,
                Nav::Back => self.enter_content(),
                _ => {}
            },
            Zone::Content => self.content_nav(nav),
        }
    }

    fn enter_content(&mut self) {
        let can = match (self.stack.last(), self.tab) {
            (Some(_), _) | (None, Tab::Search) => true,
            (None, Tab::Home) => self.home.can_focus(),
            (None, Tab::Library) => self.lib.can_focus(),
        };
        if can {
            self.zone = Zone::Content;
        } else if self.has_bar() {
            self.zone = Zone::Bar;
        }
    }

    fn content_nav(&mut self, nav: Nav) {
        if let Some(View::NowPlaying { .. }) = self.stack.last() {
            return self.np_nav(nav);
        }
        if let Some(View::Lyrics(_)) = self.stack.last() {
            return self.lyrics_nav(nav);
        }
        if self.stack.is_empty() && self.tab == Tab::Search && !self.search.in_results {
            return self.kb_nav(nav);
        }
        let dir = match nav {
            Nav::Up => Some(Dir::Up),
            Nav::Down => Some(Dir::Down),
            Nav::Left => Some(Dir::Left),
            Nav::Right => Some(Dir::Right),
            _ => None,
        };
        let is_lib = self.stack.is_empty() && self.tab == Tab::Library;
        if let Some(d) = dir {
            let res = self.front_feed().map(|f| f.nav(d)).unwrap_or(Err(d));
            match res {
                Ok(()) => {
                    // moving along the filter chips switches the list at once
                    if is_lib && matches!(d, Dir::Left | Dir::Right) {
                        if let Some(Block::Chips { .. }) = self.lib.focused() {
                            self.lib_filter = self.lib.col();
                            self.rebuild_lib(true);
                        }
                    }
                }
                Err(Dir::Left) => {
                    if self.stack.is_empty() && self.tab == Tab::Search {
                        self.search.in_results = false;
                    } else {
                        self.zone = Zone::Rail;
                    }
                }
                Err(Dir::Down) if self.has_bar() => self.zone = Zone::Bar,
                Err(_) => {}
            }
            return;
        }
        match nav {
            Nav::Ok => {
                if let Some(a) = self.front_feed().and_then(|f| f.activate()) {
                    self.act(a);
                }
            }
            Nav::Back => {
                if self.stack.pop().is_none() {
                    if self.tab == Tab::Search && self.search.in_results {
                        self.search.in_results = false;
                    } else {
                        self.zone = Zone::Rail;
                    }
                }
            }
            _ => {}
        }
    }

    fn act(&mut self, a: Action) {
        match a {
            Action::Open(card) => self.open(card),
            Action::Play { context, index, track, shuffle, tracks } => self.send(Request::Play { context, index, track, shuffle, tracks }),
            Action::Menu(t) => self.open_menu(t),
            Action::Save { uri, on } => {
                self.send(Request::Save(uri.clone(), on));
                if let Some(p) = self.pages.get_mut(&uri) {
                    p.saved = Some(on);
                    let blocks = page_blocks(p);
                    if let Some(View::Page { feed, .. }) = self.stack.last_mut() {
                        feed.set(blocks, true);
                    }
                }
            }
            Action::Filter(i) => {
                self.lib_filter = i;
                self.rebuild_lib(true);
            }
            Action::SkipTo(uri) => self.send(Request::SkipTo(uri)),
        }
    }

    fn open(&mut self, card: Card) {
        let feed = match self.pages.get(&card.uri) {
            Some(p) => Feed::new(page_blocks(p)),
            None => Feed::new(vec![
                Block::Header { label: card.kind.label().into(), title: card.title.clone(), subtitle: card.subtitle.clone(), image: card.image.clone(), round: card.kind == Kind::Artist },
                Block::Empty("Loading…".into()),
            ]),
        };
        let loaded = self.pages.contains_key(&card.uri);
        // always ask again: playlists change; the cached copy shows meanwhile
        self.send(Request::Page(card.uri.clone()));
        self.stack.push(View::Page { uri: card.uri.clone(), feed, loaded });
        self.zone = Zone::Content;
    }

    fn open_menu(&mut self, t: Track) {
        let mut items = vec![("Play next".to_string(), MenuAct::PlayNext), ("Add to queue".to_string(), MenuAct::AddToQueue)];
        let liked = self.liked.contains(&t.uri);
        items.push((if liked { "Remove from Liked Songs" } else { "Save to Liked Songs" }.to_string(), MenuAct::Save(!liked)));
        if !t.album.1.is_empty() {
            items.push((format!("Go to album: {}", t.album.0), MenuAct::Album(t.album.1.clone(), t.album.0.clone())));
        }
        for (name, uri) in t.artists.iter().take(3) {
            items.push((format!("Go to artist: {name}"), MenuAct::Artist(uri.clone(), name.clone())));
        }
        self.menu = Some(Menu { track: t, items, i: 0 });
    }

    fn menu_nav(&mut self, nav: Nav) {
        let Some(m) = self.menu.as_mut() else { return };
        match nav {
            Nav::Up => m.i = m.i.saturating_sub(1),
            Nav::Down => m.i = (m.i + 1).min(m.items.len() - 1),
            Nav::Back | Nav::Left => self.menu = None,
            Nav::Ok => {
                let m = self.menu.take().unwrap();
                let t = m.track.clone();
                match m.items[m.i].1.clone() {
                    MenuAct::PlayNext => self.send(Request::PlayNext(t)),
                    MenuAct::AddToQueue => self.send(Request::AddToQueue(t)),
                    MenuAct::Save(on) => {
                        if on { self.liked.insert(t.uri.clone()) } else { self.liked.remove(&t.uri) };
                        self.send(Request::Save(t.uri, on));
                    }
                    MenuAct::Album(uri, name) => self.open(Card { uri, kind: Kind::Album, title: name, subtitle: t.artist_names(), image: t.image.clone() }),
                    MenuAct::Artist(uri, name) => self.open(Card { uri, kind: Kind::Artist, title: name, subtitle: "Artist".into(), image: None }),
                }
            }
            _ => {}
        }
    }

    // Now Playing: row 0 the progress bar, row 1 the controls, row 2 like and queue.
    fn np_nav(&mut self, nav: Nav) {
        let Some(View::NowPlaying { row, col }) = self.stack.last_mut() else { return };
        let widths = [1usize, 5, 3];
        let (r, c) = (*row, col[*row]);
        match nav {
            Nav::Up => *row = r.saturating_sub(1),
            Nav::Down => *row = (r + 1).min(2),
            Nav::Left if r == 0 => {
                let p = self.player.position_now().saturating_sub(10_000);
                self.seek(p);
            }
            Nav::Right if r == 0 => {
                let p = self.player.position_now() + 10_000;
                self.seek(p);
            }
            Nav::Left => col[r] = c.saturating_sub(1),
            Nav::Right => col[r] = (c + 1).min(widths[r] - 1),
            Nav::Back => {
                self.stack.pop();
                if std::mem::take(&mut self.np_from_bar) && self.has_bar() {
                    self.zone = Zone::Bar;
                }
            }
            Nav::Ok => match (r, c) {
                (1, 0) => self.send(Request::Shuffle(!self.player.shuffle)),
                (1, 1) => self.send(Request::Prev),
                (1, 2) => self.send(Request::PlayPause),
                (1, 3) => self.send(Request::Next),
                (1, 4) => self.send(Request::Repeat(self.player.repeat.next())),
                (2, 0) => {
                    if let Some(t) = &self.player.track {
                        self.send(Request::Save(t.uri.clone(), !self.player.liked));
                    }
                }
                (2, 1) => {
                    let mut f = Feed::new(queue_blocks(&self.player));
                    f.skip_mode = true;
                    self.stack.push(View::Queue(f));
                }
                (2, 2) => {
                    self.ask_lyrics();
                    self.stack.push(View::Lyrics(lyrics::LyricsView::new()));
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn lyrics_nav(&mut self, nav: Nav) {
        let pos = lyrics::heard(&self.player);
        let l = self.player.track.as_ref().and_then(|t| self.lyrics.get(&t.uri));
        let Some(View::Lyrics(v)) = self.stack.last_mut() else { return };
        match v.nav(&nav, l, pos) {
            lyrics::Out::Seek(ms) => self.seek(ms),
            lyrics::Out::Close => {
                self.stack.pop();
            }
            lyrics::Out::Nothing => {}
        }
    }

    fn seek(&mut self, ms: u32) {
        let dur = self.player.track.as_ref().map(|t| t.duration_ms).unwrap_or(0);
        let ms = ms.min(dur.saturating_sub(1000));
        self.player.position_ms = ms;
        self.player.at = Some(Instant::now());
        self.send(Request::Seek(ms));
    }

    fn kb_nav(&mut self, nav: Nav) {
        let s = &mut self.search;
        let last = KB.len();
        match nav {
            Nav::Up => s.row = s.row.saturating_sub(1),
            Nav::Down => s.row = (s.row + 1).min(last),
            Nav::Left => {
                if s.row == last {
                    let k = KB_LAST.iter().position(|k| s.col >= k.1 && s.col < k.1 + k.2).unwrap_or(0);
                    if k == 0 {
                        self.zone = Zone::Rail;
                    } else {
                        s.col = KB_LAST[k - 1].1;
                    }
                } else if s.col == 0 {
                    self.zone = Zone::Rail;
                } else {
                    s.col -= 1;
                }
            }
            Nav::Right => {
                let at_end = if s.row == last { s.col >= 5 } else { s.col == 5 };
                if at_end {
                    if s.feed.can_focus() {
                        s.in_results = true;
                    }
                } else if s.row == last {
                    let k = KB_LAST.iter().position(|k| s.col >= k.1 && s.col < k.1 + k.2).unwrap_or(0);
                    s.col = KB_LAST[(k + 1).min(2)].1;
                } else {
                    s.col += 1;
                }
            }
            Nav::Ok => match kb_key(s.row, s.col) {
                Key::Ch(c) => self.type_char(c),
                Key::Space => self.type_char(' '),
                Key::Del => self.type_del(),
                Key::Clear => {
                    s.query.clear();
                    s.typed_at = Some(Instant::now());
                }
            },
            Nav::Char(c) => self.type_char(c),
            Nav::Del => self.type_del(),
            Nav::Back => {
                if self.search.query.is_empty() {
                    self.zone = Zone::Rail;
                } else {
                    self.type_del();
                }
            }
            _ => {}
        }
    }

    fn type_char(&mut self, c: char) {
        if self.search.query.chars().count() < 60 {
            self.search.query.push(c);
            self.search.typed_at = Some(Instant::now());
        }
    }

    fn type_del(&mut self) {
        self.search.query.pop();
        self.search.typed_at = Some(Instant::now());
    }

    /// Ask for results once typing has paused.
    fn search_tick(&mut self) {
        let s = &mut self.search;
        if s.typed_at.is_some_and(|t| t.elapsed() > Duration::from_millis(350)) {
            s.typed_at = None;
            if s.query != s.sent {
                s.sent = s.query.clone();
                if s.query.trim().is_empty() {
                    s.results = None;
                    s.in_results = false;
                    s.feed.set(vec![Block::Empty("Search for songs, artists, albums and playlists".into())], false);
                } else {
                    s.feed.set(vec![Block::Empty("Searching…".into())], false);
                    s.in_results = false;
                    let _ = self.be.tx.send(Request::Search(s.query.clone()));
                }
            }
        }
    }

    /// In words: what is on screen and what has focus (tests check this).
    pub fn describe(&self) -> String {
        let view = match self.stack.last() {
            Some(View::Page { uri, .. }) => format!("page {uri}"),
            Some(View::NowPlaying { .. }) => "nowplaying".into(),
            Some(View::Queue(_)) => "queue".into(),
            Some(View::Lyrics(_)) => "lyrics".into(),
            None => format!("{:?}", self.tab).to_lowercase(),
        };
        let focus = if let Some(m) = &self.menu {
            format!("menu '{}'", m.items[m.i].0)
        } else {
            match self.zone {
                Zone::Rail => format!("rail {:?}", TABS[self.rail]),
                Zone::Bar => "bar".into(),
                Zone::Content => match self.stack.last() {
                    Some(View::NowPlaying { row, col }) => format!("np row {row} col {}", col[*row]),
                    Some(View::Lyrics(v)) => {
                        let pos = lyrics::heard(&self.player);
                        match self.player.track.as_ref().and_then(|t| self.lyrics.get(&t.uri)) {
                            None => "loading".into(),
                            Some(l) if l.lines.is_empty() => "no lyrics".into(),
                            Some(l) => match v.focus(l, pos) {
                                Some(i) => format!("{} {} '{}'", if v.cursor.is_some() { "cursor" } else { "line" }, i + 1, l.lines[i].1),
                                None => if l.synced { "before the first line".into() } else { "unsynced".into() },
                            },
                        }
                    }
                    Some(View::Page { feed, .. }) | Some(View::Queue(feed)) => feed.describe(),
                    None => match self.tab {
                        Tab::Home => self.home.describe(),
                        Tab::Library => self.lib.describe(),
                        Tab::Search if self.search.in_results => self.search.feed.describe(),
                        Tab::Search => format!("key {:?} query '{}'", kb_key(self.search.row, self.search.col), self.search.query),
                    },
                },
            }
        };
        let playing = match &self.player.track {
            Some(t) => format!(" | {} '{}'", if self.player.playing { "playing" } else { "paused" }, t.name),
            None => String::new(),
        };
        format!("{view} | {focus}{playing}")
    }

    // ── drawing ──────────────────────────────────────────────
    fn draw(&mut self, p: &Painter) {
        p.rect_filled(Rect::from_min_size(pos2(0.0, 0.0), vec2(W, H)), CornerRadius::ZERO, BG);
        if let Some(View::NowPlaying { row, col }) = self.stack.last() {
            let (row, col) = (*row, *col);
            self.draw_np(p, row, col[row]);
            return self.draw_overlays(p);
        }
        if let Some(View::Lyrics(v)) = self.stack.last_mut() {
            let l = self.player.track.as_ref().and_then(|t| self.lyrics.get(&t.uri));
            self.sliding = v.draw(p, &mut self.images, &self.player, l, self.dt);
            return self.draw_overlays(p);
        }
        let content = self.content_rect();
        let active = self.zone == Zone::Content && self.menu.is_none();
        let player = self.player.clone();
        match self.stack.last() {
            Some(View::Page { feed, .. }) | Some(View::Queue(feed)) => feed.draw(p, &mut self.images, content, active, &player),
            Some(View::NowPlaying { .. }) | Some(View::Lyrics(_)) => {}
            None => match self.tab {
                Tab::Home => self.home.draw(p, &mut self.images, content, active, &player),
                Tab::Library => {
                    text(p, pos2(content.left(), 28.0), Align2::LEFT_TOP, "Your Library", bold(34.0), TEXT, 600.0);
                    let r = Rect::from_min_max(pos2(content.left(), 84.0), content.max);
                    self.lib.draw(p, &mut self.images, r, active, &player)
                }
                Tab::Search => self.draw_search(p, active),
            },
        }
        if self.has_bar() {
            self.draw_bar(p);
        }
        self.draw_rail(p);
        if let Some(View::Queue(_)) = self.stack.last() {
            // the queue has its own title strip
        }
        self.draw_overlays(p);
    }

    fn draw_overlays(&mut self, p: &Painter) {
        if let Some(m) = &self.menu {
            p.rect_filled(Rect::from_min_size(pos2(0.0, 0.0), vec2(W, H)), CornerRadius::ZERO, Color32::from_black_alpha(170));
            let h = 120.0 + m.items.len() as f32 * 56.0;
            let r = Rect::from_center_size(pos2(W / 2.0, H / 2.0), vec2(520.0, h));
            p.rect_filled(r, CornerRadius::same(10), ELEVATED);
            cover(p, &mut self.images, m.track.image.as_deref(), Rect::from_min_size(r.min + vec2(24.0, 24.0), vec2(64.0, 64.0)), false, images::SMALL);
            text(p, r.min + vec2(104.0, 30.0), Align2::LEFT_TOP, &m.track.name, bold(20.0), TEXT, 390.0);
            text(p, r.min + vec2(104.0, 60.0), Align2::LEFT_TOP, &m.track.artist_names(), font(16.0), SUB, 390.0);
            for (i, (label, _)) in m.items.iter().enumerate() {
                let row = Rect::from_min_size(r.min + vec2(12.0, 108.0 + i as f32 * 56.0), vec2(496.0, 50.0));
                if i == m.i {
                    p.rect_filled(row, CornerRadius::same(6), TEXT);
                }
                text(p, row.left_center() + vec2(18.0, 0.0), Align2::LEFT_CENTER, label, font(18.0), if i == m.i { BLACK } else { TEXT }, 460.0);
            }
        }
        if let Some((s, at)) = &self.toast {
            if at.elapsed() < Duration::from_millis(2500) {
                let np = matches!(self.stack.last(), Some(View::NowPlaying { .. }) | Some(View::Lyrics(_)));
                let y = if np { 50.0 } else if self.has_bar() { H - 120.0 } else { H - 60.0 };
                let tw = p.layout_no_wrap(s.clone(), font(17.0), BLACK).size().x;
                let r = Rect::from_center_size(pos2(W / 2.0, y), vec2(tw + 48.0, 44.0));
                p.rect_filled(r, CornerRadius::same(22), TEXT);
                p.text(r.center(), Align2::CENTER_CENTER, s, font(17.0), BLACK);
            } else {
                self.toast = None;
            }
        }
        if let Some(None) = self.signed_in {
            let r = Rect::from_center_size(pos2(W / 2.0, H / 2.0), vec2(640.0, 200.0));
            p.rect_filled(r, CornerRadius::same(10), ELEVATED);
            text(p, r.center_top() + vec2(0.0, 48.0), Align2::CENTER_TOP, "Not signed in to Spotify", bold(26.0), TEXT, 600.0);
            text(p, r.center_top() + vec2(0.0, 96.0), Align2::CENTER_TOP, "The sign-in is done once from Plint (apps/tv-music/README.md).", font(18.0), SUB, 600.0);
        }
    }

    fn draw_rail(&self, p: &Painter) {
        let open = self.zone == Zone::Rail && self.menu.is_none();
        if open {
            p.rect_filled(Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, H)), CornerRadius::ZERO, Color32::from_black_alpha(245));
            hgradient(p, Rect::from_min_size(pos2(300.0, 0.0), vec2(260.0, H)), Color32::from_black_alpha(245), Color32::from_black_alpha(0));
        } else {
            p.rect_filled(Rect::from_min_size(pos2(0.0, 0.0), vec2(96.0, H)), CornerRadius::ZERO, BG);
        }
        let icons = [(Icon::Search, "Search"), (Icon::Home, "Home"), (Icon::Library, "Your Library")];
        for (i, (ic, label)) in icons.iter().enumerate() {
            let y = 250.0 + i as f32 * 72.0;
            let current = TABS[i] == self.tab;
            let focused = open && i == self.rail;
            if focused {
                let r = Rect::from_min_size(pos2(18.0, y - 26.0), vec2(250.0, 52.0));
                p.rect_filled(r, CornerRadius::same(26), TEXT);
            }
            let col = if focused { BLACK } else if current { TEXT } else { DIM };
            icon(p, *ic, pos2(48.0, y), 30.0, col);
            if open {
                text(p, pos2(82.0, y), Align2::LEFT_CENTER, label, if focused || current { bold(20.0) } else { font(20.0) }, col, 180.0);
            } else if current {
                p.circle_filled(pos2(48.0, y + 24.0), 2.5, GREEN);
            }
        }
    }

    fn draw_bar(&mut self, p: &Painter) {
        let Some(t) = self.player.track.clone() else { return };
        let r = Rect::from_min_max(pos2(96.0, H - 84.0), pos2(W, H));
        let focused = self.zone == Zone::Bar && self.menu.is_none();
        p.rect_filled(r, CornerRadius::ZERO, if focused { ELEVATED } else { SURFACE });
        let frac = self.player.position_now() as f32 / t.duration_ms.max(1) as f32;
        p.rect_filled(Rect::from_min_size(r.min, vec2(r.width(), 3.0)), CornerRadius::ZERO, Color32::from_gray(0x4d));
        p.rect_filled(Rect::from_min_size(r.min, vec2(r.width() * frac, 3.0)), CornerRadius::ZERO, if focused { GREEN } else { TEXT });
        cover(p, &mut self.images, t.image.as_deref(), Rect::from_min_size(pos2(128.0, r.top() + 14.0), vec2(56.0, 56.0)), false, images::SMALL);
        text(p, pos2(200.0, r.top() + 20.0), Align2::LEFT_TOP, &t.name, bold(18.0), TEXT, 700.0);
        text(p, pos2(200.0, r.top() + 46.0), Align2::LEFT_TOP, &t.artist_names(), font(15.0), SUB, 700.0);
        icon(p, if self.player.playing { Icon::Pause } else { Icon::Play }, pos2(W - 80.0, r.center().y + 2.0), 30.0, TEXT);
        if focused {
            text(p, pos2(W - 120.0, r.center().y + 2.0), Align2::RIGHT_CENTER, "OK: Now Playing", font(15.0), SUB, 300.0);
            p.rect_stroke(r.shrink(2.0), CornerRadius::ZERO, Stroke::new(2.0, TEXT), StrokeKind::Inside);
        }
    }

    fn draw_search(&mut self, p: &Painter, active: bool) {
        let c = self.content_rect();
        text(p, pos2(c.left(), 28.0), Align2::LEFT_TOP, "Search", bold(34.0), TEXT, 400.0);
        let s = &self.search;
        let qr = Rect::from_min_size(pos2(c.left(), 86.0), vec2(384.0, 52.0));
        p.rect_filled(qr, CornerRadius::same(26), TEXT);
        icon(p, Icon::Search, qr.left_center() + vec2(28.0, 0.0), 24.0, BLACK);
        if s.query.is_empty() {
            text(p, qr.left_center() + vec2(52.0, 0.0), Align2::LEFT_CENTER, "What do you want to listen to?", font(17.0), DIM, 320.0);
        } else {
            let tr = text(p, qr.left_center() + vec2(52.0, 0.0), Align2::LEFT_CENTER, &s.query, font(19.0), BLACK, 316.0);
            if active && !s.in_results {
                p.rect_filled(Rect::from_min_size(pos2(tr.right() + 2.0, qr.center().y - 12.0), vec2(2.0, 24.0)), CornerRadius::ZERO, BLACK);
            }
        }
        let kx = c.left();
        let ky = 160.0;
        let (kw, kh, gap) = (58.0, 50.0, 7.0);
        let kb_focus = active && !s.in_results;
        for row in 0..=KB.len() {
            if row < KB.len() {
                for col in 0..6 {
                    let r = Rect::from_min_size(pos2(kx + col as f32 * (kw + gap), ky + row as f32 * (kh + gap)), vec2(kw, kh));
                    let f = kb_focus && s.row == row && s.col == col;
                    p.rect_filled(r, CornerRadius::same(6), if f { TEXT } else { ELEVATED });
                    p.text(r.center(), Align2::CENTER_CENTER, KB[row][col], font(22.0), if f { BLACK } else { TEXT });
                }
            } else {
                for (k, start, span) in KB_LAST {
                    let r = Rect::from_min_size(
                        pos2(kx + start as f32 * (kw + gap), ky + row as f32 * (kh + gap)),
                        vec2(span as f32 * (kw + gap) - gap, kh),
                    );
                    let f = kb_focus && s.row == row && s.col >= start && s.col < start + span;
                    p.rect_filled(r, CornerRadius::same(6), if f { TEXT } else { ELEVATED });
                    let col = if f { BLACK } else { TEXT };
                    match k {
                        Key::Space => {
                            p.text(r.center(), Align2::CENTER_CENTER, "space", font(18.0), col);
                        }
                        Key::Del => icon(p, Icon::Backspace, r.center(), 30.0, col),
                        _ => {
                            p.text(r.center(), Align2::CENTER_CENTER, "clear", font(16.0), col);
                        }
                    }
                }
            }
        }
        let rr = self.results_rect();
        let player = self.player.clone();
        let in_results = self.search.in_results;
        self.search.feed.draw(p, &mut self.images, Rect::from_min_max(pos2(rr.left(), 20.0), rr.max), active && in_results, &player);
    }

    fn draw_np(&mut self, p: &Painter, row: usize, col: usize) {
        let Some(t) = self.player.track.clone() else {
            text(p, pos2(W / 2.0, H / 2.0), Align2::CENTER_CENTER, "Nothing playing", font(24.0), SUB, 600.0);
            return;
        };
        let tint = t.image.as_deref().and_then(|u| self.images.tint(u, images::LARGE)).unwrap_or(ELEVATED);
        gradient(p, Rect::from_min_size(pos2(0.0, 0.0), vec2(W, H)), tint, BG);
        let cr = Rect::from_min_size(pos2(100.0, 120.0), vec2(420.0, 420.0));
        cover(p, &mut self.images, t.image.as_deref(), cr, false, images::LARGE);
        let x = 580.0;
        let w = W - x - 90.0;
        if !self.player.context_title.is_empty() {
            text(p, pos2(x, 128.0), Align2::LEFT_TOP, "PLAYING FROM", bold(13.0), SUB, w);
            text(p, pos2(x, 150.0), Align2::LEFT_TOP, &self.player.context_title, font(18.0), TEXT, w);
        }
        let tr = text_rows(p, pos2(x, 250.0), Align2::LEFT_TOP, &t.name, bold(if t.name.len() > 30 { 34.0 } else { 46.0 }), TEXT, w, 2);
        text(p, pos2(x, tr.bottom() + 10.0), Align2::LEFT_TOP, &t.artist_names(), font(24.0), SUB, w);
        // progress
        let py = 452.0;
        let pos = self.player.position_now();
        let frac = pos as f32 / t.duration_ms.max(1) as f32;
        let bar = Rect::from_min_size(pos2(x, py), vec2(w, 5.0));
        p.rect_filled(bar, CornerRadius::same(2), Color32::from_white_alpha(70));
        p.rect_filled(Rect::from_min_size(bar.min, vec2(w * frac, 5.0)), CornerRadius::same(2), if row == 0 { GREEN } else { TEXT });
        if row == 0 {
            p.circle_filled(pos2(x + w * frac, py + 2.5), 9.0, TEXT);
            // the arrows drawn, not typed: Figtree has no ◀ ▶
            let hx = x + w / 2.0;
            let (ay, l, r) = (py + 35.0, hx - 40.0, hx - 22.0);
            tri(p, [pos2(l + 4.0, ay + 5.0), pos2(l + 4.0, ay - 5.0), pos2(l - 5.0, ay)], SUB);
            tri(p, [pos2(r - 4.0, ay - 5.0), pos2(r - 4.0, ay + 5.0), pos2(r + 5.0, ay)], SUB);
            text(p, pos2(hx - 8.0, py + 26.0), Align2::LEFT_TOP, "10 s", font(14.0), SUB, 100.0);
        }
        text(p, pos2(x, py + 18.0), Align2::LEFT_TOP, &fmt_ms(pos), font(15.0), SUB, 100.0);
        text(p, pos2(x + w, py + 18.0), Align2::RIGHT_TOP, &fmt_ms(t.duration_ms), font(15.0), SUB, 100.0);
        // controls
        let cy = 560.0;
        let f = |r: usize, c: usize| row == r && col == c;
        let rep = match self.player.repeat {
            Repeat::Track => Icon::RepeatOne,
            _ => Icon::Repeat,
        };
        // centred under the progress bar; like and queue stay on the left, under the title
        let mid = x + w / 2.0;
        let xs = [mid - 196.0, mid - 100.0, mid, mid + 100.0, mid + 196.0];
        round_button(p, pos2(xs[0], cy), 26.0, Icon::Shuffle, f(1, 0), false, self.player.shuffle);
        round_button(p, pos2(xs[1], cy), 28.0, Icon::Prev, f(1, 1), false, false);
        p.circle_filled(pos2(xs[2], cy), 38.0, TEXT);
        icon(p, if self.player.playing { Icon::Pause } else { Icon::Play }, pos2(xs[2], cy), 36.0, BLACK);
        if f(1, 2) {
            p.circle_stroke(pos2(xs[2], cy), 44.0, Stroke::new(3.0, TEXT));
        }
        round_button(p, pos2(xs[3], cy), 28.0, Icon::Next, f(1, 3), false, false);
        round_button(p, pos2(xs[4], cy), 26.0, rep, f(1, 4), false, self.player.repeat != Repeat::Off);
        let ey = 650.0;
        let es = [x + 20.0, x + 110.0];
        round_button(p, pos2(es[0], ey), 24.0, if self.player.liked { Icon::HeartFilled } else { Icon::Heart }, f(2, 0), false, self.player.liked);
        if self.player.liked && !f(2, 0) {
            icon(p, Icon::HeartFilled, pos2(es[0], ey), 24.0, GREEN);
        }
        round_button(p, pos2(es[1], ey), 24.0, Icon::Queue, f(2, 1), false, false);
        // lyrics: a word on a pill, dim when the song is known to have none
        let lyr = self.lyrics.get(&t.uri);
        let none = lyr.is_some_and(|l| l.lines.is_empty() && !l.failed);
        let pill = Rect::from_center_size(pos2(x + 216.0, ey), vec2(92.0, 40.0));
        if f(2, 2) {
            p.rect_filled(pill, CornerRadius::same(20), TEXT);
        } else {
            p.rect_stroke(pill, CornerRadius::same(20), Stroke::new(1.5, if none { DIM } else { SUB }), StrokeKind::Inside);
        }
        p.text(pill.center(), Align2::CENTER_CENTER, "Lyrics", bold(16.0), if f(2, 2) { BLACK } else if none { DIM } else { TEXT });
        let label = match (row, col) {
            (2, 0) => if self.player.liked { "Remove from Liked Songs" } else { "Save to Liked Songs" },
            (2, 1) => "Queue",
            (2, 2) if none => "No lyrics for this song",
            (2, 2) if lyr.is_some_and(|l| !l.synced && !l.lines.is_empty()) => "Lyrics (not synced)",
            _ => "",
        };
        text(p, pos2(pill.right() + 20.0, ey), Align2::LEFT_CENTER, label, font(16.0), SUB, 300.0);
    }

    /// Script steps for the desktop tests.
    fn run_script(&mut self, ctx: &egui::Context) {
        let Some(sc) = self.script.as_mut() else { return };
        if sc.shooting.load(Ordering::SeqCst) {
            return;
        }
        if Instant::now() < sc.next_at {
            return;
        }
        let Some(step) = sc.steps.pop_front() else {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        };
        let mut next = Duration::from_millis(160);
        match step {
            Step::Key(n) => {
                let _ = self.script.as_mut();
                self.handle(n);
            }
            Step::Type(s) => {
                for c in s.chars() {
                    self.handle(Nav::Char(c));
                }
            }
            Step::Wait(ms) => next = Duration::from_millis(ms),
            Step::Expect(want) => {
                let got = self.describe();
                let line = if got.contains(&want) { format!("PASS {want}") } else { format!("FAIL {want}\n     got: {got}") };
                self.script.as_ref().unwrap().results.lock().unwrap().push(line);
            }
            Step::Shot(path) => {
                // wait for covers first (up to 3 s)
                let sc = self.script.as_mut().unwrap();
                let since = *sc.shot_since.get_or_insert_with(Instant::now);
                if self.images.pending() > 0 && since.elapsed() < Duration::from_secs(3) {
                    sc.steps.push_front(Step::Shot(path));
                    sc.next_at = Instant::now() + Duration::from_millis(100);
                    return;
                }
                sc.shot_since = None;
                sc.shooting.store(true, Ordering::SeqCst);
                let (flag, results) = (sc.shooting.clone(), sc.results.clone());
                ctx.request_screenshot(move |img| {
                    let (w, h) = (img.resolution()[0] as u32, img.resolution()[1] as u32);
                    let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
                    let ok = image::RgbaImage::from_raw(w, h, rgba).map(|i| i.save(&path).is_ok()).unwrap_or(false);
                    results.lock().unwrap().push(format!("{} {path} ({w}x{h})", if ok { "SHOT" } else { "FAIL shot" }));
                    flag.store(false, Ordering::SeqCst);
                });
            }
        }
        if let Some(sc) = self.script.as_mut() {
            sc.next_at = Instant::now() + next;
        }
    }

    /// Keys from egui: arrows, OK (Enter), Back (Escape, Backspace, the remote's Back), play/pause.
    fn read_keys(&mut self, ctx: &egui::Context) {
        let events = ctx.input(|i| i.events.clone());
        let typing = self.stack.is_empty() && self.tab == Tab::Search && self.zone == Zone::Content && !self.search.in_results && self.menu.is_none();
        for e in events {
            match e {
                egui::Event::Key { key, pressed: true, .. } => {
                    use egui::Key as K;
                    let nav = match key {
                        K::ArrowUp => Some(Nav::Up),
                        K::ArrowDown => Some(Nav::Down),
                        K::ArrowLeft => Some(Nav::Left),
                        K::ArrowRight => Some(Nav::Right),
                        K::Enter => Some(Nav::Ok),
                        K::Backspace if typing => Some(Nav::Del),
                        K::Escape | K::Backspace | K::BrowserBack => Some(Nav::Back),
                        K::MediaPlayPause => Some(Nav::PlayPause),
                        _ => None,
                    };
                    if let Some(n) = nav {
                        self.handle(n);
                        // on the stick the log says where the focus went, so it can be driven without screenshots
                        #[cfg(target_os = "android")]
                        log::info!("focus: {}", self.describe());
                    }
                }
                egui::Event::Text(t) if typing => {
                    for c in t.chars() {
                        self.handle(Nav::Char(c.to_lowercase().next().unwrap_or(c)));
                    }
                }
                _ => {}
            }
        }
    }

    /// One frame: events in, keys, script, animation, paint.
    pub fn frame(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        // lay out at 1280 x 720 whatever the screen's pixels
        let px_w = ctx.content_rect().width() * ctx.pixels_per_point();
        let want = (px_w / W).max(0.25);
        if (ctx.pixels_per_point() - want).abs() > 0.01 {
            ctx.set_pixels_per_point(want);
        }
        self.images.begin_frame(&ctx);
        self.take_events();
        self.read_keys(&ctx);
        self.run_script(&ctx);
        self.search_tick();
        let dt = self.last_frame.elapsed().as_secs_f32().min(0.1);
        self.last_frame = Instant::now();
        self.dt = dt;
        let content = self.content_rect();
        let lib_rect = Rect::from_min_max(pos2(content.left(), 84.0), content.max);
        let rr = Rect::from_min_max(pos2(self.results_rect().left(), 20.0), self.results_rect().max);
        let mut moving = false;
        match self.stack.last_mut() {
            Some(View::Page { feed, .. }) | Some(View::Queue(feed)) => moving |= feed.animate(content, dt),
            _ => {}
        }
        if self.stack.is_empty() {
            moving |= match self.tab {
                Tab::Home => self.home.animate(content, dt),
                Tab::Library => self.lib.animate(lib_rect, dt),
                Tab::Search => self.search.feed.animate(rr, dt),
            };
        }
        let painter = ui.painter().clone();
        self.draw(&painter);
        // lyrics: draw again when the next line starts
        let next_line = match (self.stack.last(), &self.player.track) {
            (Some(View::Lyrics(_)), Some(t)) if self.player.playing => {
                self.lyrics.get(&t.uri).and_then(|l| lyrics::LyricsView::next_change(l, lyrics::heard(&self.player)))
            }
            _ => None,
        };
        if moving || self.sliding || self.script.is_some() || self.images.pending() > 0 {
            ctx.request_repaint();
        } else if let Some(ms) = next_line {
            ctx.request_repaint_after(Duration::from_millis(ms.clamp(16, 500) as u64));
        } else if self.player.playing || self.toast.is_some() || self.search.typed_at.is_some() {
            ctx.request_repaint_after(Duration::from_millis(if self.search.typed_at.is_some() { 100 } else { 500 }));
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.frame(ui);
    }
}

pub fn page_blocks(p: &Page) -> Vec<Block> {
    let mut b = vec![Block::Header { label: p.kind.label().into(), title: p.title.clone(), subtitle: p.subtitle.clone(), image: p.image.clone(), round: p.kind == Kind::Artist }];
    if !p.tracks.is_empty() {
        let mut btns = vec![Btn::Play, Btn::Shuffle];
        if p.saved.is_some() {
            btns.push(Btn::Save);
        }
        b.push(Block::Buttons { context: p.uri.clone(), btns, saved: p.saved.unwrap_or(false) });
    }
    if p.kind == Kind::Artist && !p.tracks.is_empty() {
        b.push(Block::Title("Popular".into()));
    }
    let thumb = p.kind != Kind::Album;
    for (i, t) in p.tracks.iter().enumerate() {
        b.push(Block::Track { t: t.clone(), n: i + 1, context: Some(p.uri.clone()), index: Some(i), thumb });
    }
    b.extend(p.items.iter().cloned().map(Block::Item));
    b.extend(p.shelves.iter().filter(|s| !s.cards.is_empty()).cloned().map(Block::Shelf));
    if p.tracks.is_empty() && p.items.is_empty() && p.shelves.iter().all(|s| s.cards.is_empty()) {
        b.push(Block::Empty("Nothing here".into()));
    }
    b
}

fn search_blocks(r: &SearchResults) -> Vec<Block> {
    let mut b = vec![];
    if !r.tracks.is_empty() {
        b.push(Block::Title("Songs".into()));
        for (i, t) in r.tracks.iter().enumerate() {
            b.push(Block::Track { t: t.clone(), n: i + 1, context: None, index: None, thumb: true });
        }
    }
    for (title, cards) in [("Artists", &r.artists), ("Albums", &r.albums), ("Playlists", &r.playlists)] {
        if !cards.is_empty() {
            b.push(Block::Shelf(Shelf { title: title.into(), cards: cards.clone() }));
        }
    }
    if b.is_empty() {
        b.push(Block::Empty(format!("Nothing found for “{}”", r.query)));
    }
    b
}

fn queue_blocks(s: &PlayerState) -> Vec<Block> {
    let mut b = vec![Block::Greeting("Queue".into())];
    if let Some(t) = &s.track {
        b.push(Block::Title("Now playing".into()));
        b.push(Block::Track { t: t.clone(), n: 1, context: None, index: None, thumb: true });
    }
    if !s.queue.is_empty() {
        b.push(Block::Title("Next in queue".into()));
        for (i, t) in s.queue.iter().enumerate() {
            b.push(Block::Track { t: t.clone(), n: i + 1, context: None, index: None, thumb: true });
        }
    }
    if !s.next.is_empty() {
        // the Spotify backend cannot tell hand-queued songs from the playlist's, so it lists them together
        b.push(Block::Title(if s.queue.is_empty() || s.context_title.is_empty() { "Next up".into() } else { format!("Next from: {}", s.context_title) }));
        for (i, t) in s.next.iter().enumerate() {
            b.push(Block::Track { t: t.clone(), n: i + 1, context: None, index: None, thumb: true });
        }
    }
    b
}
