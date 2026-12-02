//! What the screens show. The sample backend and the Spotify backend both fill these.
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Kind {
    #[default]
    Playlist,
    Album,
    Artist,
    Liked,
    Folder,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Playlist | Kind::Liked => "Playlist",
            Kind::Album => "Album",
            Kind::Artist => "Artist",
            Kind::Folder => "Folder",
        }
    }
}

/// A tile: a playlist, album, artist or folder, with its cover.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Card {
    pub uri: String,
    pub kind: Kind,
    pub title: String,
    pub subtitle: String,
    pub image: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Shelf {
    pub title: String,
    pub cards: Vec<Card>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub uri: String,
    pub name: String,
    /// (name, uri)
    pub artists: Vec<(String, String)>,
    /// (name, uri)
    pub album: (String, String),
    pub image: Option<String>,
    pub duration_ms: u32,
    pub explicit: bool,
    pub playable: bool,
}

impl Track {
    pub fn artist_names(&self) -> String {
        self.artists.iter().map(|a| a.0.as_str()).collect::<Vec<_>>().join(", ")
    }
}

/// A playlist, album, artist or folder opened on its own page.
#[derive(Clone, Debug, Default)]
pub struct Page {
    pub uri: String,
    pub kind: Kind,
    pub title: String,
    pub subtitle: String,
    pub image: Option<String>,
    pub tracks: Vec<Track>,
    /// An artist's releases, or the playlists in a folder.
    pub shelves: Vec<Shelf>,
    /// Folder contents shown as a list.
    pub items: Vec<Card>,
    /// Saved to the library (albums), followed (playlists); None where it does not apply.
    pub saved: Option<bool>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchResults {
    pub query: String,
    pub tracks: Vec<Track>,
    pub artists: Vec<Card>,
    pub albums: Vec<Card>,
    pub playlists: Vec<Card>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Repeat {
    #[default]
    Off,
    Context,
    Track,
}

impl Repeat {
    pub fn next(self) -> Repeat {
        match self {
            Repeat::Off => Repeat::Context,
            Repeat::Context => Repeat::Track,
            Repeat::Track => Repeat::Off,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PlayerState {
    pub track: Option<Track>,
    pub playing: bool,
    /// Position when `at` was taken.
    pub position_ms: u32,
    pub at: Option<Instant>,
    pub shuffle: bool,
    pub repeat: Repeat,
    pub liked: bool,
    pub context_uri: String,
    pub context_title: String,
    /// Added by hand with Play next / Add to queue.
    pub queue: Vec<Track>,
    /// What follows from the playlist or album.
    pub next: Vec<Track>,
}

impl PlayerState {
    pub fn position_now(&self) -> u32 {
        let dur = self.track.as_ref().map(|t| t.duration_ms).unwrap_or(0);
        let mut p = self.position_ms;
        if self.playing {
            if let Some(at) = self.at {
                p = p.saturating_add(at.elapsed().as_millis() as u32);
            }
        }
        p.min(dur)
    }
}

/// A song's lyrics: each line with the time it starts (synced), or the lines alone.
#[derive(Clone, Debug, Default)]
pub struct Lyrics {
    pub track: String,
    pub synced: bool,
    /// (start ms, words). Empty: the song has no lyrics.
    pub lines: Vec<(u32, String)>,
    /// "Musixmatch"
    pub provider: String,
    /// The lookup failed (network); ask again next time rather than remember "none".
    pub failed: bool,
}

impl Lyrics {
    /// The line being sung at `ms` (a tenth of a second early, as the picture reaches the TV late).
    pub fn current(&self, ms: u32) -> Option<usize> {
        if !self.synced {
            return None;
        }
        let at = ms + 100;
        let n = self.lines.partition_point(|l| l.0 <= at);
        n.checked_sub(1)
    }
}

pub fn fmt_ms(ms: u32) -> String {
    let s = ms / 1000;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}
