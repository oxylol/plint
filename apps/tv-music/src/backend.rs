//! The screens talk to a backend over two channels: requests out, events back. The backend runs on its
//! own threads and wakes the screen when something arrives, so the screen never waits on the network.
use crate::model::*;
use std::sync::mpsc::{Receiver, Sender};

#[derive(Clone, Debug)]
pub enum Request {
    Home,
    Library,
    Page(String),
    Search(String),
    /// Play a playlist, album or artist from a track (by index in what the page shows), or from the start.
    Play { context: String, index: Option<usize>, shuffle: bool },
    PlayPause,
    Next,
    Prev,
    Seek(u32),
    Shuffle(bool),
    Repeat(Repeat),
    /// Save to or remove from Liked Songs (tracks) or the library (albums).
    Save(String, bool),
    AddToQueue(Track),
    PlayNext(Track),
    /// Jump to a song further down the queue.
    SkipTo(String),
}

#[derive(Clone, Debug)]
pub enum Event {
    Home(Vec<Shelf>),
    Library(Vec<Card>),
    Page(Page),
    Search(SearchResults),
    Player(PlayerState),
    /// Something to show for a few seconds ("Added to queue", or an error).
    Toast(String),
    /// Not signed in (or signed in: None).
    SignIn(Option<String>),
}

pub struct Backend {
    pub tx: Sender<Request>,
    pub rx: Receiver<Event>,
}

/// Called by a backend thread after sending an event, so the screen draws it.
pub type Wake = std::sync::Arc<dyn Fn() + Send + Sync>;
