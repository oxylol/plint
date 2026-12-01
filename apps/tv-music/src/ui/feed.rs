//! A screen as a vertical list of blocks (a header, a row of buttons, a shelf of covers, a song row...),
//! with one focus that the remote moves: up and down between blocks, left and right inside one.
//! Home, the pages, the search results, the library and the queue are all feeds.
use super::draw::*;
use crate::images::{self, Images};
use crate::model::*;
use crate::theme::*;
use egui::{Align2, CornerRadius, Painter, Rect, pos2, vec2};

pub const CARD: f32 = 184.0;
pub const STEP: f32 = 208.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Btn {
    Play,
    Shuffle,
    Save,
}

#[derive(Clone, Debug)]
pub enum Block {
    Greeting(String),
    Title(String),
    Header { label: String, title: String, subtitle: String, image: Option<String>, round: bool },
    Buttons { context: String, btns: Vec<Btn>, saved: bool },
    Shelf(Shelf),
    /// A song row. `context` and `index` say what plays from it; `n` is the number shown.
    Track { t: Track, n: usize, context: Option<String>, index: Option<usize>, thumb: bool },
    Item(Card),
    Chips { labels: Vec<&'static str>, selected: usize },
    Empty(String),
}

impl Block {
    pub fn height(&self) -> f32 {
        match self {
            Block::Greeting(_) => 76.0,
            Block::Title(_) => 56.0,
            Block::Header { .. } => 264.0,
            Block::Buttons { .. } => 96.0,
            Block::Shelf(_) => 322.0,
            Block::Track { .. } => 64.0,
            Block::Item(_) => 84.0,
            Block::Chips { .. } => 76.0,
            Block::Empty(_) => 140.0,
        }
    }

    pub fn focusable(&self) -> bool {
        matches!(self, Block::Buttons { .. } | Block::Shelf(_) | Block::Track { .. } | Block::Item(_) | Block::Chips { .. })
    }

    pub fn cols(&self) -> usize {
        match self {
            Block::Buttons { btns, .. } => btns.len(),
            Block::Shelf(s) => s.cards.len(),
            Block::Track { .. } => 2,
            Block::Chips { labels, .. } => labels.len(),
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dir {
    Up,
    Down,
    Left,
    Right,
}

/// What the screen does when OK is pressed on something in a feed.
#[derive(Clone, Debug)]
pub enum Action {
    Open(Card),
    /// `tracks`: the songs around it when there is no playlist or album (search results), so Next goes on.
    Play { context: String, index: Option<usize>, track: Option<String>, shuffle: bool, tracks: Vec<String> },
    Menu(Track),
    Save { uri: String, on: bool },
    Filter(usize),
    SkipTo(String),
}

#[derive(Default)]
pub struct Feed {
    pub blocks: Vec<Block>,
    ys: Vec<f32>,
    total: f32,
    pub focus: usize,
    cols: Vec<usize>,
    scroll: f32,
    target: f32,
    xs: Vec<f32>,
    xt: Vec<f32>,
    /// Song rows play the next one in the queue when OK is pressed (the queue screen).
    pub skip_mode: bool,
}

impl Feed {
    pub fn new(blocks: Vec<Block>) -> Feed {
        let mut f = Feed::default();
        f.set(blocks, false);
        f
    }

    /// New blocks; keep the focus where it was (same index) if asked, else start at the first focusable.
    pub fn set(&mut self, blocks: Vec<Block>, keep: bool) {
        let old_cols = std::mem::take(&mut self.cols);
        let old_xs = std::mem::take(&mut self.xs);
        self.blocks = blocks;
        self.ys.clear();
        let mut y = 0.0;
        for b in &self.blocks {
            self.ys.push(y);
            y += b.height();
        }
        self.total = y;
        let n = self.blocks.len();
        self.cols = vec![0; n];
        self.xs = vec![0.0; n];
        self.xt = vec![0.0; n];
        if keep {
            for i in 0..n.min(old_cols.len()) {
                self.cols[i] = old_cols[i].min(self.blocks[i].cols().saturating_sub(1));
                self.xs[i] = old_xs[i];
                self.xt[i] = old_xs[i];
            }
            if !self.blocks.get(self.focus).is_some_and(Block::focusable) {
                self.focus = self.nearest_focusable(self.focus).unwrap_or(0);
            }
        } else {
            self.focus = self.first_focusable().unwrap_or(0);
            self.scroll = 0.0;
            self.target = 0.0;
        }
    }

    pub fn first_focusable(&self) -> Option<usize> {
        self.blocks.iter().position(Block::focusable)
    }

    fn nearest_focusable(&self, i: usize) -> Option<usize> {
        (0..self.blocks.len()).filter(|&j| self.blocks[j].focusable()).min_by_key(|&j| (j as i64 - i as i64).abs())
    }

    pub fn can_focus(&self) -> bool {
        self.first_focusable().is_some()
    }

    pub fn col(&self) -> usize {
        self.cols.get(self.focus).copied().unwrap_or(0)
    }

    pub fn focused(&self) -> Option<&Block> {
        self.blocks.get(self.focus).filter(|b| b.focusable())
    }

    /// Move the focus. Returns Err(dir) when it would leave the feed, so the screen can take it over.
    pub fn nav(&mut self, d: Dir) -> Result<(), Dir> {
        if !self.can_focus() {
            return Err(d);
        }
        let i = self.focus;
        match d {
            Dir::Up | Dir::Down => {
                let next = if d == Dir::Up {
                    (0..i).rev().find(|&j| self.blocks[j].focusable())
                } else {
                    (i + 1..self.blocks.len()).find(|&j| self.blocks[j].focusable())
                };
                let Some(j) = next else { return Err(d) };
                // between song rows, stay on the same column (the row or its ⋯)
                if matches!(self.blocks[i], Block::Track { .. }) && matches!(self.blocks[j], Block::Track { .. }) {
                    self.cols[j] = self.cols[i];
                } else if matches!(self.blocks[j], Block::Track { .. }) {
                    self.cols[j] = 0;
                }
                self.focus = j;
            }
            Dir::Left => {
                if self.cols[i] == 0 {
                    return Err(d);
                }
                self.cols[i] -= 1;
            }
            Dir::Right => {
                if self.cols[i] + 1 >= self.blocks[i].cols() {
                    return Err(d);
                }
                self.cols[i] += 1;
            }
        }
        Ok(())
    }

    /// What OK means on the focused thing.
    pub fn activate(&self) -> Option<Action> {
        let col = self.col();
        match self.focused()? {
            Block::Buttons { context, btns, saved } => Some(match btns.get(col)? {
                Btn::Play => Action::Play { context: context.clone(), index: None, track: None, shuffle: false, tracks: vec![] },
                Btn::Shuffle => Action::Play { context: context.clone(), index: None, track: None, shuffle: true, tracks: vec![] },
                Btn::Save => Action::Save { uri: context.clone(), on: !saved },
            }),
            Block::Shelf(s) => s.cards.get(col).cloned().map(Action::Open),
            Block::Track { t, context, index, .. } => {
                if col == 1 {
                    Some(Action::Menu(t.clone()))
                } else if self.skip_mode {
                    Some(Action::SkipTo(t.uri.clone()))
                } else if !t.playable {
                    None
                } else {
                    let tracks = match context {
                        Some(_) => vec![],
                        None => self.blocks.iter().filter_map(|b| match b {
                            Block::Track { t, context: None, .. } if t.playable => Some(t.uri.clone()),
                            _ => None,
                        }).collect(),
                    };
                    Some(Action::Play { context: context.clone().unwrap_or_default(), index: *index, track: Some(t.uri.clone()), shuffle: false, tracks })
                }
            }
            Block::Item(c) => Some(Action::Open(c.clone())),
            Block::Chips { .. } => Some(Action::Filter(col)),
            _ => None,
        }
    }

    /// For tests and logs: what has focus, in words.
    pub fn describe(&self) -> String {
        let col = self.col();
        match self.focused() {
            None => "nothing".into(),
            Some(Block::Buttons { btns, .. }) => format!("button {:?}", btns.get(col)),
            Some(Block::Shelf(s)) => format!("shelf '{}' #{col} '{}'", s.title, s.cards.get(col).map(|c| c.title.as_str()).unwrap_or("")),
            Some(Block::Track { t, n, .. }) => format!("track #{n} '{}'{}", t.name, if col == 1 { " more" } else { "" }),
            Some(Block::Item(c)) => format!("item '{}'", c.title),
            Some(Block::Chips { labels, .. }) => format!("chip '{}'", labels.get(col).unwrap_or(&"")),
            Some(_) => "?".into(),
        }
    }

    fn aim(&mut self, view: Rect) {
        let i = self.focus;
        if i >= self.blocks.len() {
            return;
        }
        let (top, h) = (self.ys[i], self.blocks[i].height());
        let max = (self.total - view.height() + 40.0).max(0.0);
        let t = if Some(i) == self.first_focusable() && top + h < view.height() - 40.0 {
            0.0
        } else if matches!(self.blocks[i], Block::Shelf(_)) {
            top - 16.0
        } else if top - 90.0 < self.target {
            top - 90.0
        } else if top + h + 90.0 > self.target + view.height() {
            top + h + 90.0 - view.height()
        } else {
            self.target
        };
        self.target = t.clamp(0.0, max);
        if let Block::Shelf(s) = &self.blocks[i] {
            let x = self.cols[i] as f32 * STEP;
            let vw = view.width();
            let maxx = (s.cards.len() as f32 * STEP - 24.0 - vw + 8.0).max(0.0);
            if x < self.xt[i] {
                self.xt[i] = x;
            } else if x + CARD > self.xt[i] + vw - 8.0 {
                self.xt[i] = x + CARD - vw + 8.0;
            }
            self.xt[i] = self.xt[i].clamp(0.0, maxx);
        }
    }

    /// Ease the scroll towards where the focus wants it. Returns true while still moving.
    pub fn animate(&mut self, view: Rect, dt: f32) -> bool {
        self.aim(view);
        let k = (dt * 18.0).min(1.0);
        let mut moving = false;
        let mut ease = |cur: &mut f32, to: f32| {
            if (*cur - to).abs() < 0.5 {
                *cur = to;
            } else {
                *cur += (to - *cur) * k;
                moving = true;
            }
        };
        ease(&mut self.scroll, self.target);
        for i in 0..self.xs.len() {
            let to = self.xt[i];
            ease(&mut self.xs[i], to);
        }
        moving
    }

    pub fn draw(&self, p: &Painter, images: &mut Images, view: Rect, active: bool, player: &PlayerState) {
        let p = p.with_clip_rect(view.expand2(vec2(40.0, 0.0)));
        let x = view.left();
        let w = view.width();
        let playing_uri = player.track.as_ref().map(|t| t.uri.as_str());
        for (i, b) in self.blocks.iter().enumerate() {
            let y0 = view.top() + self.ys[i] - self.scroll;
            let h = b.height();
            if y0 + h < view.top() - 10.0 || y0 > view.bottom() + 10.0 {
                continue;
            }
            let here = active && i == self.focus;
            let col = self.cols[i];
            match b {
                Block::Greeting(s) => {
                    text(&p, pos2(x, y0 + 24.0), Align2::LEFT_TOP, s, bold(34.0), TEXT, w);
                }
                Block::Title(s) => {
                    text(&p, pos2(x, y0 + 20.0), Align2::LEFT_TOP, s, bold(24.0), TEXT, w);
                }
                Block::Header { label, title, subtitle, image, round } => {
                    let r = Rect::from_min_size(pos2(x, y0 + 16.0), vec2(220.0, 220.0));
                    if image.as_deref().is_some_and(|u| u.ends_with(":collection:tracks")) || title == "Liked Songs" {
                        liked_tile(&p, r);
                    } else {
                        cover(&p, images, image.as_deref(), r, *round, images::SMALL);
                    }
                    let tx = x + 252.0;
                    text(&p, pos2(tx, y0 + 96.0), Align2::LEFT_TOP, label, bold(15.0), TEXT, w - 252.0);
                    let tr = text_rows(&p, pos2(tx, y0 + 120.0), Align2::LEFT_TOP, title, bold(if title.len() > 28 { 36.0 } else { 52.0 }), TEXT, w - 260.0, 2);
                    text(&p, pos2(tx, tr.bottom() + 14.0), Align2::LEFT_TOP, subtitle, font(18.0), SUB, w - 260.0);
                }
                Block::Buttons { btns, saved, .. } => {
                    let mut cx = x + 32.0;
                    for (j, btn) in btns.iter().enumerate() {
                        let f = here && j == col;
                        match btn {
                            Btn::Play => {
                                round_button(&p, pos2(cx, y0 + 48.0), 32.0, Icon::Play, f, true, false);
                                cx += 84.0;
                            }
                            Btn::Shuffle => {
                                round_button(&p, pos2(cx, y0 + 48.0), 26.0, Icon::Shuffle, f, false, false);
                                cx += 68.0;
                            }
                            Btn::Save => {
                                round_button(&p, pos2(cx, y0 + 48.0), 26.0, if *saved { Icon::Check } else { Icon::Plus }, f, false, *saved);
                                cx += 68.0;
                            }
                        }
                    }
                }
                Block::Shelf(s) => {
                    text(&p, pos2(x, y0 + 4.0), Align2::LEFT_TOP, &s.title, bold(24.0), TEXT, w);
                    for (j, c) in s.cards.iter().enumerate() {
                        let cx = x + j as f32 * STEP - self.xs[i];
                        if cx + CARD < view.left() - 40.0 || cx > view.right() + 40.0 {
                            continue;
                        }
                        let f = here && j == col;
                        let round = c.kind == Kind::Artist;
                        let r = Rect::from_min_size(pos2(cx, y0 + 46.0), vec2(CARD, CARD));
                        if c.kind == Kind::Liked {
                            liked_tile(&p, r);
                        } else {
                            cover(&p, images, c.image.as_deref(), r, round, images::SMALL);
                        }
                        if f {
                            if round { ring_round(&p, r) } else { ring(&p, r, 6) }
                        }
                        let (ax, al) = if round { (cx + CARD / 2.0, Align2::CENTER_TOP) } else { (cx, Align2::LEFT_TOP) };
                        text(&p, pos2(ax, y0 + 46.0 + CARD + 12.0), al, &c.title, if f { bold(17.0) } else { font(17.0) }, TEXT, CARD);
                        text(&p, pos2(ax, y0 + 46.0 + CARD + 36.0), al, &c.subtitle, font(15.0), SUB, CARD);
                    }
                }
                Block::Track { t, n, thumb, .. } => {
                    let row = Rect::from_min_size(pos2(x - 12.0, y0 + 2.0), vec2(w + 12.0, 60.0));
                    if here {
                        p.rect_filled(row, CornerRadius::same(6), FOCUS_BG);
                    }
                    let now = playing_uri == Some(t.uri.as_str());
                    let c1 = if !t.playable { DIM } else if now { GREEN } else { TEXT };
                    let c2 = if !t.playable { DIM } else { SUB };
                    if now {
                        icon(&p, if player.playing { Icon::Note } else { Icon::Pause }, pos2(x + 16.0, row.center().y), 20.0, GREEN);
                    } else {
                        text(&p, pos2(x + 16.0, row.center().y), Align2::CENTER_CENTER, &n.to_string(), font(16.0), c2, 40.0);
                    }
                    let mut tx = x + 48.0;
                    if *thumb {
                        cover(&p, images, t.image.as_deref(), Rect::from_min_size(pos2(tx, y0 + 10.0), vec2(44.0, 44.0)), false, images::SMALL);
                        tx += 60.0;
                    }
                    let album_x = x + w * 0.60;
                    let wide = w > 900.0;
                    let title_w = if wide { album_x - tx - 24.0 } else { w - (tx - x) - 120.0 };
                    text(&p, pos2(tx, y0 + 12.0), Align2::LEFT_TOP, &t.name, font(18.0), c1, title_w);
                    let mut ax = tx;
                    if t.explicit {
                        let b = Rect::from_min_size(pos2(tx, y0 + 38.0), vec2(16.0, 16.0));
                        p.rect_filled(b, CornerRadius::same(2), c2);
                        p.text(b.center(), Align2::CENTER_CENTER, "E", bold(11.0), BG);
                        ax += 22.0;
                    }
                    text(&p, pos2(ax, y0 + 37.0), Align2::LEFT_TOP, &t.artist_names(), font(15.0), c2, title_w - (ax - tx));
                    if wide {
                        text(&p, pos2(album_x, row.center().y), Align2::LEFT_CENTER, &t.album.0, font(15.0), c2, w * 0.25);
                    }
                    text(&p, pos2(x + w - 64.0, row.center().y), Align2::RIGHT_CENTER, &fmt_ms(t.duration_ms), font(15.0), c2, 80.0);
                    if here {
                        let mc = pos2(x + w - 26.0, row.center().y);
                        if col == 1 {
                            p.circle_filled(mc, 20.0, TEXT);
                            icon(&p, Icon::More, mc, 26.0, BLACK);
                        } else {
                            icon(&p, Icon::More, mc, 26.0, SUB);
                        }
                    }
                }
                Block::Item(c) => {
                    let row = Rect::from_min_size(pos2(x - 12.0, y0 + 2.0), vec2(w + 12.0, 80.0));
                    if here {
                        p.rect_filled(row, CornerRadius::same(6), FOCUS_BG);
                    }
                    let r = Rect::from_min_size(pos2(x, y0 + 10.0), vec2(64.0, 64.0));
                    if c.kind == Kind::Liked {
                        liked_tile(&p, r);
                    } else if c.kind == Kind::Folder {
                        p.rect_filled(r, CornerRadius::same(6), ELEVATED);
                        icon(&p, Icon::Library, r.center(), 30.0, SUB);
                    } else {
                        cover(&p, images, c.image.as_deref(), r, c.kind == Kind::Artist, images::SMALL);
                    }
                    text(&p, pos2(x + 84.0, y0 + 18.0), Align2::LEFT_TOP, &c.title, if here { bold(19.0) } else { font(19.0) }, TEXT, w - 100.0);
                    text(&p, pos2(x + 84.0, y0 + 46.0), Align2::LEFT_TOP, &c.subtitle, font(15.0), SUB, w - 100.0);
                }
                Block::Chips { labels, selected } => {
                    let mut cx = x;
                    for (j, l) in labels.iter().enumerate() {
                        let tw = p.layout_no_wrap(l.to_string(), font(17.0), TEXT).size().x + 36.0;
                        let r = Rect::from_min_size(pos2(cx, y0 + 18.0), vec2(tw, 40.0));
                        let sel = j == *selected;
                        p.rect_filled(r, CornerRadius::same(20), if sel { TEXT } else { ELEVATED });
                        p.text(r.center(), Align2::CENTER_CENTER, *l, font(17.0), if sel { BLACK } else { TEXT });
                        if here && j == col {
                            ring(&p, r, 20);
                        }
                        cx += tw + 12.0;
                    }
                }
                Block::Empty(s) => {
                    text(&p, pos2(x + w / 2.0, y0 + 60.0), Align2::CENTER_CENTER, s, font(20.0), SUB, w - 40.0);
                }
            }
        }
    }
}
