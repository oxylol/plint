//! Lyrics, full screen (Filip's pick, 2026-12-02): the line being sung lit and held a little above the
//! middle, the lines before it dimmed, the ones to come darker, scrolling as the song goes. Up and Down look
//! around, and OK on a line jumps the song there; a few seconds without a key and it follows the song again.
//! Left and Right go ten seconds back or on, Back returns to Now Playing.
use super::Nav;
use super::draw::*;
use crate::images::{self, Images};
use crate::model::*;
use crate::theme::*;
use egui::{Align2, Color32, CornerRadius, Painter, Rect, pos2, vec2};
use std::time::{Duration, Instant};

const LEFT: f32 = 100.0;
const WIDTH: f32 = 1000.0;
/// Where the line being sung sits.
const ANCHOR: f32 = 290.0;
const TOP: f32 = 124.0;
const BOTTOM: f32 = 640.0;
const GAP: f32 = 22.0;
/// After this long without a key, back to following the song.
const IDLE: Duration = Duration::from_secs(5);

/// Where the song is as heard (librespot's position is what was decoded, half a second ahead on the stick).
pub fn heard(player: &PlayerState) -> u32 {
    player.position_now().saturating_sub(crate::audio::sound_delay_ms())
}

fn instrumental(w: &str) -> bool {
    w.is_empty() || w == "♪"
}

pub struct LyricsView {
    /// The line picked with Up and Down; None while following the song.
    pub cursor: Option<usize>,
    moved: Instant,
    /// The first line's y, and where it is heading.
    y: f32,
    target: f32,
    track: String,
    /// The last line written to the log (on the stick, the timing can be checked from Plint as text).
    logged: Option<usize>,
}

pub enum Out {
    Nothing,
    Seek(u32),
    Close,
}

impl LyricsView {
    pub fn new() -> Self {
        LyricsView { cursor: None, moved: Instant::now(), y: f32::NAN, target: 0.0, track: String::new(), logged: None }
    }

    /// The line in focus: the one picked, else the one being sung.
    pub fn focus(&self, l: &Lyrics, pos: u32) -> Option<usize> {
        self.cursor.or_else(|| l.current(pos))
    }

    pub fn nav(&mut self, nav: &Nav, l: Option<&Lyrics>, pos: u32) -> Out {
        let n = l.map(|l| l.lines.len()).unwrap_or(0);
        match nav {
            Nav::Up | Nav::Down if n > 0 => {
                let l = l.unwrap();
                let from = self.focus(l, pos);
                let i = match (nav, from) {
                    (Nav::Up, Some(i)) => i.saturating_sub(1),
                    (Nav::Up, None) => 0,
                    (_, Some(i)) => (i + 1).min(n - 1),
                    (_, None) => 0,
                };
                self.cursor = Some(i);
                self.moved = Instant::now();
                Out::Nothing
            }
            Nav::Ok => match (self.cursor, l) {
                (Some(i), Some(l)) if l.synced => {
                    self.cursor = None;
                    Out::Seek(l.lines[i].0)
                }
                _ => Out::Nothing,
            },
            Nav::Left => Out::Seek(pos.saturating_sub(10_000)),
            Nav::Right => Out::Seek(pos + 10_000),
            Nav::Back => Out::Close,
            _ => Out::Nothing,
        }
    }

    /// Draws the screen; true while the lines are still sliding into place.
    pub fn draw(&mut self, p: &Painter, images: &mut Images, player: &PlayerState, lyrics: Option<&Lyrics>, dt: f32) -> bool {
        let Some(t) = &player.track else {
            text(p, pos2(W / 2.0, H / 2.0), Align2::CENTER_CENTER, "Nothing playing", font(24.0), SUB, 600.0);
            return false;
        };
        if t.uri != self.track {
            self.track = t.uri.clone();
            self.cursor = None;
            self.y = f32::NAN;
        }
        if self.cursor.is_some() && self.moved.elapsed() > IDLE {
            self.cursor = None;
        }
        let tint = t.image.as_deref().and_then(|u| images.tint(u, images::LARGE)).unwrap_or(ELEVATED);
        gradient(p, Rect::from_min_size(pos2(0.0, 0.0), vec2(W, H)), tint, BG);
        cover(p, images, t.image.as_deref(), Rect::from_min_size(pos2(LEFT, 36.0), vec2(64.0, 64.0)), false, images::SMALL);
        text(p, pos2(LEFT + 84.0, 42.0), Align2::LEFT_TOP, &t.name, bold(22.0), TEXT, 800.0);
        text(p, pos2(LEFT + 84.0, 72.0), Align2::LEFT_TOP, &t.artist_names(), font(17.0), SUB, 800.0);
        let pos = heard(player);
        self.footer(p, player, t.duration_ms, pos, lyrics);

        let say = |p: &Painter, s: &str| {
            text(p, pos2(W / 2.0, H / 2.0 - 10.0), Align2::CENTER_CENTER, s, bold(28.0), TEXT, 900.0);
        };
        let l = match lyrics {
            None => {
                say(p, "Loading lyrics…");
                return false;
            }
            Some(l) if l.failed => {
                say(p, "Couldn't load the lyrics");
                return false;
            }
            Some(l) if l.lines.is_empty() => {
                say(p, "No lyrics for this song");
                return false;
            }
            Some(l) => l,
        };

        // lay the lines out, then slide so the one in focus sits at the anchor
        let galleys: Vec<_> = l
            .lines
            .iter()
            // an instrumental stretch ("♪", which Figtree lacks) is drawn as a note: lay out a letter for its height
            .map(|(_, w)| p.layout(if instrumental(w) { "M".into() } else { w.clone() }, bold(34.0), TEXT, WIDTH))
            .collect();
        let mut ys = Vec::with_capacity(galleys.len());
        let mut acc = 0.0;
        for g in &galleys {
            ys.push(acc);
            acc += g.size().y + GAP;
        }
        let sung = l.current(pos);
        if sung != self.logged {
            self.logged = sung;
            if let Some(i) = sung {
                log::info!("lyrics line {} at {} (starts {}): {}", i + 1, fmt_ms(pos), fmt_ms(l.lines[i].0), l.lines[i].1);
            }
        }
        let focus = self.focus(l, pos);
        self.target = match focus {
            Some(i) if l.synced || self.cursor.is_some() => {
                let to = ANCHOR - ys[i];
                // lines without timing start at the top and stay there until moved
                if l.synced { to } else { to.min(TOP + 8.0) }
            }
            _ => if l.synced { ANCHOR } else { TOP + 8.0 },
        };
        let mut moving = false;
        if self.y.is_nan() || (self.y - self.target).abs() < 0.5 {
            self.y = self.target;
        } else {
            self.y += (self.target - self.y) * (dt * 10.0).min(1.0);
            moving = true;
        }

        let clip = p.with_clip_rect(Rect::from_min_max(pos2(0.0, TOP - 10.0), pos2(W, BOTTOM)));
        for (i, g) in galleys.into_iter().enumerate() {
            let y = self.y + ys[i];
            let h = g.size().y;
            if y + h < TOP - 10.0 || y > BOTTOM {
                continue;
            }
            let color = match (l.synced, sung) {
                (false, _) => Color32::from_white_alpha(225),
                (true, Some(s)) if i == s => TEXT,
                (true, Some(s)) if i < s => Color32::from_white_alpha(140),
                _ => Color32::from_white_alpha(80),
            };
            if self.cursor == Some(i) {
                let r = Rect::from_min_size(pos2(LEFT - 18.0, y - 8.0), vec2(WIDTH + 36.0, h + 16.0));
                clip.rect_filled(r, CornerRadius::same(8), Color32::from_white_alpha(34));
            }
            let color = if self.cursor == Some(i) { TEXT } else { color };
            if instrumental(&l.lines[i].1) {
                icon(&clip, Icon::Note, pos2(LEFT + 16.0, y + h / 2.0), 34.0, color);
            } else {
                clip.galley_with_override_text_color(pos2(LEFT, y), g, color);
            }
        }
        // lines fade out under the header and above the footer rather than being cut
        let bg = |y: f32| tint.lerp_to_gamma(BG, y / H);
        gradient(p, Rect::from_min_max(pos2(0.0, TOP - 10.0), pos2(W, TOP + 26.0)), bg(TOP - 10.0), Color32::TRANSPARENT);
        gradient(p, Rect::from_min_max(pos2(0.0, BOTTOM - 44.0), pos2(W, BOTTOM)), Color32::TRANSPARENT, bg(BOTTOM));
        moving
    }

    fn footer(&self, p: &Painter, player: &PlayerState, dur: u32, pos: u32, lyrics: Option<&Lyrics>) {
        let y = H - 54.0;
        let bar = Rect::from_min_size(pos2(LEFT, y), vec2(W - 2.0 * LEFT, 4.0));
        p.rect_filled(bar, CornerRadius::same(2), Color32::from_white_alpha(60));
        let frac = pos as f32 / dur.max(1) as f32;
        p.rect_filled(Rect::from_min_size(bar.min, vec2(bar.width() * frac, 4.0)), CornerRadius::same(2), TEXT);
        let time = format!("{}{} / {}", if player.playing { "" } else { "Paused · " }, fmt_ms(pos), fmt_ms(dur));
        text(p, pos2(W - LEFT, y + 16.0), Align2::RIGHT_TOP, &time, font(15.0), SUB, 300.0);
        let note = match lyrics {
            Some(l) if !l.lines.is_empty() && !l.synced => format!("These lyrics aren't synced to the song yet · Lyrics provided by {}", l.provider),
            Some(l) if !l.provider.is_empty() => format!("Lyrics provided by {}", l.provider),
            _ => String::new(),
        };
        text(p, pos2(LEFT, y + 16.0), Align2::LEFT_TOP, &note, font(15.0), SUB, 700.0);
    }

    /// When the next line starts (for the repaint), if one is still to come.
    pub fn next_change(l: &Lyrics, pos: u32) -> Option<u32> {
        if !l.synced {
            return None;
        }
        let at = pos + 100;
        l.lines.iter().find(|x| x.0 > at).map(|x| x.0 - at)
    }
}
