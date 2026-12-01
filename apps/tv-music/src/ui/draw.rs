//! Drawing helpers: text cut to fit with an ellipsis, covers, and the icons (drawn as shapes, no icon font).
use crate::images::Images;
use crate::theme::*;
use egui::epaint::{Mesh, PathStroke, Vertex};
use egui::text::{LayoutJob, TextWrapping};
use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, TextFormat, Vec2, pos2, vec2};

/// Text on one line (or `rows` lines), cut with … to `max_w`. Returns the rect it took.
pub fn text(p: &Painter, pos: Pos2, anchor: Align2, s: &str, font: FontId, color: Color32, max_w: f32) -> Rect {
    text_rows(p, pos, anchor, s, font, color, max_w, 1)
}

#[allow(clippy::too_many_arguments)]
pub fn text_rows(p: &Painter, pos: Pos2, anchor: Align2, s: &str, font: FontId, color: Color32, max_w: f32, rows: usize) -> Rect {
    let mut job = LayoutJob::single_section(s.to_string(), TextFormat { font_id: font, color, ..Default::default() });
    job.wrap = TextWrapping { max_width: max_w.max(10.0), max_rows: rows, break_anywhere: rows == 1, overflow_character: Some('…') };
    let galley = p.layout_job(job);
    let rect = anchor.anchor_size(pos, galley.size());
    p.galley(rect.min, galley, color);
    rect
}

/// A cover, or a grey square while it loads. `round` draws it as a circle (artists).
pub fn cover(p: &Painter, images: &mut Images, url: Option<&str>, rect: Rect, round: bool, size: u32) {
    let r = if round { CornerRadius::same((rect.width() / 2.0).min(255.0) as u8) } else { CornerRadius::same(6) };
    let tex = url.and_then(|u| images.get(u, size));
    match tex {
        Some((id, _)) => {
            if round {
                // a circle: a fan of triangles carrying the texture
                let mut mesh = Mesh::with_texture(id);
                let c = rect.center();
                let rad = rect.width() / 2.0;
                let n = 48;
                mesh.vertices.push(Vertex { pos: c, uv: pos2(0.5, 0.5), color: Color32::WHITE });
                for i in 0..=n {
                    let a = i as f32 / n as f32 * std::f32::consts::TAU;
                    let (s, co) = a.sin_cos();
                    mesh.vertices.push(Vertex { pos: c + vec2(co, s) * rad, uv: pos2(0.5 + co * 0.5, 0.5 + s * 0.5), color: Color32::WHITE });
                }
                for i in 1..=n as u32 {
                    mesh.indices.extend_from_slice(&[0, i, i + 1]);
                }
                p.add(Shape::mesh(mesh));
            } else {
                p.add(egui::epaint::RectShape::filled(rect, r, Color32::WHITE).with_texture(id, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0))));
            }
        }
        None => {
            p.rect_filled(rect, r, ELEVATED);
            icon(p, Icon::Note, rect.center(), rect.width() * 0.32, DIM);
        }
    }
}

/// Liked Songs' own tile: Spotify's purple-to-mint fade with a white heart.
pub fn liked_tile(p: &Painter, r: Rect) {
    let mut mesh = Mesh::default();
    let (a, b) = (Color32::from_rgb(0x45, 0x0a, 0xf5), Color32::from_rgb(0xc4, 0xef, 0xd9));
    let mid = Color32::from_rgb(0x8a, 0x7c, 0xe7);
    mesh.colored_vertex(r.left_top(), a);
    mesh.colored_vertex(r.right_top(), mid);
    mesh.colored_vertex(r.left_bottom(), mid);
    mesh.colored_vertex(r.right_bottom(), b);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    p.add(Shape::mesh(mesh));
    icon(p, Icon::HeartFilled, r.center(), r.width() * 0.4, TEXT);
}

/// The white ring around what has focus.
pub fn ring(p: &Painter, rect: Rect, radius: u8) {
    p.rect_stroke(rect.expand(4.0), CornerRadius::same(radius.saturating_add(4)), Stroke::new(3.0, TEXT), StrokeKind::Outside);
}

pub fn ring_round(p: &Painter, rect: Rect) {
    p.circle_stroke(rect.center(), rect.width() / 2.0 + 5.0, Stroke::new(3.0, TEXT));
}

/// A vertical fade from `top` to `bottom`.
pub fn gradient(p: &Painter, rect: Rect, top: Color32, bottom: Color32) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.left_bottom(), bottom);
    mesh.colored_vertex(rect.right_bottom(), bottom);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    p.add(Shape::mesh(mesh));
}

/// A horizontal fade, for the rail when it opens over the content.
pub fn hgradient(p: &Painter, rect: Rect, left: Color32, right: Color32) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    p.add(Shape::mesh(mesh));
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Icon {
    Play,
    Pause,
    Next,
    Prev,
    Shuffle,
    Repeat,
    RepeatOne,
    Heart,
    HeartFilled,
    Search,
    Home,
    Library,
    Queue,
    More,
    Note,
    Plus,
    Check,
    Backspace,
}

pub fn tri(p: &Painter, pts: [Pos2; 3], color: Color32) {
    p.add(Shape::convex_polygon(pts.to_vec(), color, PathStroke::NONE));
}

fn heart_points(c: Pos2, s: f32) -> Vec<Pos2> {
    (0..64)
        .map(|i| {
            let t = i as f32 / 64.0 * std::f32::consts::TAU;
            let x = 16.0 * t.sin().powi(3);
            let y = 13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos();
            pos2(c.x + x * s / 34.0, c.y - y * s / 34.0 - s * 0.04)
        })
        .collect()
}

/// An icon centred on `c`, about `s` points across.
pub fn icon(p: &Painter, which: Icon, c: Pos2, s: f32, color: Color32) {
    let w = (s * 0.09).max(1.5);
    let st = Stroke::new(w, color);
    let v = |x: f32, y: f32| c + vec2(x * s, y * s);
    match which {
        Icon::Play => tri(p, [v(-0.28, -0.36), v(-0.28, 0.36), v(0.36, 0.0)], color),
        Icon::Pause => {
            p.rect_filled(Rect::from_min_max(v(-0.28, -0.34), v(-0.08, 0.34)), CornerRadius::same(1), color);
            p.rect_filled(Rect::from_min_max(v(0.08, -0.34), v(0.28, 0.34)), CornerRadius::same(1), color);
        }
        Icon::Next | Icon::Prev => {
            let k = if which == Icon::Next { 1.0 } else { -1.0 };
            tri(p, [v(-0.30 * k, -0.32), v(-0.30 * k, 0.32), v(0.18 * k, 0.0)], color);
            let x = 0.24 * k;
            p.rect_filled(Rect::from_min_max(v(x.min(x + 0.1 * k), -0.32), v(x.max(x + 0.1 * k), 0.32)), CornerRadius::ZERO, color);
        }
        Icon::Shuffle => {
            p.line_segment([v(-0.4, -0.26), v(0.3, 0.26)], st);
            p.line_segment([v(-0.4, 0.26), v(0.3, -0.26)], st);
            tri(p, [v(0.22, -0.4), v(0.42, -0.26), v(0.22, -0.12)], color);
            tri(p, [v(0.22, 0.12), v(0.42, 0.26), v(0.22, 0.4)], color);
        }
        Icon::Repeat | Icon::RepeatOne => {
            let pts = vec![v(0.1, -0.24), v(0.34, -0.24), v(0.38, -0.2), v(0.38, 0.2), v(0.34, 0.24), v(-0.34, 0.24), v(-0.38, 0.2), v(-0.38, -0.2), v(-0.34, -0.24), v(-0.1, -0.24)];
            p.add(Shape::line(pts, st));
            tri(p, [v(-0.12, -0.38), v(0.06, -0.24), v(-0.12, -0.1)], color);
            if which == Icon::RepeatOne {
                p.circle_filled(v(0.0, 0.02), s * 0.16, color);
                p.text(v(0.0, 0.03), Align2::CENTER_CENTER, "1", bold(s * 0.24), BLACK);
            }
        }
        Icon::Heart => {
            // two open halves: a closed line mitres its two sharp points into long spikes
            let pts = heart_points(c, s * 0.9);
            let (l, r) = pts.split_at(32);
            p.add(Shape::line(l.iter().copied().chain(std::iter::once(r[0])).collect(), st));
            p.add(Shape::line(r.iter().copied().chain(std::iter::once(l[0])).collect(), st));
            p.circle_filled(l[0], w / 2.0, color);
            p.circle_filled(r[0], w / 2.0, color);
        }
        Icon::HeartFilled => {
            let pts = heart_points(c, s * 0.9);
            let mut mesh = Mesh::default();
            mesh.colored_vertex(c, color);
            for q in &pts {
                mesh.colored_vertex(*q, color);
            }
            let n = pts.len() as u32;
            for i in 0..n {
                mesh.add_triangle(0, 1 + i, 1 + (i + 1) % n);
            }
            p.add(Shape::mesh(mesh));
        }
        Icon::Search => {
            p.circle_stroke(v(-0.06, -0.06), s * 0.26, st);
            p.line_segment([v(0.13, 0.13), v(0.36, 0.36)], Stroke::new(w * 1.3, color));
        }
        Icon::Home => {
            let pts = vec![v(-0.34, -0.02), v(0.0, -0.36), v(0.34, -0.02), v(0.34, 0.36), v(-0.34, 0.36)];
            p.add(Shape::convex_polygon(pts, Color32::TRANSPARENT, Stroke::new(w, color)));
            p.rect_filled(Rect::from_min_max(v(-0.08, 0.12), v(0.08, 0.36)), CornerRadius::ZERO, color);
        }
        Icon::Library => {
            p.line_segment([v(-0.3, -0.34), v(-0.3, 0.36)], st);
            p.line_segment([v(-0.08, -0.34), v(-0.08, 0.36)], st);
            p.line_segment([v(0.12, -0.3), v(0.34, 0.36)], st);
        }
        Icon::Queue => {
            for (i, y) in [-0.24f32, 0.0, 0.24].iter().enumerate() {
                let x0 = if i == 2 { -0.36 } else { -0.36 };
                p.line_segment([v(x0, *y), v(if i == 2 { 0.0 } else { 0.36 }, *y)], st);
            }
            tri(p, [v(0.12, 0.12), v(0.12, 0.38), v(0.36, 0.25)], color);
        }
        Icon::More => {
            for x in [-0.28f32, 0.0, 0.28] {
                p.circle_filled(v(x, 0.0), s * 0.07, color);
            }
        }
        Icon::Note => {
            p.circle_filled(v(-0.12, 0.22), s * 0.12, color);
            p.line_segment([v(-0.01, 0.22), v(-0.01, -0.3)], st);
            p.line_segment([v(-0.01, -0.3), v(0.22, -0.2)], st);
        }
        Icon::Plus => {
            p.line_segment([v(-0.3, 0.0), v(0.3, 0.0)], st);
            p.line_segment([v(0.0, -0.3), v(0.0, 0.3)], st);
        }
        Icon::Backspace => {
            let pts = vec![v(-0.42, 0.0), v(-0.18, -0.26), v(0.4, -0.26), v(0.4, 0.26), v(-0.18, 0.26)];
            p.add(Shape::closed_line(pts, st));
            p.line_segment([v(0.0, -0.1), v(0.2, 0.1)], st);
            p.line_segment([v(0.0, 0.1), v(0.2, -0.1)], st);
        }
        Icon::Check => {
            p.add(Shape::line(vec![v(-0.3, 0.0), v(-0.08, 0.22), v(0.32, -0.22)], st));
        }
    }
}

/// A round button: filled green (Play), or an outline that turns white when focused.
pub fn round_button(p: &Painter, c: Pos2, r: f32, which: Icon, focused: bool, primary: bool, active: bool) {
    if primary {
        p.circle_filled(c, r, if focused { Color32::from_rgb(0x3b, 0xe4, 0x77) } else { GREEN });
        icon(p, which, c, r * 1.0, BLACK);
        if focused {
            p.circle_stroke(c, r + 5.0, Stroke::new(3.0, TEXT));
        }
    } else {
        if focused {
            p.circle_filled(c, r, TEXT);
        }
        let col = if focused { BLACK } else if active { GREEN } else { SUB };
        icon(p, which, c, r * 1.0, col);
        if active && !focused {
            p.circle_filled(c + vec2(0.0, r * 0.75), 2.5, GREEN);
        }
    }
}

pub fn size(w: f32, h: f32) -> Vec2 {
    vec2(w, h)
}
