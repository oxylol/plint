//! Spotify's look, as Filip chose: near-black ground, grey surfaces, white and grey text, the green.
use egui::{Color32, FontData, FontDefinitions, FontFamily, FontId};
use std::sync::Arc;

pub const BG: Color32 = Color32::from_rgb(0x12, 0x12, 0x12);
pub const SURFACE: Color32 = Color32::from_rgb(0x18, 0x18, 0x18);
pub const ELEVATED: Color32 = Color32::from_rgb(0x28, 0x28, 0x28);
pub const FOCUS_BG: Color32 = Color32::from_rgb(0x33, 0x33, 0x33);
pub const TEXT: Color32 = Color32::WHITE;
pub const SUB: Color32 = Color32::from_rgb(0xb3, 0xb3, 0xb3);
pub const DIM: Color32 = Color32::from_rgb(0x6a, 0x6a, 0x6a);
pub const GREEN: Color32 = Color32::from_rgb(0x1e, 0xd7, 0x60);
pub const BLACK: Color32 = Color32::BLACK;

/// The screen is laid out at this size, whatever the device's pixels.
pub const W: f32 = 1280.0;
pub const H: f32 = 720.0;

pub fn font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

/// Figtree (OFL) first, then egui's own fonts, then (on the stick) Android's Roboto for Cyrillic and Greek.
pub fn setup_fonts(ctx: &egui::Context, extra: Vec<(String, Vec<u8>)>) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert("figtree".into(), Arc::new(FontData::from_static(include_bytes!("../assets/Figtree-Regular.ttf"))));
    fonts.font_data.insert("figtree-bold".into(), Arc::new(FontData::from_static(include_bytes!("../assets/Figtree-Bold.ttf"))));
    let defaults = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let mut regular = vec!["figtree".to_string()];
    let mut heavy = vec!["figtree-bold".to_string(), "figtree".to_string()];
    let mut tail = vec![];
    for (name, bytes) in extra {
        fonts.font_data.insert(name.clone(), Arc::new(FontData::from_owned(bytes)));
        tail.push(name);
    }
    regular.extend(tail.iter().cloned());
    heavy.extend(tail.iter().cloned());
    regular.extend(defaults.iter().cloned());
    heavy.extend(defaults.iter().cloned());
    fonts.families.insert(FontFamily::Proportional, regular);
    fonts.families.insert(FontFamily::Name("bold".into()), heavy);
    ctx.set_fonts(fonts);
}
