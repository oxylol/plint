//! Plint's Spotify app for the bedroom TV stick: a Rust screen (egui) driven by the remote, playing
//! through librespot. `android_main` is the stick's entry; `src/bin/desk.rs` runs the same screens on
//! Plint with sample data, for tests.
pub mod backend;
pub mod images;
pub mod model;
pub mod sample;
pub mod theme;
pub mod ui;

use std::sync::Arc;

/// The app on a fresh egui context: fonts, the cover loader, and a backend.
pub fn make_app(cc: &eframe::CreationContext, extra_fonts: Vec<(String, Vec<u8>)>) -> ui::App {
    theme::setup_fonts(&cc.egui_ctx, extra_fonts);
    let ctx = cc.egui_ctx.clone();
    let wake: backend::Wake = Arc::new(move || ctx.request_repaint());
    let images = images::Images::new(wake.clone());
    let be = sample::start(wake);
    ui::App::new(be, images)
}

#[cfg(target_os = "android")]
fn android_fonts() -> Vec<(String, Vec<u8>)> {
    // Cyrillic and Greek titles: Figtree has neither, Android's Roboto has both
    ["/system/fonts/Roboto-Regular.ttf"]
        .iter()
        .filter_map(|p| std::fs::read(p).ok().map(|b| ("roboto".to_string(), b)))
        .collect()
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("plintmusic"));
    log::info!("start");
    let options = eframe::NativeOptions { android_app: Some(app), ..Default::default() };
    eframe::run_native("Spotify", options, Box::new(|cc| Ok(Box::new(make_app(cc, android_fonts()))))).unwrap();
}
