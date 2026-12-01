//! Plint's Spotify app for the bedroom TV stick: a Rust screen (egui) driven by the remote, playing
//! through librespot. `android_main` is the stick's entry; `src/bin/desk.rs` runs the same screens on
//! Plint (sample data, or the real Spotify silently), for tests.
pub mod android;
pub mod audio;
pub mod backend;
pub mod images;
pub mod model;
pub mod sample;
pub mod spotify;
pub mod theme;
pub mod ui;

use std::path::PathBuf;
use std::sync::Arc;

pub enum Mode {
    Sample,
    /// The private data folder (sign-in, cached screens); `silent` plays zeros (tests).
    Spotify { data: PathBuf, silent: bool },
}

/// The app on a fresh egui context: fonts, the cover loader, and a backend.
pub fn make_app(cc: &eframe::CreationContext, extra_fonts: Vec<(String, Vec<u8>)>, mode: Mode) -> ui::App {
    theme::setup_fonts(&cc.egui_ctx, extra_fonts);
    let ctx = cc.egui_ctx.clone();
    let wake: backend::Wake = Arc::new(move || ctx.request_repaint());
    let images = images::Images::new(wake.clone());
    let be = match mode {
        Mode::Sample => sample::start(wake),
        Mode::Spotify { data, silent } => spotify::start(wake, spotify::Paths { data }, silent),
    };
    android::set_sender(be.tx.clone());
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

/// Sign-in files pushed by Plint land in the app's external folder (adb can write there); they move into
/// the private one. A file named `silent` there makes the app play zeros (tests on the TV are muted);
/// one named `sample` runs it on sample data.
#[cfg(target_os = "android")]
fn android_mode(app: &winit::platform::android::activity::AndroidApp) -> Mode {
    let data = app.internal_data_path().unwrap_or_else(|| PathBuf::from("/data/data/se.plint.music/files"));
    let ext = app.external_data_path();
    let _ = std::fs::create_dir_all(data.join("cache"));
    if let Some(ext) = &ext {
        for (from, to) in [("webapi.json", "webapi.json"), ("credentials.json", "cache/credentials.json")] {
            let f = ext.join(from);
            if f.exists() && std::fs::copy(&f, data.join(to)).is_ok() {
                let _ = std::fs::remove_file(&f);
                log::info!("signed-in file {from} taken in");
            }
        }
    }
    let silent = ext.as_ref().is_some_and(|e| e.join("silent").exists());
    // tests: a file named `sample` runs the screens on sample data and the pretend player
    if ext.as_ref().is_some_and(|e| e.join("sample").exists()) {
        log::info!("sample data");
        return Mode::Sample;
    }
    log::info!("data {} silent={silent}", data.display());
    Mode::Spotify { data, silent }
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("plintmusic"));
    log::info!("start");
    let mode = android_mode(&app);
    let options = eframe::NativeOptions { android_app: Some(app), ..Default::default() };
    eframe::run_native("Spotify", options, Box::new(move |cc| Ok(Box::new(make_app(cc, android_fonts(), mode))))).unwrap();
}
