//! Covers: fetched and decoded on two worker threads, shrunk to the size they are drawn at, kept as
//! textures with the least recently drawn ones dropped. `sample:` covers are drawn here, for tests.
use egui::{Color32, ColorImage, TextureHandle, TextureOptions};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// Covers are kept at this many pixels a side; Now Playing asks for the large one.
pub const SMALL: u32 = 256;
pub const LARGE: u32 = 512;
const KEEP: usize = 90;

enum Slot {
    Loading,
    Ready { tex: TextureHandle, tint: Color32, used: u64 },
    Failed,
}

struct Done {
    key: String,
    image: Option<(ColorImage, Color32)>,
}

pub struct Images {
    slots: HashMap<String, Slot>,
    jobs: Arc<Mutex<Vec<(String, String, u32)>>>,
    signal: Sender<()>,
    done: Receiver<Done>,
    frame: u64,
}

impl Images {
    pub fn new(wake: crate::backend::Wake) -> Self {
        let jobs: Arc<Mutex<Vec<(String, String, u32)>>> = Arc::default();
        let (signal, wait) = mpsc::channel::<()>();
        let wait = Arc::new(Mutex::new(wait));
        let (tx, done) = mpsc::channel::<Done>();
        for n in 0..2 {
            let (jobs, wait, tx, wake) = (jobs.clone(), wait.clone(), tx.clone(), wake.clone());
            std::thread::Builder::new()
                .name(format!("covers{n}"))
                .spawn(move || {
                    let http = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(15)).build().ok();
                    loop {
                        // newest request first: what was just scrolled to matters most
                        let job = jobs.lock().unwrap().pop();
                        let Some((key, url, size)) = job else {
                            if wait.lock().unwrap().recv().is_err() {
                                return;
                            }
                            continue;
                        };
                        let image = load(&url, size, http.as_ref());
                        if tx.send(Done { key, image }).is_err() {
                            return;
                        }
                        wake();
                    }
                })
                .unwrap();
        }
        Images { slots: HashMap::new(), jobs, signal, done, frame: 0 }
    }

    /// Once a frame: take finished covers, drop old ones.
    pub fn begin_frame(&mut self, ctx: &egui::Context) {
        self.frame += 1;
        while let Ok(d) = self.done.try_recv() {
            let slot = match d.image {
                Some((img, tint)) => Slot::Ready { tex: ctx.load_texture(&d.key, img, TextureOptions::LINEAR), tint, used: self.frame },
                None => Slot::Failed,
            };
            self.slots.insert(d.key, slot);
        }
        let ready = self.slots.values().filter(|s| matches!(s, Slot::Ready { .. })).count();
        if ready > KEEP {
            let mut used: Vec<u64> = self.slots.values().filter_map(|s| if let Slot::Ready { used, .. } = s { Some(*used) } else { None }).collect();
            used.sort_unstable();
            let cut = used[ready - KEEP];
            self.slots.retain(|_, s| !matches!(s, Slot::Ready { used, .. } if *used < cut));
        }
    }

    /// The texture for a cover, or None while it loads (asking for it if nobody has).
    pub fn get(&mut self, url: &str, size: u32) -> Option<(egui::TextureId, Color32)> {
        let key = format!("{size}:{url}");
        match self.slots.get_mut(&key) {
            Some(Slot::Ready { tex, tint, used }) => {
                *used = self.frame;
                Some((tex.id(), *tint))
            }
            Some(_) => None,
            None => {
                self.slots.insert(key.clone(), Slot::Loading);
                self.jobs.lock().unwrap().push((key, url.to_string(), size));
                let _ = self.signal.send(());
                None
            }
        }
    }

    /// The cover's own colour (darkened), for Now Playing's background; None until it has loaded.
    pub fn tint(&mut self, url: &str, size: u32) -> Option<Color32> {
        self.get(url, size).map(|(_, t)| t)
    }

    pub fn pending(&self) -> usize {
        self.slots.values().filter(|s| matches!(s, Slot::Loading)).count()
    }
}

fn load(url: &str, size: u32, http: Option<&reqwest::blocking::Client>) -> Option<(ColorImage, Color32)> {
    let rgba = if let Some(seed) = url.strip_prefix("sample:") {
        sample(seed, size)
    } else {
        let bytes = http?.get(url).send().ok()?.error_for_status().ok()?.bytes().ok()?;
        let img = image::load_from_memory(&bytes).ok()?;
        img.resize_to_fill(size, size, image::imageops::FilterType::Triangle).to_rgba8()
    };
    let tint = tint_of(&rgba);
    Some((ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], rgba.as_raw()), tint))
}

/// The average colour, made dark enough for white text on top.
fn tint_of(img: &image::RgbaImage) -> Color32 {
    let small = image::imageops::thumbnail(img, 8, 8);
    let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
    for p in small.pixels() {
        r += p[0] as u32;
        g += p[1] as u32;
        b += p[2] as u32;
    }
    let n = (small.width() * small.height()).max(1);
    let (r, g, b) = ((r / n) as f32, (g / n) as f32, (b / n) as f32);
    let max = r.max(g).max(b).max(1.0);
    let k = 110.0 / max;
    Color32::from_rgb((r * k) as u8, (g * k) as u8, (b * k) as u8)
}

fn hsv(h: f32, s: f32, v: f32) -> [u8; 3] {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let (r, g, b) = match (h / 60.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [((r + m) * 255.0) as u8, ((g + m) * 255.0) as u8, ((b + m) * 255.0) as u8]
}

/// A gradient cover with a diagonal band, coloured from the uri, for sample data.
fn sample(seed: &str, size: u32) -> image::RgbaImage {
    let h = seed.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32));
    let hue = (h % 360) as f32;
    let hue2 = ((h / 360) % 360) as f32;
    image::RgbaImage::from_fn(size, size, |x, y| {
        let t = (x + y) as f32 / (2 * size) as f32;
        let band = ((x as i32 - y as i32).abs() as f32 / size as f32) < 0.12;
        let [r, g, b] = if band { hsv(hue2, 0.35, 0.95) } else { hsv((hue + t * 50.0) % 360.0, 0.65, 0.35 + 0.5 * t) };
        image::Rgba([r, g, b, 255])
    })
}
