//! Where librespot's decoded sound goes. On the stick: Android's AAudio through cpal, half a second
//! buffered. Elsewhere (Plint's tests): nowhere, paced in real time, so playback can be checked without a
//! speaker. Either way, `silent` (tests on the bedroom TV must be muted) sends zeros but still counts what
//! was decoded, and the log says how loud the music would have been (rms), proving it played.
use librespot_playback::audio_backend::{Sink, SinkError, SinkResult};
use librespot_playback::convert::Converter;
use librespot_playback::decoder::AudioPacket;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const RATE: u32 = 44_100;

/// Frames decoded but not yet heard (the stick's buffer).
static QUEUED: AtomicUsize = AtomicUsize::new(0);

/// How far the sound you hear is behind the position librespot reports, in ms: what waits in the buffer,
/// and a little for Android's own. Lyrics follow what is heard, not what was decoded.
pub fn sound_delay_ms() -> u32 {
    let own = if cfg!(target_os = "android") { 30 } else { 0 };
    (QUEUED.load(Ordering::Relaxed) as u64 * 1000 / RATE as u64) as u32 + own
}

/// Loudness bookkeeping shared by both outputs.
struct Meter {
    sum: f64,
    n: u64,
    frames: u64,
    since: Instant,
}

impl Meter {
    fn new() -> Self {
        Meter { sum: 0.0, n: 0, frames: 0, since: Instant::now() }
    }

    fn add(&mut self, s: &[f64], silent: bool) {
        for v in s {
            self.sum += v * v;
        }
        self.n += s.len() as u64;
        self.frames += s.len() as u64 / 2;
        if self.since.elapsed().as_secs() >= 5 {
            let rms = (self.sum / self.n.max(1) as f64).sqrt();
            log::info!("audio rms={rms:.4} frames={} silent={silent}", self.frames);
            self.sum = 0.0;
            self.n = 0;
            self.since = Instant::now();
        }
    }
}

pub fn sink(silent: bool) -> Box<dyn Sink> {
    #[cfg(target_os = "android")]
    {
        Box::new(android::CpalSink::new(silent))
    }
    #[cfg(not(target_os = "android"))]
    {
        Box::new(NullSink { silent, meter: Meter::new(), started: None, played: 0 })
    }
}

#[cfg(not(target_os = "android"))]
struct NullSink {
    silent: bool,
    meter: Meter,
    started: Option<Instant>,
    played: u64,
}

#[cfg(not(target_os = "android"))]
impl Sink for NullSink {
    fn start(&mut self) -> SinkResult<()> {
        self.started = Some(Instant::now());
        self.played = 0;
        Ok(())
    }

    fn stop(&mut self) -> SinkResult<()> {
        self.started = None;
        Ok(())
    }

    fn write(&mut self, packet: AudioPacket, _: &mut Converter) -> SinkResult<()> {
        let s = packet.samples().map_err(|e| SinkError::OnWrite(e.to_string()))?;
        self.meter.add(s, self.silent);
        self.played += s.len() as u64 / 2;
        // keep real time: sleep until this much sound would have been heard
        let start = *self.started.get_or_insert_with(Instant::now);
        let due = std::time::Duration::from_secs_f64(self.played as f64 / RATE as f64);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait.min(std::time::Duration::from_millis(500)));
        }
        Ok(())
    }
}

#[cfg(target_os = "android")]
mod android {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};

    type Buf = Arc<(Mutex<VecDeque<f32>>, Condvar)>;

    pub struct CpalSink {
        silent: bool,
        buf: Buf,
        stream: Option<cpal::Stream>,
        meter: Meter,
    }

    impl CpalSink {
        pub fn new(silent: bool) -> Self {
            CpalSink { silent, buf: Arc::default(), stream: None, meter: Meter::new() }
        }

        fn open(&mut self) -> SinkResult<()> {
            let dev = cpal::default_host().default_output_device().ok_or_else(|| SinkError::ConnectionRefused("no output".into()))?;
            let cfg = cpal::StreamConfig { channels: 2, sample_rate: RATE, buffer_size: cpal::BufferSize::Default };
            let buf = self.buf.clone();
            let silent = self.silent;
            let stream = dev
                .build_output_stream(
                    cfg,
                    move |out: &mut [f32], _| {
                        let (q, cv) = &*buf;
                        let mut q = q.lock().unwrap();
                        for o in out.iter_mut() {
                            let v = q.pop_front().unwrap_or(0.0);
                            *o = if silent { 0.0 } else { v };
                        }
                        QUEUED.store(q.len() / 2, Ordering::Relaxed);
                        cv.notify_all();
                    },
                    |e| log::error!("audio output: {e}"),
                    None,
                )
                .map_err(|e| SinkError::ConnectionRefused(e.to_string()))?;
            self.stream = Some(stream);
            Ok(())
        }
    }

    impl Sink for CpalSink {
        fn start(&mut self) -> SinkResult<()> {
            if self.stream.is_none() {
                self.open()?;
            }
            self.stream.as_ref().unwrap().play().map_err(|e| SinkError::OnWrite(e.to_string()))
        }

        fn stop(&mut self) -> SinkResult<()> {
            if let Some(s) = &self.stream {
                let _ = s.pause();
            }
            self.buf.0.lock().unwrap().clear();
            QUEUED.store(0, Ordering::Relaxed);
            Ok(())
        }

        fn write(&mut self, packet: AudioPacket, _: &mut Converter) -> SinkResult<()> {
            let s = packet.samples().map_err(|e| SinkError::OnWrite(e.to_string()))?;
            self.meter.add(s, self.silent);
            let (q, cv) = &*self.buf;
            let mut q = q.lock().unwrap();
            // hold at most half a second; wait while the output drains
            while q.len() > RATE as usize {
                let (g, _) = cv.wait_timeout(q, std::time::Duration::from_millis(200)).unwrap();
                q = g;
            }
            q.extend(s.iter().map(|v| *v as f32));
            QUEUED.store(q.len() / 2, Ordering::Relaxed);
            Ok(())
        }
    }
}
