//! The film's layer on the voice: what a studio puts on an actor to make him a machine, after
//! the throat. The throat's own sound is the dry signal; this makes the wet one from it, sample
//! for sample, so both can be sent side by side and compared.
//!
//! Four things, each with its level in `Settings`:
//! - **the close microphone**: an equaliser that brings the long-term spectrum to the actor's
//!   clips (`tools/timbre.py`): more around 350 Hz, less around 700 Hz. Fitted, not designed.
//! - **the twin**: a second voice a few cents lower and a few milliseconds late (a delay line
//!   read a little too slowly, two taps crossfaded), which is what "doubled" is;
//! - **the shell**: three short feedback delays, damped, fed with the voice above 300 Hz: a
//!   voice inside metal;
//! - **the room**: a few early reflections and a short tail.
//! Then a soft knee, and a gain that keeps the wet as loud as the dry, so the switch on the
//! page compares the sound and not the level.
//!
//! The actor's clips show no fixed delay of their own (their averaged cepstrum has no peak that
//! stays put), so the twin, the shell and the room are set by hand, lightly; only the equaliser
//! is measured.
//!
//! Streaming: `process` takes the dry samples in blocks of any size and gives as many wet ones;
//! the state carries over, so the blocks can be cut anywhere.

use std::f64::consts::PI;

/// The layer's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The equaliser: (centre Hz, gain dB, Q) of each bell.
    pub bells: Vec<(f64, f64, f64)>,
    /// The twin: cents below the voice, ms behind it at the least (it sweeps from there to 24 ms
    /// more, which keeps it a second voice and not an echo), level dB (against the voice).
    pub twin_cents: f64,
    pub twin_delay_ms: f64,
    pub twin_db: f64,
    /// The shell: its delays (ms), their feedback (0..1), the level dB.
    pub shell_ms: [f64; 3],
    pub shell_feedback: f64,
    pub shell_db: f64,
    /// The room: level dB and the tail's decay time (s to -60 dB).
    pub room_db: f64,
    pub room_decay_s: f64,
    /// The knee: input gain before tanh (1 is clean for speech at its usual level).
    pub drive: f64,
    /// The make-up gain, dB.
    pub gain_db: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            bells: vec![(360.0, 6.5, 1.8), (690.0, -6.0, 2.2)],
            twin_cents: 22.0,
            twin_delay_ms: 14.0,
            twin_db: -8.0,
            shell_ms: [2.93, 4.37, 6.11],
            shell_feedback: 0.62,
            shell_db: -17.0,
            room_db: -19.0,
            room_decay_s: 0.28,
            drive: 1.6,
            gain_db: -1.0,
        }
    }
}

/// A second-order filter (transposed direct form 2).
#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    /// A bell (Bristow-Johnson's peaking equaliser).
    fn bell(sr: f64, hz: f64, db: f64, q: f64) -> Biquad {
        let a = 10f64.powf(db / 40.0);
        let w = 2.0 * PI * hz / sr;
        let alpha = w.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Biquad {
            b0: (1.0 + alpha * a) / a0,
            b1: -2.0 * w.cos() / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: -2.0 * w.cos() / a0,
            a2: (1.0 - alpha / a) / a0,
            ..Default::default()
        }
    }

    fn highpass(sr: f64, hz: f64, q: f64) -> Biquad {
        let w = 2.0 * PI * hz / sr;
        let alpha = w.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Biquad {
            b0: (1.0 + w.cos()) / 2.0 / a0,
            b1: -(1.0 + w.cos()) / a0,
            b2: (1.0 + w.cos()) / 2.0 / a0,
            a1: -2.0 * w.cos() / a0,
            a2: (1.0 - alpha) / a0,
            ..Default::default()
        }
    }

    fn lowpass(sr: f64, hz: f64, q: f64) -> Biquad {
        let w = 2.0 * PI * hz / sr;
        let alpha = w.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Biquad {
            b0: (1.0 - w.cos()) / 2.0 / a0,
            b1: (1.0 - w.cos()) / a0,
            b2: (1.0 - w.cos()) / 2.0 / a0,
            a1: -2.0 * w.cos() / a0,
            a2: (1.0 - alpha) / a0,
            ..Default::default()
        }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// A ring of past samples.
#[derive(Clone, Debug)]
struct Delay {
    buf: Vec<f64>,
    pos: usize,
}

impl Delay {
    fn new(max_samples: usize) -> Delay {
        Delay { buf: vec![0.0; max_samples.max(2) + 2], pos: 0 }
    }

    #[inline]
    fn push(&mut self, x: f64) {
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
    }

    /// The sample pushed `d` pushes ago (1 is the last one), between samples by a straight line.
    #[inline]
    fn tap(&self, d: f64) -> f64 {
        let n = self.buf.len();
        let d = d.clamp(1.0, (n - 2) as f64);
        let i = d.floor();
        let u = d - i;
        let k = (self.pos + n - i as usize) % n;
        let k1 = (k + n - 1) % n;
        self.buf[k] * (1.0 - u) + self.buf[k1] * u
    }
}

/// A feedback delay with a one-pole damping in the loop.
#[derive(Clone, Debug)]
struct Comb {
    delay: Delay,
    len: f64,
    feedback: f64,
    damp: f64,
    low: f64,
}

impl Comb {
    fn new(len: f64, feedback: f64, damp: f64) -> Comb {
        Comb { delay: Delay::new(len.ceil() as usize + 2), len, feedback, damp, low: 0.0 }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.delay.tap(self.len);
        self.low = y + (self.low - y) * self.damp;
        self.delay.push(x + self.low * self.feedback);
        y
    }
}

/// An all-pass delay (the tail's diffusion).
#[derive(Clone, Debug)]
struct Allpass {
    delay: Delay,
    len: f64,
    g: f64,
}

impl Allpass {
    fn new(len: f64, g: f64) -> Allpass {
        Allpass { delay: Delay::new(len.ceil() as usize + 2), len, g }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let d = self.delay.tap(self.len);
        let v = x + self.g * d;
        self.delay.push(v);
        d - self.g * v
    }
}

/// The twin's window: the delay line is read at `rate` samples a sample, so the read point falls
/// behind by `1 - rate` a sample; two read points half a window apart, each faded out before it
/// jumps back.
const TWIN_WINDOW_MS: f64 = 24.0;
/// The early reflections: (ms, gain).
const REFLECTIONS: [(f64, f64); 5] = [(7.3, 0.50), (11.9, -0.38), (17.1, 0.31), (23.6, -0.24), (31.7, 0.17)];
/// The tail's four delays and two all-passes, ms.
const TAIL_COMBS_MS: [f64; 4] = [25.3, 29.7, 33.1, 37.9];
const TAIL_ALLPASS_MS: [f64; 2] = [5.0, 1.7];

/// The effect's state for one render.
pub struct Effect {
    s: Settings,
    sr: f64,
    bells: Vec<Biquad>,
    twin: Delay,
    twin_phase: f64,
    twin_low: Biquad,
    shell_in: Biquad,
    shell: Vec<Comb>,
    shell_out: Biquad,
    room_in: Delay,
    tail: Vec<Comb>,
    tail_ap: Vec<Allpass>,
    twin_gain: f64,
    shell_gain: f64,
    room_gain: f64,
    out_gain: f64,
}

impl Effect {
    /// The film's layer as it is set for Ultron.
    pub fn new(sample_rate: u32) -> Effect {
        Effect::with(sample_rate, Settings::default())
    }

    pub fn with(sample_rate: u32, s: Settings) -> Effect {
        let sr = sample_rate as f64;
        let ms = |t: f64| t * sr / 1000.0;
        let db = |d: f64| 10f64.powf(d / 20.0);
        let damp = (-2.0 * PI * 4200.0 / sr).exp();
        let shell = s.shell_ms.iter().map(|&t| Comb::new(ms(t), s.shell_feedback, damp)).collect();
        let tail = TAIL_COMBS_MS
            .iter()
            .map(|&t| {
                // The feedback that takes the delay's loop to -60 dB in room_decay_s.
                let g = 10f64.powf(-3.0 * (t / 1000.0) / s.room_decay_s.max(0.05));
                Comb::new(ms(t), g, (-2.0 * PI * 3000.0 / sr).exp())
            })
            .collect();
        Effect {
            bells: s.bells.iter().map(|&(hz, g, q)| Biquad::bell(sr, hz, g, q)).collect(),
            twin: Delay::new(ms(s.twin_delay_ms + TWIN_WINDOW_MS) as usize + 4),
            twin_phase: 0.0,
            twin_low: Biquad::lowpass(sr, 5000.0, 0.707),
            shell_in: Biquad::highpass(sr, 300.0, 0.707),
            shell,
            shell_out: Biquad::lowpass(sr, 6000.0, 0.707),
            room_in: Delay::new(ms(REFLECTIONS[REFLECTIONS.len() - 1].0) as usize + 4),
            tail,
            tail_ap: TAIL_ALLPASS_MS.iter().map(|&t| Allpass::new(ms(t), 0.5)).collect(),
            twin_gain: db(s.twin_db),
            shell_gain: db(s.shell_db),
            room_gain: db(s.room_db),
            out_gain: db(s.gain_db),
            sr,
            s,
        }
    }

    /// The wet samples of a dry block: `wet` is cleared and gets one sample per dry sample.
    pub fn process(&mut self, dry: &[f64], wet: &mut Vec<f64>) {
        wet.clear();
        wet.reserve(dry.len());
        let ms = self.sr / 1000.0;
        let window = TWIN_WINDOW_MS * ms;
        let base = self.s.twin_delay_ms * ms;
        // The read point falls behind by this much of the window a sample.
        let step = (1.0 - 2f64.powf(-self.s.twin_cents / 1200.0)) / window;
        for &x in dry {
            // The close microphone.
            let mut v = x;
            for b in &mut self.bells {
                v = b.run(v);
            }

            // The twin: two taps half a window apart, each loudest in the middle of its sweep.
            self.twin.push(v);
            let mut twin = 0.0;
            for k in 0..2 {
                let p = (self.twin_phase + 0.5 * k as f64).fract();
                let w = (PI * p).sin();
                twin += w * w * self.twin.tap(base + p * window);
            }
            self.twin_phase = (self.twin_phase + step).fract();
            let twin = self.twin_low.run(twin);

            // The shell.
            let fed = self.shell_in.run(v);
            let mut shell = 0.0;
            for c in &mut self.shell {
                shell += c.run(fed);
            }
            let shell = self.shell_out.run(shell) / self.shell.len().max(1) as f64;

            // The room: reflections of the voice, then their tail.
            self.room_in.push(v);
            let mut early = 0.0;
            for &(t, g) in &REFLECTIONS {
                early += g * self.room_in.tap(t * ms);
            }
            let mut tail = 0.0;
            for c in &mut self.tail {
                tail += c.run(early);
            }
            tail *= 0.25;
            for a in &mut self.tail_ap {
                tail = a.run(tail);
            }

            let sum = v + self.twin_gain * twin + self.shell_gain * shell + self.room_gain * (early + tail);
            // The knee: tanh, its slope 1 at rest.
            let d = self.s.drive.max(1e-6);
            wet.push(self.out_gain * (sum * d).tanh() / d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice_like(n: usize) -> Vec<f64> {
        // A buzz at 95 Hz with a few harmonics, switched on and off: enough to drive every part.
        (0..n)
            .map(|i| {
                let t = i as f64 / 44100.0;
                let on = if (t * 2.0).fract() < 0.7 { 1.0 } else { 0.0 };
                on * 0.2 * (1..20).map(|h| (2.0 * PI * 95.0 * h as f64 * t).sin() / h as f64).sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn one_wet_sample_per_dry_sample_whatever_the_blocks() {
        let dry = voice_like(44100);
        let mut whole = Vec::new();
        Effect::new(44100).process(&dry, &mut whole);
        assert_eq!(whole.len(), dry.len());
        let mut fx = Effect::new(44100);
        let (mut parts, mut block) = (Vec::new(), Vec::new());
        let mut at = 0;
        for size in [1usize, 110, 7, 4096, 333].iter().cycle() {
            if at >= dry.len() {
                break;
            }
            let end = (at + size).min(dry.len());
            fx.process(&dry[at..end], &mut block);
            assert_eq!(block.len(), end - at);
            parts.extend_from_slice(&block);
            at = end;
        }
        assert_eq!(parts, whole, "the blocks' borders are heard");
    }

    #[test]
    fn stays_in_range_and_dies_away() {
        let mut dry = voice_like(44100);
        for x in dry.iter_mut() {
            *x *= 5.0; // far too loud
        }
        dry.extend(std::iter::repeat(0.0).take(88200));
        let mut wet = Vec::new();
        Effect::new(44100).process(&dry, &mut wet);
        assert!(wet.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        let tail = &wet[wet.len() - 4410..];
        assert!(tail.iter().all(|x| x.abs() < 1e-4), "it rings on after two seconds of silence");
    }

    #[test]
    fn it_is_heard() {
        let dry = voice_like(44100);
        let mut wet = Vec::new();
        Effect::new(44100).process(&dry, &mut wet);
        let diff: f64 = dry.iter().zip(&wet).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / dry.len() as f64;
        let power: f64 = dry.iter().map(|a| a * a).sum::<f64>() / dry.len() as f64;
        assert!(diff > 0.01 * power, "the wet signal is the dry one");
    }
}
