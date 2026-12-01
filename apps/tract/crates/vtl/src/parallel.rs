// Synthesis on several threads, sample for sample the same as the sequential path (Plint's own,
// not a port of VocalTractLab).
//
// Synthesizer::add_tract() does two things for each frame (110 samples, about 2.5 ms): the
// geometry, VocalTract::calculate_all() and get_tube(), about two thirds of the time; and the
// acoustics, the glottis and the TdsModel sample by sample, which are sequential by nature. The
// geometry of a frame depends on the frames before it only through VocalTract::incisor_pos_cm:
// when the center line does not cross the upper incisors, calc_cross_sections() keeps the value
// of the frame before (and uses it for the minimum area around the incisors, and get_tube() puts
// it in the tube). Everything else that calculate_all() reads is set in the same call from the
// parameters and the anatomy: the parameters it rewrites (the clamped values, TRX, TRY, TBX, TBY,
// TS1-3, the limited values) are set anew from each frame, the intersection tiles are prepared
// anew (calc_surfaces() marks them stale), the surfaces, tongue ribs, outlines, center line and
// cross-sections are written in full before they are read; and get_tube() sets every part of the
// tube that the synthesis reads.
//
// So worker threads, each with its own clone of the vocal tract, compute the tubes of the frames
// ahead, each frame starting from a guess of the incisor position carried into it, and the calling
// thread runs the acoustics on the tubes in order (it computes the first two tubes itself, and more
// while it waits). A tube is exact when its frame set the incisor position itself (the value
// differs from the guess afterwards: a frame that does not set it leaves it as it was, bit for bit)
// or when the guess was the value actually carried; otherwise the calling thread computes the
// frame again, in order, with the carried value. The guess is the position of the latest frame
// known to have set it, so in a stretch of frames that keep it, only the first few are computed
// twice. Rayon is not needed: one queue of frames, a mutex and two condition variables.
//
// The models are left as the sequential path leaves them: the glottis, the TdsModel and the
// synthesizer went through the same calls; the vocal tract is calculated once more at the end
// with the last frame (and the incisor position carried into it).
//
// Two switches trade the last bits for speed, both off unless asked for (Options):
// - geometry_step n > 1: the vocal tract is calculated for every n-th frame only (and the first
//   and the last), and the tubes of the frames between are interpolated (Tube::interpolate, as
//   the synthesis does between two frames anyway). The glottis is still set every frame.
// - fast_solver: the TdsModel solves its equations with SolverType::LeavesFirst (tds.rs).

use crate::api::Vtl;
use crate::constants::SAMPLING_RATE;
use crate::glottis::{Glottis, MAX_CONTROL_PARAMS};
use crate::signal::double_to_int;
use crate::synthesizer::{GesturalParams, Lines, Synthesizer};
use crate::tds::TdsModel;
use crate::tube::Tube;
use crate::vocal_tract::VocalTract;
use std::ops::ControlFlow;
use std::sync::{Condvar, Mutex, MutexGuard};

const NUM_TRACT_PARAMS: usize = VocalTract::NUM_PARAMS;

/// One step of a synthesis: Synthesizer::add_tract() with these parameters and this number of
/// samples (none for the first frame after a reset, which only sets the initial state).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub tract_params: [f64; NUM_TRACT_PARAMS],
    /// The first glottis.base().control_param.len() are used.
    pub glottis_params: [f64; MAX_CONTROL_PARAMS],
    pub num_samples: i32,
}

impl Frame {
    /// A frame from the first NUM_PARAMS tract parameters and (up to MAX_CONTROL_PARAMS of) the
    /// glottis parameters.
    pub fn new(tract_params: &[f64], glottis_params: &[f64], num_samples: i32) -> Frame {
        let mut f = Frame { tract_params: [0.0; NUM_TRACT_PARAMS], glottis_params: [0.0; MAX_CONTROL_PARAMS], num_samples };
        f.tract_params.copy_from_slice(&tract_params[..NUM_TRACT_PARAMS]);
        let n = glottis_params.len().min(MAX_CONTROL_PARAMS);
        f.glottis_params[..n].copy_from_slice(&glottis_params[..n]);
        f
    }
}

/// Where the workers start the incisor position of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guess {
    /// The position of the latest frame known to have set it (the fewest frames computed twice).
    Latest,
    /// None (NaN): every frame that keeps the position of the frame before is computed twice.
    /// For the checks.
    Nothing,
}

/// How a synthesis uses the threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Threads in all, the calling one included (it runs the acoustics and computes tubes while
    /// it waits); 1 is the calling thread alone.
    pub threads: usize,
    /// How many frames the tubes may be ahead of the acoustics.
    pub window: usize,
    pub guess: Guess,
    /// 1: the vocal tract is calculated for every frame (the samples of the sequential path).
    /// n > 1: for every n-th frame, the tubes between interpolated (NOT the same samples; with
    /// 2, the tube moves in straight lines over 5 ms instead of 2.5 ms).
    pub geometry_step: usize,
    /// The acoustics solve their equations in another order (tds::SolverType::LeavesFirst)
    /// for the time of the synthesis: NOT the same samples (they differ from the last bits on).
    pub fast_solver: bool,
}

impl Options {
    pub fn threads(threads: usize) -> Options {
        Options { threads, window: 64, guess: Guess::Latest, geometry_step: 1, fast_solver: false }
    }

    /// The samples of the sequential path, to the last bit?
    pub fn is_exact(&self) -> bool {
        (self.geometry_step <= 1) && !self.fast_solver
    }
}

impl Default for Options {
    fn default() -> Self {
        Options::threads(default_threads())
    }
}

/// The default number of threads: the cores but one (the server runs other things), at least 1.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).saturating_sub(1).max(1)
}

/// The first frames, which the calling thread computes itself: the first samples need two, its
/// vocal tract is warm, and the workers' clones are not (their cores may still be idling, too).
pub const HEAD_FRAMES: usize = 2;

/// What a synthesis on several threads did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Frames synthesized.
    pub frames: usize,
    /// Frames computed again in order, because their tube was made from a wrong guess of the
    /// incisor position carried into them.
    pub recomputed: usize,
    /// Tubes the calling thread made: the first HEAD_FRAMES, and those it made while it waited
    /// (recomputations not counted).
    pub helped: usize,
    /// Frames whose tube was interpolated between its neighbours' (Options::geometry_step).
    pub interpolated: usize,
}

/// The tube of a frame, and the incisor position before (the guess) and after calculate_all().
struct Geometry {
    tube: Tube,
    guess: f64,
    incisor: f64,
}

impl Geometry {
    /// The frame set the incisor position itself: the tube does not depend on the guess.
    fn sets_incisor(&self) -> bool {
        self.incisor.to_bits() != self.guess.to_bits()
    }
}

/// add_tract()'s geometry, from the given incisor position.
fn geometry(vocal_tract: &mut VocalTract, tube: &mut Tube, tract_params: &[f64; NUM_TRACT_PARAMS], guess: f64) -> Geometry {
    for (p, &x) in vocal_tract.param.iter_mut().zip(tract_params) {
        p.x = x;
    }
    vocal_tract.incisor_pos_cm = guess;
    vocal_tract.calculate_all();
    vocal_tract.get_tube(tube);
    Geometry { tube: tube.clone(), guess, incisor: vocal_tract.incisor_pos_cm }
}

struct Inner {
    /// The next frame to compute.
    next: usize,
    /// The frames the acoustics have taken.
    consumed: usize,
    /// The incisor position carried into frame `consumed`.
    carry: f64,
    /// The computed tubes not yet taken: frame i in slots[i % window].
    slots: Vec<Option<Geometry>>,
    stop: bool,
    failed: bool,
}

struct Shared {
    inner: Mutex<Inner>,
    /// A tube was computed (the acoustics wait for it).
    published: Condvar,
    /// The acoustics took a frame, or the synthesis stops (the workers wait for it).
    space: Condvar,
    window: usize,
    guess: Guess,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The guess of the incisor position carried into frame k.
    fn guess(&self, s: &Inner, k: usize) -> f64 {
        match self.guess {
            Guess::Nothing => f64::NAN,
            Guess::Latest => {
                for j in (s.consumed..k).rev() {
                    if let Some(g) = &s.slots[j % self.window] {
                        if g.sets_incisor() {
                            return g.incisor;
                        }
                    }
                }
                s.carry
            }
        }
    }

    /// The next frame for a worker and its guess; None when there is none left.
    fn claim(&self, n: usize) -> Option<(usize, f64)> {
        let mut s = self.lock();
        loop {
            if s.stop || s.next >= n {
                return None;
            }
            if s.next < s.consumed + self.window {
                break;
            }
            s = self.space.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let k = s.next;
        s.next += 1;
        Some((k, self.guess(&s, k)))
    }

    fn publish(&self, k: usize, g: Geometry) {
        self.lock().slots[k % self.window] = Some(g);
        self.published.notify_one();
    }

    /// The tube of key frame k for the acoustics; the calling thread computes the next key frames
    /// itself while it waits.
    fn take(
        &self,
        k: usize,
        frames: &[Frame],
        keys: &[usize],
        vocal_tract: &mut VocalTract,
        tube: &mut Tube,
        stats: &mut Stats,
    ) -> Geometry {
        let mut s = self.lock();
        loop {
            if s.failed {
                drop(s);
                panic!("a thread of the synthesis panicked");
            }
            if let Some(g) = s.slots[k % self.window].take() {
                return g;
            }
            if s.next < keys.len() && s.next < s.consumed + self.window {
                let j = s.next;
                s.next += 1;
                let guess = self.guess(&s, j);
                drop(s);
                let g = geometry(vocal_tract, tube, &frames[keys[j]].tract_params, guess);
                stats.helped += 1;
                s = self.lock();
                s.slots[j % self.window] = Some(g);
                continue;
            }
            s = self.published.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Frame k is taken, and `carry` is the incisor position after it.
    fn consumed(&self, k: usize, carry: f64) {
        let mut s = self.lock();
        s.consumed = k + 1;
        s.carry = carry;
        drop(s);
        self.space.notify_all();
    }

    fn stop(&self, failed: bool) {
        let mut s = self.lock();
        s.stop = true;
        s.failed |= failed;
        drop(s);
        self.space.notify_all();
        self.published.notify_all();
    }
}

/// Stops the workers when the acoustics end (or panic).
struct StopOnDrop<'a>(&'a Shared);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.stop(false);
    }
}

/// Tells the acoustics when a worker panics.
struct FailOnPanic<'a>(&'a Shared);

impl Drop for FailOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop(true);
        }
    }
}

/// As `for f in frames { synth.add_tract(glottis, vocal_tract, tds_model, &f.glottis_params,
/// &f.tract_params, f.num_samples, &mut part) }`, on options.threads threads, with the samples of
/// each frame that makes some given to the sink as soon as they are made (the same samples, and
/// the models left in the same state, unless the options say otherwise). The sink can stop the
/// synthesis (ControlFlow::Break): the models are then left as after the frame of the last
/// samples it got.
pub fn synthesize_frames(
    synth: &mut Synthesizer,
    glottis: &mut dyn Glottis,
    vocal_tract: &mut VocalTract,
    tds_model: &mut TdsModel,
    frames: &[Frame],
    options: &Options,
    sink: &mut dyn FnMut(&[f64]) -> ControlFlow<()>,
) -> Stats {
    if !options.fast_solver {
        return synthesize_frames_with(synth, glottis, vocal_tract, tds_model, frames, options, sink);
    }
    let solver_type = tds_model.options.solver_type;
    tds_model.options.solver_type = crate::tds::SolverType::LeavesFirst;
    let stats = synthesize_frames_with(synth, glottis, vocal_tract, tds_model, frames, options, sink);
    tds_model.options.solver_type = solver_type;
    stats
}

/// The frames whose vocal tract is calculated: all of them, or with a geometry step n > 1 the
/// first, every n-th after it, and the last.
fn key_frames(num_frames: usize, geometry_step: usize) -> Vec<usize> {
    let step = geometry_step.max(1);
    let mut keys: Vec<usize> = (0..num_frames).step_by(step).collect();
    if keys.last().is_some_and(|&k| k != num_frames - 1) {
        keys.push(num_frames - 1);
    }
    keys
}

fn synthesize_frames_with(
    synth: &mut Synthesizer,
    glottis: &mut dyn Glottis,
    vocal_tract: &mut VocalTract,
    tds_model: &mut TdsModel,
    frames: &[Frame],
    options: &Options,
    sink: &mut dyn FnMut(&[f64]) -> ControlFlow<()>,
) -> Stats {
    let mut stats = Stats::default();
    if frames.is_empty() {
        return stats;
    }
    // The geometry is that of the key frames (all frames, unless options.geometry_step > 1):
    // the workers, the window, the guesses and the carried incisor position count in them.
    let keys = key_frames(frames.len(), options.geometry_step);
    let keys = &keys[..];
    let window = options.window.max(1);
    let head = HEAD_FRAMES.min(keys.len());
    let workers = (options.threads.max(1) - 1).min(keys.len() - head);
    let shared = Shared {
        inner: Mutex::new(Inner {
            next: head,
            consumed: 0,
            carry: vocal_tract.incisor_pos_cm,
            slots: (0..window).map(|_| None).collect(),
            stop: false,
            failed: false,
        }),
        published: Condvar::new(),
        space: Condvar::new(),
        window,
        guess: options.guess,
    };
    // The workers clone the vocal tract in their own threads.
    let template = (workers > 0).then(|| vocal_tract.clone());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (shared, template) = (&shared, template.as_ref().unwrap());
            scope.spawn(move || {
                let _fail = FailOnPanic(shared);
                let mut vt = template.clone();
                let mut tube = Tube::new();
                while let Some((j, guess)) = shared.claim(keys.len()) {
                    let g = geometry(&mut vt, &mut tube, &frames[keys[j]].tract_params, guess);
                    shared.publish(j, g);
                }
            });
        }
        let _stop = StopOnDrop(&shared);

        let mut main_tube = Tube::new();
        let mut part = Vec::new();
        let mut carry = vocal_tract.incisor_pos_cm;
        // The last key frame taken: its number among the key frames, the incisor position
        // carried into it, its tube, and whether the vocal tract holds its state.
        let mut last: Option<(usize, f64, Tube, bool)> = None;
        // The key frame after `last`, taken early for the frames between the two.
        let mut ahead: Option<Tube> = None;
        let mut between = Tube::new();
        // The next key frame to take.
        let mut j = 0;

        // Takes key frame j in order: its tube and whether the vocal tract holds its state.
        let mut take = |j: usize, carry: &mut f64, vocal_tract: &mut VocalTract, stats: &mut Stats| -> (f64, Tube, bool) {
            let tract_params = &frames[keys[j]].tract_params;
            let mut g;
            let holds_state;
            if j < head {
                g = geometry(vocal_tract, &mut main_tube, tract_params, *carry);
                stats.helped += 1;
                holds_state = true;
            } else {
                g = shared.take(j, frames, keys, vocal_tract, &mut main_tube, stats);
                holds_state = !g.sets_incisor() && g.guess.to_bits() != carry.to_bits();
                if holds_state {
                    g = geometry(vocal_tract, &mut main_tube, tract_params, *carry);
                    stats.recomputed += 1;
                }
            }
            let carried_in = *carry;
            *carry = g.incisor;
            shared.consumed(j, *carry);
            (carried_in, g.tube, holds_state)
        };

        for (k, frame) in frames.iter().enumerate() {
            let tube: &Tube = if keys[j] == k {
                // A key frame: its own tube (taken already for the frames before it, or now).
                let (carried_in, tube, holds_state) = match ahead.take() {
                    Some(tube) => {
                        let (_, carried_in, _, holds_state) = last.take().unwrap();
                        (carried_in, tube, holds_state)
                    }
                    None => take(j, &mut carry, vocal_tract, &mut stats),
                };
                last = Some((j, carried_in, tube, holds_state));
                j += 1;
                &last.as_ref().unwrap().2
            } else {
                // Between the key frames j - 1 and j: on the straight line between their tubes.
                // (`last` is then key frame j - 1 with the state of key frame j.)
                let left_tube = if ahead.is_none() {
                    let (_, _, left_tube, _) = last.take().unwrap();
                    let (carried_in, tube, holds_state) = take(j, &mut carry, vocal_tract, &mut stats);
                    ahead = Some(tube);
                    last = Some((j, carried_in, left_tube, holds_state));
                    &last.as_ref().unwrap().2
                } else {
                    &last.as_ref().unwrap().2
                };
                let (a, b) = (keys[j - 1], keys[j]);
                between.interpolate(left_tube, ahead.as_ref().unwrap(), (k - a) as f64 / (b - a) as f64);
                stats.interpolated += 1;
                &between
            };

            part.clear();
            synth.add_tube(glottis, tds_model, &frame.glottis_params, tube, frame.num_samples, &mut part);
            stats.frames += 1;
            if !part.is_empty() && sink(&part).is_break() {
                break;
            }
        }

        // Leave the vocal tract and the synthesizer's tube as add_tract() leaves them (with a
        // geometry step: as after the last key frame taken).
        if let Some((j, carried_in, tube, holds_state)) = last {
            if !holds_state {
                geometry(vocal_tract, &mut main_tube, &frames[keys[j]].tract_params, carried_in);
            }
            synth.set_tract_tube(ahead.as_ref().unwrap_or(&tube));
        }
    });
    stats
}

// ****************************************************************************
// The synthesis functions of Synthesizer and the API, on several threads.
// ****************************************************************************

impl Synthesizer {
    /// synthesize_gestural_score() on options.threads threads: the same samples.
    pub fn synthesize_gestural_score_parallel(
        gestural_score: &mut dyn GesturalParams,
        tds_model: &mut TdsModel,
        audio: &mut Vec<f64>,
        enable_console_output: bool,
        options: &Options,
    ) -> Stats {
        audio.clear();
        Synthesizer::stream_gestural_score(gestural_score, tds_model, enable_console_output, options, &mut |part| {
            audio.extend_from_slice(part);
            ControlFlow::Continue(())
        })
    }

    /// synthesize_gestural_score() on options.threads threads, with the samples given to the sink
    /// in blocks of NUM_CHUNCK_SAMPLES as soon as they are made. The sink can stop the synthesis.
    pub fn stream_gestural_score(
        gestural_score: &mut dyn GesturalParams,
        tds_model: &mut TdsModel,
        enable_console_output: bool,
        options: &Options,
        sink: &mut dyn FnMut(&[f64]) -> ControlFlow<()>,
    ) -> Stats {
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let score_length_pt = gestural_score.get_duration_pt();
        let num_chunks = (score_length_pt / Synthesizer::NUM_CHUNCK_SAMPLES) + 1;

        let mut synth = Synthesizer::new();

        // Save the current state of the glottis and the vocal tract.
        let (glottis, vocal_tract) = gestural_score.models();
        glottis.store_control_params();
        vocal_tract.store_control_params();

        // Important: Calc. the parameter curves from the gestural score.
        gestural_score.calc_curves();

        synth.init(gestural_score.models().0, tds_model);

        if enable_console_output {
            print!("Synthesis of gestural score startet ");
        }

        // The parameters right at the beginning, then every NUM_CHUNCK_SAMPLES.
        let mut frames = Vec::with_capacity(num_chunks as usize + 1);
        gestural_score.get_params(0.0, &mut tract_params, &mut glottis_params);
        frames.push(Frame { tract_params, glottis_params, num_samples: 0 });
        for i in 1..=num_chunks {
            let pos_s = (i as f64 * Synthesizer::NUM_CHUNCK_SAMPLES as f64) / SAMPLING_RATE as f64;
            gestural_score.get_params(pos_s, &mut tract_params, &mut glottis_params);
            frames.push(Frame { tract_params, glottis_params, num_samples: Synthesizer::NUM_CHUNCK_SAMPLES });
        }

        let mut i = 0;
        let (glottis, vocal_tract) = gestural_score.models();
        let stats = synthesize_frames(&mut synth, glottis, vocal_tract, tds_model, &frames, options, &mut |part| {
            i += 1;
            if ((i & 63) == 0) && enable_console_output {
                print!(".");
            }
            sink(part)
        });

        if enable_console_output {
            println!(" finished.");
        }

        // Restore the current state of the glottis and the vocal tract.
        let (glottis, vocal_tract) = gestural_score.models();
        glottis.restore_control_params();
        vocal_tract.restore_control_params();
        stats
    }

    /// synthesize_tract_sequence() on options.threads threads: the same samples, the same
    /// messages and result.
    pub fn synthesize_tract_sequence_parallel(
        file_name: &str,
        glottis: &mut dyn Glottis,
        vocal_tract: &mut VocalTract,
        tds_model: &mut TdsModel,
        audio: &mut Vec<f64>,
        options: &Options,
    ) -> bool {
        // Open the file.
        let Ok(data) = std::fs::read(file_name) else {
            println!("Error in synthesizeTractSequence(): File could not be opened.");
            return false;
        };
        let mut file = Lines::new(&data);

        // Save the current state of the glottis and the vocal tract.
        glottis.store_control_params();
        vocal_tract.store_control_params();

        // Read the six comment lines, the type of the glottis model, and the number of states.
        for _ in 0..6 {
            file.getline();
        }

        // Read the type of glottis model.
        // C++: here and below the early returns leave the stored control params stored.
        if file.getline() != glottis.get_name().as_bytes() {
            println!("Error in synthesizeTractSequence(): The selected glottis model does not correspond to the one used in the file.");
            return false;
        }

        // Read the number of states.
        let mut temp = [0.0];
        if !Synthesizer::parse_text_line(file.getline(), 1, &mut temp) {
            println!("Error in synthesizeTractSequence(): Invalid number of states.");
            return false;
        }

        let num_states = double_to_int(temp[0]);

        // The states up to the first that cannot be read.
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let num_glottis_params = glottis.base().control_param.len();
        let mut state_ok = true;
        let mut frames = Vec::new();

        let mut i = 0;
        while (i < num_states) && state_ok {
            let glottis_params_ok = Synthesizer::parse_text_line(file.getline(), num_glottis_params, &mut glottis_params);
            let tract_params_ok = Synthesizer::parse_text_line(file.getline(), NUM_TRACT_PARAMS, &mut tract_params);

            if glottis_params_ok && tract_params_ok {
                frames.push(Frame { tract_params, glottis_params, num_samples: Synthesizer::NUM_CHUNCK_SAMPLES });
            } else {
                state_ok = false;
            }
            i += 1;
        }

        // Generate the audio signal.
        let mut synth = Synthesizer::new();
        synth.init(glottis, tds_model);
        audio.clear();
        synthesize_frames(&mut synth, glottis, vocal_tract, tds_model, &frames, options, &mut |part| {
            audio.extend_from_slice(part);
            ControlFlow::Continue(())
        });

        // Restore the previous state of the vocal tract and glottis.
        glottis.restore_control_params();
        vocal_tract.restore_control_params();

        if state_ok {
            println!("The tract sequence was synthesized with {num_states} states.");
            true
        } else {
            println!("Error: The tract sequence file was corrupted.");
            false
        }
    }
}

impl Vtl {
    /// synth_block() on options.threads threads: the same samples.
    pub fn synth_block_parallel(
        &mut self,
        tract_params: &[f64],
        glottis_params: &[f64],
        num_frames: i32,
        frame_step_samples: i32,
        enable_console_output: bool,
        options: &Options,
    ) -> Vec<f64> {
        if frame_step_samples < 1 {
            // No samples to make (and the C++'s odd cases): the sequential path.
            return self.synth_block(tract_params, glottis_params, num_frames, frame_step_samples, enable_console_output);
        }
        let num_glottis_params = self.selected_glottis().base().control_param.len();
        let mut audio = vec![0.0; ((num_frames - 1) * frame_step_samples).max(0) as usize];

        if enable_console_output {
            print!("Block synthesis in progress ...");
        }

        self.synthesis_reset();

        let frames: Vec<Frame> = (0..num_frames.max(0) as usize)
            .map(|i| {
                let n = if i == 0 { 0 } else { frame_step_samples };
                Frame::new(&tract_params[i * NUM_TRACT_PARAMS..], &glottis_params[i * num_glottis_params..], n)
            })
            .collect();

        if enable_console_output && !frames.is_empty() {
            print!(".");
        }
        let mut i = 0;
        let mut sample_pos = 0;
        let g = &mut *self.glottis[self.selected_glottis];
        synthesize_frames(&mut self.synthesizer, g, &mut self.vocal_tract, &mut self.tds_model, &frames, options, &mut |part| {
            audio[sample_pos..sample_pos + part.len()].copy_from_slice(part);
            sample_pos += part.len();
            i += 1;
            if enable_console_output && (i % 20) == 0 {
                print!(".");
            }
            ControlFlow::Continue(())
        });

        if enable_console_output {
            println!(" finished");
        }

        audio
    }

    /// tract_sequence_to_audio() on options.threads threads: the same samples.
    pub fn tract_sequence_to_audio_parallel(
        &mut self,
        tract_sequence_file_name: &str,
        wav_file_name: &str,
        options: &Options,
    ) -> Result<Vec<f64>, i32> {
        let mut audio_vector = Vec::new();

        let g = &mut *self.glottis[self.selected_glottis];
        let ok = Synthesizer::synthesize_tract_sequence_parallel(
            tract_sequence_file_name,
            g,
            &mut self.vocal_tract,
            &mut self.tds_model,
            &mut audio_vector,
            options,
        );

        if !ok {
            println!("Error in vtlTractSequenceToAudio(): Synthesis of the tract sequence file failed.");
            return Err(2);
        }

        // Save the result as WAV file (if the file name is not empty).
        if !wav_file_name.is_empty() && !Vtl::save_wav(&audio_vector, wav_file_name) {
            println!("Error in vtlTractSequenceToAudio(): The WAV file could not be saved!");
            return Err(3);
        }

        Ok(audio_vector)
    }

    /// gestural_score_to_audio() on options.threads threads: the same samples.
    pub fn gestural_score_to_audio_parallel(
        &mut self,
        ges_file_name: &str,
        wav_file_name: &str,
        enable_console_output: bool,
        options: &Options,
    ) -> Result<Vec<f64>, i32> {
        let k = self.selected_glottis;
        let mut gestural_score = Vtl::load_gestural_score(
            &mut self.vocal_tract,
            &mut *self.glottis[k],
            ges_file_name,
            "vtlGesturalScoreToAudio()",
        )?;
        Vtl::gestural_score_to_audio_with_parallel(
            &mut gestural_score,
            &mut self.tds_model,
            wav_file_name,
            enable_console_output,
            options,
        )
    }

    /// gestural_score_to_audio_with() on options.threads threads: the same samples.
    pub fn gestural_score_to_audio_with_parallel(
        gestural_score: &mut dyn GesturalParams,
        tds_model: &mut TdsModel,
        wav_file_name: &str,
        enable_console_output: bool,
        options: &Options,
    ) -> Result<Vec<f64>, i32> {
        // Important !!!
        gestural_score.calc_curves();

        // Do the actual synthesis.
        let mut audio_vector = Vec::new();
        Synthesizer::synthesize_gestural_score_parallel(
            gestural_score,
            tds_model,
            &mut audio_vector,
            enable_console_output,
            options,
        );

        // Save the result as WAV file (if the name is not an empty string).
        if !wav_file_name.is_empty() && !Vtl::save_wav(&audio_vector, wav_file_name) {
            println!("Error in vtlGesturalScoreToAudio(): The WAV file could not be saved!");
            return Err(4);
        }

        Ok(audio_vector)
    }
}
