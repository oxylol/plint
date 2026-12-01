# Tract

A voice for Ultron made by a simulated throat: lungs, vocal folds, tongue, jaw, lips and nose move,
and the sound comes out of the physics. No recorded samples, no neural net. Filip asked for it on
2026-11-30: "a chimera/vocaltractlab thing for Ultron's voice", in Rust, speaking English and able
to sing; from scratch, the older Chimera fork (`apps/chimera`) is not used.

His choices: port VocalTractLab to Rust first, checked sample by sample against its own C++; then
English and singing; its own page first, Ultron later; as near his film voice as it gets (low male,
his pitch, pace and melody), knowing it stays synthetic; Ultron sings in talk, so the page takes the
same song format.

## Parts

- `crates/vtl`: VocalTractLab (Peter Birkholz, GPL-3), ported to Rust. Same arithmetic in the same
  order: 120 tests compare it with the C++ to the last bit, whole sentences included. How the port
  was done and the rules for touching it: `PORTING.md`.
- `crates/vtl/src/parallel.rs` (Plint's own): gestural scores, tract sequences and vtlSynthBlock on
  several threads, the same samples to the last bit, and streamed in blocks of 110 samples (2.5 ms)
  as they are made. Workers compute the vocal tract shapes ahead; the calling thread runs the
  acoustics, which cannot be split. Threads default to the cores but one. Two switches in its
  `Options` give up the last bits for speed, both off unless asked for: `fast_solver` (the
  acoustics' equations solved in another order; the difference is 130 dB and more below the
  signal) and `geometry_step` (the vocal tract for every n-th frame only; audibly close, not
  sample for sample). `voice` reads them from `TRACT_FAST_SOLVER=1` and `TRACT_GEOMETRY_STEP=2`;
  what each gains and costs is in the Speed section of `crates/voice/LISTEN.md`.
- `crates/english`: American English text front end: normalisation, phrasing, CMUdict with NRL
  letter-to-sound for the rest, weak forms, syllables (and hyphenated lyrics), allophones (flap,
  aspiration, dark l, syllabic n/l, glottal stop), Klatt's duration rules. `english-cli "a line"`.
- `crates/prosody`: the melody. Speech intonation (ToBI targets after Jilka, Möhler & Dogil, set to
  Ultron's measured pitch and pace), a loudness track, and the song format (`SONG.md`:
  `<sing tempo=90>Dai-sy(G3:3 E3:3)</sing>` inside a reply), all as tracks at 400 Hz.
  `prosody-cli "a line"`.
- `crates/voice`: the vocal tract shapes English needs, fitted to measured formants of American
  men and added to JD3 in `speaker/tract.speaker` (`fit_shapes` makes it again); `SHAPES.md` has
  the sources, the results and which shapes and gestures make each English phone. And the voice
  itself: `score.rs` turns prosody's timed phones into an English gestural score (VTL's own
  builder's rules where they are not German), `render.rs` cuts a reply at its pauses, builds a
  score per stretch, replaces F0 with prosody's track and scales the lung pressure with its
  loudness, and synthesises on several threads as it streams. `Voice::render` /
  `render_stream` / `plan` is the interface; `say "text" -o out.wav` the command line.
  `LISTEN.md`: the recogniser's word error rates and what each change did, pitch and pace, the
  singing, the speed. Who speaks is a `Character`: `Voice::load` gives Ultron (the throat 6%
  longer, the folds softer, huskier and less regular: his voice quality), `Character::plain()`
  the speaker as fitted. `effect.rs` is the film's layer on top (an equaliser fitted to the
  actor's clips, a second voice, a metal shell, a room), made beside the dry signal sample for
  sample. `ULTRON.md`: how both were set against the actor's clips, and the numbers.
- `crates/serve` (`tract-serve`): the page and the voice over HTTP, std only. `POST /api/say`
  `{text, rate?, pitch?, effect?}` gives the WAV (16-bit, 44.1 kHz, mono; render time and length in
  the `X-Tract-Render-Ms` and `X-Tract-Audio-Ms` headers): the throat with the film's layer
  (`voice::effect`) on it, or the throat alone with `"effect": false`. `POST /api/say?stream=1` gives
  the render as it is made, which is what the page plays: chunked, first a line of JSON with the plan
  (phones, f0 at 400 Hz, the length, how many frames follow), sent before any synthesis; then those
  frames as 16-bit little-endian stereo, LEFT the throat alone and RIGHT with the effect, in pieces
  of 20 ms as each is made; then a line of JSON with the render's times. A stream is refused before
  its first byte like any answer; one that fails halfway ends short of its frames and without its
  last line; a client that leaves stops the render and frees its place. `?plan=1` gives one whole
  render as JSON, the plan with the WAV in base64; `POST /api/plan` the plan alone;
  `POST /v1/audio/speech` `{input, voice?, response_format?, speed?, effect?}` is VoiceStudio's
  route, for Ultron; `GET /health`. Texts up to 1000 characters; errors are JSON `{error, line?,
  column?}` (400 with the place for a song that cannot be sung). One render at a time (`TRACT_JOBS`)
  on three threads (`TRACT_THREADS`), a stream keeping its place until it ends; four wait, the rest
  get a 503. The routes in full: `src/app.rs`. Its feature `standin` (for the tests; `voice` is the
  default) hums the planned pitch instead of the real voice, in the same blocks, with a 1 kHz tone
  as its "effect", and can be made slow, to stall or to fail by marks in the text
  (`src/standin.rs`); `build.sh` builds `voice` into `deploy/` for the `tract` stack.
- `site/`: the page (`tract.$DOMAIN`), looked after by `theme/apps/tract.css`: a box, SPEAK, four
  examples, the song format folded, and the result: the pitch line with the words at once, the
  sound through Web Audio while the rest is still being made (it starts when what has arrived will
  stay ahead of the play head: about 0.2 s after the first of it when the render is faster than
  real time, later by just what is needed when it is slower; if it runs dry all the same it fades,
  waits and goes on), play and pause, a tap on the pitch line to jump, the EFFECT switch (the
  stream's two channels through two gains, so it flips at once and is remembered), the WAV of what
  the switch says, the time to the first sound and the render's time, and the renders of this
  visit. `test/page.js` checks it in a browser.
- `reference/`: builds the C++ at a pinned commit, with one oracle program per part that prints what
  the C++ computes. Only for the tests; nothing of it is shipped.
- `tools/`: `timbre.py` (a voice's colour against the actor's clips: spectrum, voice quality),
  `voice_stats.py` (pitch, range and pace of a WAV), `asr.py` (which words a recogniser
  hears, and the word error rate), `listen.sh` and `wer_sets.py` (the listening sets, rendered
  and scored), `sing_check.py` (a song's notes and onsets), `phone_stats.py` (each phone of a
  render in numbers).

## Running the checks

```
apps/tract/reference/build.sh                       # once, and after a reboot only if /mnt/storage is gone
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target ~/.cargo/bin/cargo test -- --test-threads=3
# speed on 1-4 threads (seconds of computing per second of audio, time to the first block):
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target ~/.cargo/bin/cargo test --release -p vtl --test parallel -- --ignored --nocapture
# where a render's time goes, stage by stage, each with a hash of its bits (the head of the file says how):
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-say ~/.cargo/bin/cargo run --release -p voice --example speed -- render "There are no strings on me." 3
/mnt/storage/plint/tract/asr/.venv/bin/python apps/tract/tools/asr.py file.wav="the words"
# speak, and the listening sets (crates/voice/LISTEN.md):
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-say ~/.cargo/bin/cargo build --release -p voice --bins
/mnt/storage/plint/tract/target-say/release/say "There are no strings on me." -o out.wav
apps/tract/tools/listen.sh /tmp/listen
# the server, against the stand-in voice (without the two flags: the real one, and fewer tests),
# and the page in a browser (the head of test/page.js says how):
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-serve ~/.cargo/bin/cargo test -p tract-serve --no-default-features --features standin
# build what the stack runs, then restart it:
apps/tract/build.sh && plint restart tract
```

Use `~/.cargo/bin/cargo` (rustup's Rust); the one in /usr/bin is too old. Big things live on the
array in `/mnt/storage/plint/tract`: the C++ source and build, Cargo's target, the recogniser.

## Licence

GPL-3 (`LICENSE`), because the engine is VocalTractLab's. CMUdict is BSD-style
(`crates/english/lexicon/LICENSE`); the NRL letter-to-sound rules are public domain.
