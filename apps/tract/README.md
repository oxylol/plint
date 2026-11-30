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
- `crates/english`: American English text front end: normalisation, phrasing, CMUdict with NRL
  letter-to-sound for the rest, weak forms, syllables (and hyphenated lyrics), allophones (flap,
  aspiration, dark l, syllabic n/l, glottal stop), Klatt's duration rules. `english-cli "a line"`.
- `crates/prosody`: the melody. Speech intonation (ToBI targets after Jilka, Möhler & Dogil, set to
  Ultron's measured pitch and pace), a loudness track, and the song format (`SONG.md`:
  `<sing tempo=90>Dai-sy(G3:3 E3:3)</sing>` inside a reply), all as tracks at 400 Hz.
  `prosody-cli "a line"`.
- `reference/`: builds the C++ at a pinned commit, with one oracle program per part that prints what
  the C++ computes. Only for the tests; nothing of it is shipped.
- `tools/`: `voice_stats.py` (pitch, range and pace of a WAV), `asr.py` (which words a recogniser
  hears, and the word error rate).

## Running the checks

```
apps/tract/reference/build.sh                       # once, and after a reboot only if /mnt/storage is gone
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target ~/.cargo/bin/cargo test -- --test-threads=3
/mnt/storage/plint/tract/asr/.venv/bin/python apps/tract/tools/asr.py file.wav="the words"
```

Use `~/.cargo/bin/cargo` (rustup's Rust); the one in /usr/bin is too old. Big things live on the
array in `/mnt/storage/plint/tract`: the C++ source and build, Cargo's target, the recogniser.

## Licence

GPL-3 (`LICENSE`), because the engine is VocalTractLab's. CMUdict is BSD-style
(`crates/english/lexicon/LICENSE`); the NRL letter-to-sound rules are public domain.
