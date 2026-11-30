# Porting VocalTractLab to Rust

Filip chose (2026-11-30) to port VocalTractLab's C++ backend to Rust first, checked sample by sample
against VocalTractLab's own output, and only then to add English and singing. This file is the
brief for every part of that port.

## The rule: faithful first

- Same algorithm, same arithmetic in the same order, same types (`double` → `f64`, `float` → `f32`,
  `int` → `i32`). The tests ask for the C++ result to the last bit wherever that is possible, and
  within 1e-12 (relative) where it is not; any looser tolerance is explained in the test.
- No improvements during the port, however tempting (a faster solver, a fixed bug). Note them in a
  `// C++:` comment and in your report; they are made later, one at a time, with a check.
- Keep VocalTractLab's names, in Rust style (`getCrossProfiles` → `get_cross_profiles`,
  `NUM_ARTICULATORS` stays), so a reader can go between the two. Each file starts with
  `// Port of <File>.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).`
- Comments: keep the C++ comments that explain the physics or a non-obvious step; drop the
  decorative ones. No essays.
- No `unsafe`. Dependencies only when there is no reasonable way without (ask the lead first);
  `roxmltree` for XML is fine.

## Numbers that must round the same

- `sin cos tan exp log pow sqrt atan2 …` in Rust's `f64` call the same glibc libm as the C++: use
  them. C++ `pow(x, 2)` is `pow(double, double)`: write `x.powf(2.0)`, never `powi` (it rounds
  differently). `x*x` stays `x*x`.
- No `mul_add`. Keep `(a + b) + c` grouping as the C++ has it; C++ evaluates left to right.
- `(int)x` truncates toward zero: `x as i32`. `abs()` on an `int`, `fabs()` on a double.
- Integer division and `%` behave the same in Rust for i32.
- `float` literals and `float` variables in the C++ stay `f32`, converted where the C++ converts.
- `std::mt19937` and `std::normal_distribution` (libstdc++) are ported exactly, including
  libstdc++'s `generate_canonical` and the polar method with its cached second value.
- LLVM rewrites `2.0_f64.powf(x)` (a power-of-two base) into `exp2(x)`, which rounds differently
  from glibc's `pow`: wrap the base in `std::hint::black_box`. Check any constant base the same way.
- `std::complex<double>` is `signal::ComplexValue`, which does what GCC does (`__muldc3`, `__divdc3`,
  `cexp`). Add what you need there the same way (glibc `csqrt`, `csinh`, `ccosh` …).
- Conversions to `int`/`short` that can be out of range: `signal::double_to_int`/`double_to_short`
  (x86 behaviour), not `as` (which saturates).
- `rand()` is glibc's `random()` (TYPE_3 additive feedback); port it exactly if a part uses it.
- `M_PI` and VocalTractLab's own constants are in `constants.rs`.

## The C++ reference and the oracles

- `reference/build.sh` builds VocalTractLab at the pinned commit into `/mnt/storage/plint/tract`
  (`vtl-src`, `vtl-build/obj`, `vtl-build/bin`). Read the C++ there: `vtl-src/src/VocalTractLabBackend`
  and `vtl-src/include/VocalTractLabBackend`. Never edit it.
- Each part has its own oracle: `reference/oracle/<part>.cpp`, a small C++ program with its own
  `main` that runs the C++ code on given input and prints the numbers with `%.17g` (exact round trip).
  `reference/build.sh <part>` builds it to `vtl-build/bin/<part>`. To read private members,
  put `#define private public` and `#define protected public` before the includes.
- Tests are in `crates/vtl/tests/<part>.rs` and use `tests/common/mod.rs`: `oracle(name, args)`,
  `numbers(text)`, `assert_close(what, got, want, tol)`, `speaker_file()` (JD3.speaker),
  `vtl_file("examples/apfelsine.seg")`, `scratch(name)` for files. A missing oracle fails a test;
  it never skips.
- Test many inputs, not one: every shape in JD3.speaker, random parameter sets from a fixed seed,
  edge values (closed tract, zero area, minimum and maximum of every parameter).

## Building

- Use `~/.cargo/bin/cargo` (Rust 1.100). The `cargo` in /usr/bin is 1.75 and too old.
- Set `CARGO_TARGET_DIR` to `/mnt/storage/plint/tract/target-<your part>` (the root disk is small).
- `cargo test -p vtl --test <part>` runs your tests; `cargo build -p vtl` must stay free of warnings
  in your files.

## Working beside others

- Your worktree may start from an older commit than `main`: begin with `git merge --ff-only main`
  (the local `main` branch; ported parts are there).

- `data/` is git-ignored across the whole repo: never name a folder `data`.
- Several parts are ported at the same time, each in its own git worktree. Touch only your own
  files (`src/<part>.rs`, `tests/<part>.rs`, `reference/oracle/<part>.cpp`). If you need something
  from a part that is not ported yet, say so in your report instead of writing it yourself; if you
  need a small change in a ported part (a `pub`, a missing accessor), make it and name it.
- Commit your work on your worktree's branch (no push). The lead merges, runs the checks again and
  commits to `main`.

## Map: C++ → Rust

| C++ | Rust |
|---|---|
| Constants.h | constants.rs |
| Geometry | geometry.rs |
| Splines | splines.rs |
| XmlNode, XmlHelper | xml.rs |
| Matrix2x2 | matrix2x2.rs |
| TimeFunction | time_function.rs |
| Tube | tube.rs |
| TubeSequence.h | tube_sequence.rs |
| AudioFile.h | wav.rs |
| Signal | signal.rs |
| Dsp | dsp.rs |
| IirFilter | iir.rs |
| Surface | surface.rs |
| VocalTract | vocal_tract.rs |
| Glottis, GlottisFactory | glottis/mod.rs |
| GeometricGlottis, TriangularGlottis, TwoMassModel | glottis/geometric.rs, triangular.rs, two_mass.rs |
| TdsModel | tds.rs |
| TlModel | tl_model.rs |
| Sampa | sampa.rs |
| SegmentSequence | segment_sequence.rs |
| GesturalScore | gestural_score.rs |
| Speaker | speaker.rs |
| Synthesizer | synthesizer.rs |
| VocalTractLabApi (the functions used) | api.rs |

Not ported (not needed to make sound): F0EstimatorYin, VoiceQualityEstimator, PoleZeroPlan, VowelLf,
LfPulse, ImpulseExcitation, StaticPhone, the EMA and mesh exports. AnatomyParams may follow later.
