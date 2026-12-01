# English shapes for JD3

`speaker/tract.speaker` is VocalTractLab's speaker JD3 (a German man, Peter Birkholz's model,
GPL-3) with the vocal tract shapes General American English needs added: 21 vowel shapes
(`en-…`) and five consonants in VocalTractLab's three context variants (15 shapes). JD3's own
anatomy, shapes and glottis models are unchanged. `fit_shapes` makes the file again from JD3 and
the published data in `sources/` (run again, it writes the same file byte for byte); `cargo test -p
voice` checks it.

```
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-shapes ~/.cargo/bin/cargo run --release -p voice --bin fit_shapes -- \
    --audio /mnt/storage/plint/tract/shapes          # all shapes (about 24 min on 3 threads), then the audio check
… fit_shapes -- --only en-ER,tt-alveolar-lateral-dark     # some shapes again, the others kept
… fit_shapes -- --audio-only --audio DIR [--f0 HZ]        # only the audio check
… fit_shapes -- --f3-floor 1200                           # how low F3 can go for /ɝ/ and /ɹ/ (writes nothing)
```

`speaker/fit.tsv` is the fit's report (target, fitted, errors, narrowest section, lip opening,
cost, source of each shape); `speaker/audio.tsv` the audio check's.

There are two speaker files. `speaker/tract.speaker` is the average American man of the
published data: everything down to "Ultron's vowels" is about it. `speaker/ultron.speaker` is the
same with the 21 vowels fitted again, part of the way to the actor's own: "Ultron's vowels" below.
The voice speaks with `ultron.speaker` (`Voice::default_speaker()`, and what `build.sh` copies
to `deploy/`); `TRACT_SPEAKER` or `say --speaker` picks the other.

## Vowels

The tube's formants as fitted (glottis 0.025 cm²), the same tube with the glottis closed, and the
shape sustained and measured by LPC (F0 105 Hz ± 25 Hz; "Tube and audio" below). Hz.

| shape | IPA | target F1 F2 F3 | tube (fit) | error % | closed-glottis tube, error % | audio (LPC) | audio vs target % | from JD3 |
|---|---|---|---|---|---|---|---|---|
| en-IY | i | 343 2323 3001 | 338 2303 2971 | -1.5 -0.9 -1.0 | -4.1 -4.3 -1.8 | 361 2362 2969 | +5.2 +1.7 -1.1 | e |
| en-IH | ɪ | 429 2034 2687 | 429 2043 2691 | +0.0 +0.4 +0.2 | -2.2 -2.5 -1.3 | 450 2107 2749 | +4.9 +3.6 +2.3 | E: |
| en-EY1 | eɪ (start) | 479 2089 2699 | 475 2080 2693 | -0.8 -0.4 -0.2 | -2.5 -3.2 -1.4 | 499 2136 2749 | +4.2 +2.2 +1.9 | E: |
| en-EY2 | eɪ (end) | 400 2229 2742 | 396 2215 2727 | -1.0 -0.6 -0.5 | -3.1 -3.4 -1.1 | 422 2263 2790 | +5.5 +1.5 +1.8 | e |
| en-EH | ɛ | 588 1803 2604 | 583 1810 2603 | -0.8 +0.4 -0.0 | -2.1 -2.6 -1.6 | 614 1850 2624 | +4.4 +2.6 +0.8 | E: |
| en-AE | æ | 591 1930 2595 | 588 1920 2592 | -0.7 -0.5 -0.1 | -1.9 -3.1 -1.5 | 620 1958 2597 | +4.9 +1.5 +0.1 | E: |
| en-AA | ɑ | 756 1309 2535 | 752 1305 2528 | -0.6 -0.3 -0.3 | -7.0 -1.2 -0.7 | 772 1298 2520 | +2.1 -0.8 -0.6 | a |
| en-AO | ɔ | 656 1023 2521 | 660 1022 2520 | +0.6 -0.1 -0.0 | -7.7 -1.3 -0.2 | 642 1004 2479 | -2.1 -1.9 -1.7 | a |
| en-OW1 | oʊ (start) | 511 936 2455 | 512 936 2456 | +0.1 +0.0 +0.1 | -3.3 -1.3 -2.7 | 525 941 2417 | +2.7 +0.5 -1.5 | O |
| en-OW2 | oʊ (end) | 435 898 2448 | 434 898 2447 | -0.1 +0.1 -0.0 | -4.1 -1.2 -3.2 | 448 888 2453 | +3.0 -1.1 +0.2 | U |
| en-UH | ʊ | 469 1123 2435 | 469 1125 2438 | -0.0 +0.2 +0.2 | -2.9 -0.7 -2.0 | 479 1110 2435 | +2.1 -1.2 +0.0 | 6_mid |
| en-UW | u | 380 992 2355 | 380 992 2354 | +0.1 -0.1 -0.0 | -3.1 -0.5 -3.0 | 388 988 2373 | +2.1 -0.4 +0.8 | U |
| en-AH | ʌ | 621 1181 2548 | 624 1186 2558 | +0.4 +0.4 +0.4 | -2.9 -1.2 -1.1 | 624 1168 2537 | +0.5 -1.1 -0.4 | 6_low |
| en-AX | ə | 522 1451 2579 | 521 1451 2580 | -0.3 -0.0 +0.0 | -1.7 -0.7 -1.0 | 535 1444 2572 | +2.5 -0.5 -0.3 | @ |
| en-ER | ɝ | 475 1379 1711 | 471 1372 1726 | -0.8 -0.5 +0.9 | -3.3 -4.6 -0.1 | 477 1338 1708 | +0.4 -3.0 -0.2 | 6_mid |
| en-AY1 | aɪ (start) | 728 1271 2564 | 726 1270 2560 | -0.3 -0.0 -0.2 | -4.8 -1.6 -0.7 | 730 1277 2546 | +0.3 +0.5 -0.7 | a |
| en-AY2 | aɪ (end) | 411 2136 2753 | 408 2135 2727 | -0.8 -0.1 -0.9 | -2.7 -3.0 -1.6 | 425 2189 2804 | +3.4 +2.5 +1.9 | e |
| en-AW1 | aʊ (start) | 781 1447 2551 | 770 1441 2538 | -1.4 -0.4 -0.5 | -4.6 -3.0 -1.3 | 764 1430 2535 | -2.2 -1.2 -0.6 | 6 |
| en-AW2 | aʊ (end) | 567 1142 2659 | 566 1141 2655 | -0.2 -0.1 -0.1 | -2.9 -1.8 -1.5 | 570 1126 2639 | +0.5 -1.4 -0.8 | 6_mid |
| en-OY1 | ɔɪ (start) | 536 1006 2768 | 538 1006 2782 | +0.3 -0.0 +0.5 | -3.0 -1.4 -2.2 | 545 999 2788 | +1.7 -0.7 +0.7 | O |
| en-OY2 | ɔɪ (end) | 367 2002 2765 | 366 2000 2773 | -0.1 -0.1 +0.3 | -1.0 -1.1 -1.2 | 365 2023 2793 | -0.5 +1.0 +1.0 | I |

The fitted tube is within 1.5% of every target in F1–F3 (mean 0.5% in F1, 0.3% in F2 and F3).
The audio is within 5.5% of the target in F1 (mean 2.6%), 3.6% in F2 (1.5%) and 2.3% in F3
(0.9%). Where it is off, it is F1 of the front vowels, 4–6% high: one static glottal opening
stands for a vibrating glottis, and LPC's F1 moves with F0 (below).

/ɝ/: F3 1726 Hz in the tube, 1708 Hz in the audio, against Hillenbrand's 1711. Against JD3's
6_mid, where it started: the tongue tip raised and drawn back (TTX 3.2, TTY 0.3, against 4.4 and
−1.6), the blade raised (TBY 0.5 against −0.9), the tongue body lower (TCY −2.8 against −2.1)
with the jaw more open (JA −5.6 against −4.3), so the pharynx is narrowed; lips a little rounded
(LP 0.6). How low it can go (`--f3-floor 1200`, prior a quarter
as strong, lowest F3 found): 1353 Hz, with F1 452 and F2 1234 (narrowest section 0.20 cm², the
vowels' floor; lips 1.67 cm²). Lower would need the tract narrower than a vowel may be.

Fitting takes 1400 s on three threads (23 min; 24 with the audio check): 120 searches of about
3,600 evaluations, 12 ms each (4 ms geometry, 8 ms transfer function), 190 MB. The same command
writes the same speaker file byte for byte, whatever the number of threads.

## How a shape is fitted

`src/fit.rs`, `src/shapes.rs`. A shape is the 19 parameters of the vocal tract model. Its formants
are the peaks of the tube's transfer function (`TlModel::get_formants` on `VocalTract::get_tube`),
with the glottis a little open: 0.025 cm², lung pressure 8000 dPa (why: "Tube and audio" below;
the lung pressure is set before every search because `get_formants` leaves it at 8000). The cost is

- the distance to the target in Bark (Traunmüller): F1–F3 weight 1 and F4 0.25 for vowels, and for
  vowels a steep extra cost once F1, F2 or F3 is more than 4% off; for consonants the formants that
  make the consonant weigh 1, the others 0.2–0.3 or nothing (table below);
- a pull toward the starting shape, Σ w·(Δ/s)² over the free parameters, s being how much the
  parameter varies over JD3's 18 vowels (at least 5% of its range): w = 0.01 for vowels (0.005
  for /ɝ/, which has to go further from any German vowel); for consonants 0.02 on the consonant's
  own articulators and 0.1 on the rest (jaw, larynx, velum: the context's);
- penalties: a cross-section anywhere narrower than the shape allows (vowels 0.2 cm², approximants
  0.10–0.15 cm²), lips more closed (or, for /w/ and /ɹ/, more open) than allowed, a closure
  (`is_closure`), and a free tongue parameter the model has to move back inside the tract
  (`restrict_tongue_params`: the tongue through the palate or the floor of the mouth).

Free: every parameter except VO (the velum stays shut as in the start: −0.1, or JD3's own −0.0904
in its laterals' (u) variants; the model treats any VO ≤ 0 as closed) and TRX/TRY (JD3 calculates the tongue
root from the tongue body; the stored values are the calculated ones). Narrower bounds where the
articulation demands it: /ɝ/ LP ≥ 0 (lips not spread), /ɹ/ LP ≥ 0.2, /w/ LP ≥ 0.5 and LD ≤ 0.6.
The search is a CMA-ES written for this crate (λ = 14, up to 260 generations), in the parameters
scaled to their ranges, two runs per start (σ = 0.04 and 0.1) with seeds from the shape's name;
three threads take the fits one by one, so the result does not depend on the number of threads.
The best fit of each shape is stored, rounded to the 4 decimals of a speaker file (the rounded
shape is the one checked).

Vowels start from the two nearest JD3 vowels (by tube formants in Bark) of the same lip rounding
(either for /ɔ/ and /ɝ/). Consonants start from the JD3 context vowel /a/, /i/ or /u/ with the
consonant's articulators set to a prototype (table below).

## Targets and sources

- Monophthongs: Hillenbrand, J., Getty, L. A., Clark, M. J. & Wheeler, K. (1995). Acoustic
  characteristics of American English vowels. JASA 97(5), 3099–3111. Data file `vowdata.dat`
  (`sources/hillenbrand1995-vowdata.dat`, with its readme and `vowdata.ds`), fetched 2026-11-30 from
  the Internet Archive's copy of homepages.wmich.edu/~hillenbr/voweldata.html (the site no longer
  resolves). The 45 men ("h_d" words, Michigan), means over the tokens with a measured value, at
  steady state; the means reproduce Hillenbrand's own `vowdata.ds` (a test checks all 48).
- /eɪ/, /oʊ/: the same men, F1–F3 at 20% and 80% of the vowel's duration (F4 from the steady
  state, lightly weighted).
- /aɪ aʊ ɔɪ/: Lee, S., Potamianos, A. & Narayanan, S. (2014). Developmental acoustic study of
  American English diphthongs. JASA 136(4), 1880–1894, doi:10.1121/1.4894799. Table IV, the adult
  men (29, aged 25–50, mostly Missouri and Illinois; "bite, pout, boys" in "I say uh ___ again").
  Their onset and offset are the means of the first and last two of 20 points (about the first and
  last 10%), not 20%/80%: the nearest published adult men's F1–F3 I could get (Holbrook & Fairbanks
  1962 was not reachable). No F4. (`sources/lee2014-diphthongs-men.txt`.)
- Schwa /ə/: Hillenbrand did not record one, and I found no published men's means for American
  schwa. Its target is the centre of the men's vowel space: the Bark mean of the 11 non-rhotic
  vowels at steady state (522, 1451, 2579 Hz).
- /w j ɹ l/: Espy-Wilson, C. Y. (1992). Acoustic measures for linguistic features distinguishing
  the semivowels /w j r l/ in American English. JASA 92(2), 736–757. Table VI
  (`sources/espy-wilson1992-semivowels.txt`): means over two men and two women, measured where the
  tract is most constricted. Brought to a man's tract with Hillenbrand's ratio of the men's
  formants to the mean of men and women (F1 0.920, F2 0.925, F3 0.936, F4 0.919). Onset /w j ɹ l/:
  prevocalic; dark /l/: postvocalic.

## Consonants

Five new consonants, each in VocalTractLab's three context variants: the context vowel's jaw,
larynx and velum (JD3's /a/, /i/, /u/), the consonant's own articulators fitted.

| shape | phone | target F1 F2 F3 (men) | weights | start | limits |
|---|---|---|---|---|---|
| tt-postalveolar-approximant | ɹ | prevocalic /r/: 385 1189 1665 | 1 0.2 1 | two: the context vowel with the tongue of `tt-postalveolar-closure`, the tip 0.5 cm lower and TS3 0; and the tongue body of `tb-velar-closure` 0.4 cm lower (bunched); both LP ≥ 0.4, LD ≤ 0.5 | narrowest ≥ 0.15 cm², lips 0.15–1.0 cm², LP ≥ 0.2 |
| ll-labial-approximant | w | prevocalic /w/: 350 785 2171 | 1 1 0.2 | the context vowel with JD3 /u/'s tongue and LP, LD 0.2 | lips 0.10–0.25 cm², LP ≥ 0.5, LD ≤ 0.6 |
| tb-palatal-approximant | j | prevocalic /j/: 292 1982 2645 | 1 0.2 0.2 | `tb-palatal-fricative` | narrowest ≥ 0.12 cm² |
| tt-alveolar-lateral-clear | l (onset) | prevocalic /l/: 367 994 2389 | 0.3 1 0.2 | `tt-alveolar-lateral`; the tip's contact (TTX TTY TS3) fixed | narrowest ≥ 0.12 cm² |
| tt-alveolar-lateral-dark | ɫ (coda) | postvocalic /l/: 428 831 2461 | 0.3 1 0.2 | as the clear /l/ | as the clear /l/ |

| shape | target F1 F2 F3 (weights) | tube (fit) | error % | audio (LPC) | narrowest cm² | lips cm² |
|---|---|---|---|---|---|---|
| tt-postalveolar-approximant(a) | 385 1189 1665 (1 0.2 1) | 381 1216 1663 | -1.0 +2.2 -0.1 | 386 1165 1631 | 0.253 | 0.366 |
| tt-postalveolar-approximant(i) | 385 1189 1665 (1 0.2 1) | 382 1189 1672 | -0.8 -0.0 +0.4 | 404 1162 1652 | 0.320 | 0.606 |
| tt-postalveolar-approximant(u) | 385 1189 1665 (1 0.2 1) | 381 1160 1680 | -1.1 -2.5 +0.9 | 401 1137 1668 | 0.350 | 0.651 |
| ll-labial-approximant(a) | 350 785 2171 (1 1 0.2) | 351 784 2171 | +0.1 -0.1 +0.0 | 340 789 2086 | 0.170 | 0.170 |
| ll-labial-approximant(i) | 350 785 2171 (1 1 0.2) | 347 785 2182 | -1.1 +0.1 +0.5 | 348 786 2163 | 0.224 | 0.224 |
| ll-labial-approximant(u) | 350 785 2171 (1 1 0.2) | 346 785 2199 | -1.3 +0.1 +1.3 | 350 784 2181 | 0.250 | 0.250 |
| tb-palatal-approximant(a) | 292 1982 2645 (1 0.2 0.2) | 291 1991 2652 | -0.1 +0.4 +0.3 | 291 2077 2617 | 0.157 | 0.853 |
| tb-palatal-approximant(i) | 292 1982 2645 (1 0.2 0.2) | 291 2013 2660 | -0.2 +1.6 +0.6 | 296 2074 2711 | 0.276 | 0.835 |
| tb-palatal-approximant(u) | 292 1982 2645 (1 0.2 0.2) | 291 2011 2657 | -0.2 +1.4 +0.5 | 294 2012 2661 | 0.350 | 1.321 |
| tt-alveolar-lateral-clear(a) | 367 994 2389 (0.3 1 0.2) | 408 999 2652 | +11.2 +0.5 +11.0 | 412 985 2633 | 0.250 | 1.624 |
| tt-alveolar-lateral-clear(i) | 367 994 2389 (0.3 1 0.2) | 342 1000 2497 | -6.7 +0.6 +4.5 | 353 987 2525 | 0.250 | 2.074 |
| tt-alveolar-lateral-clear(u) | 367 994 2389 (0.3 1 0.2) | 353 997 2476 | -3.9 +0.3 +3.7 | 368 986 2461 | 0.250 | 0.727 |
| tt-alveolar-lateral-dark(a) | 428 831 2461 (0.3 1 0.2) | 429 833 2502 | +0.3 +0.2 +1.7 | 440 826 2507 | 0.120 | 2.420 |
| tt-alveolar-lateral-dark(i) | 428 831 2461 (0.3 1 0.2) | 410 842 2570 | -4.2 +1.3 +4.4 | 422 833 2506 | 0.250 | 2.218 |
| tt-alveolar-lateral-dark(u) | 428 831 2461 (0.3 1 0.2) | 400 839 2609 | -6.5 +0.9 +6.0 | 408 831 2581 | 0.176 | 0.806 |

Every formant of weight 1 is within 1.3% in the tube; the audio's F3 of /ɹ/ is 1631–1668 Hz.
The narrowest section at 1.8–1.9 cm is in the larynx, where the oral constriction is wider.

- /ɹ/ (a): the tongue tip raised behind the alveolar ridge (TTX 3.8, TTY 0.5), the body drawn
  back, the lips rounded and protruded (LP 0.5, LD 0.2). (i) started from the tip and (u) from
  the bunched tongue, and both ended bunched: the tip down (TTY −0.4, −0.7), the blade raised
  (TBY 1.8, 1.9), the tongue body far back (TCX −0.5, −0.4); lips rounded (LP 0.45, 0.9). How low
  F3 can go (`--f3-floor 1200`): 1223–1227 Hz in all three contexts, where the constriction meets
  its 0.15 cm² floor.
- /w/: lips protruded (LP 1.0) and close (0.17–0.25 cm², the narrowest point of the tract), the
  tongue body raised and back (JD3's /u/ moved further back).
- /j/: JD3's palatal fricative with the tongue body a little lower, the palatal constriction
  opened to an approximant's (at least 0.16 cm²).
- /l/: JD3's lateral contact, the tongue body drawn back (TCX 0.0–0.2 for the onset, −0.2 to −0.4
  for the coda, against 1.1 and 2.2 in JD3's `tt-alveolar-lateral` (a) and (i)): F2 994–1000 Hz
  and 833–842 Hz against JD3's 1450–1900.

## Tube and audio

The fit's formants are the transfer function's; what is heard is the time-domain simulation's.
Three ways of looking at every new shape (`speaker/audio.tsv`):

- The same tube in both models, glottis closed: the peaks of the time-domain model's impulse
  response (a flow impulse where the transfer function has its source, 2^15 samples, no noise)
  are within 0.5% of the transfer function's F1, 0.8% of F2, 1.5% of F3 and 2.1% of F4, for all
  36 shapes. The ported simulation and the transfer function agree.
- Voiced (the shape sustained with JD3's geometric glottis, modal, F0 sweeping 80–130 Hz once a
  second, 1.6 s, Burg LPC as Praat does it: 5 formants below 5 kHz, 25 ms window, median over
  1.25 s): against the closed-glottis tube, the 21 vowels' F1 is higher by 0.5–10% (open vowels
  most), F2 by up to 6%, because the vibrating glottis is partly open and couples the trachea. That is
  why the fit's tube has its glottis at 0.025 cm²: over JD3's 18 vowels this static opening brings
  the tube to within 1.8% (F1) and 1.2% (F2, F3) of the audio on average, against 4.0%, 1.8%, 1.9%
  closed (`examples/glottis_area.rs`; from 0.04 cm² on, subglottal resonances turn up as extra
  formants).
- Against the fitted tube the audio is then within −3…+7% in F1, −4…+4% in F2, −4…+3% in F3
  for all 36 shapes (the vowels: F1 −2.7…+6.9%, F2 −2.4…+3.1%, F3 −1.7…+2.8%; F1 highest for the
  front vowels). F1 from LPC on a voice moves with F0 by about that much: the same sounds at a
  mean F0 of 85 Hz instead of 105 (`--f0 85`) give the vowels' F1 −5.3…+4.9% of the tube (/i/
  +1.1%, the rounded back vowels −3.6…−5.3%), F2 and F3 within 4%; and the approximants' low F1
  (290–430 Hz, the third to fifth harmonic) 5–19% below the tube. So the vowels' audio is on target
  to within what LPC on a voice can tell; the approximants' F1 from LPC on a sustained sound is
  not a measure.

The WAV files are in `/mnt/storage/plint/tract/shapes/` (one per shape, `audio.tsv` beside them).

## English phones → shapes and gestures

How GesturalScore uses a shape: a vowel gesture names a shape (any name that does not start with
`tt-`, `tb-` or `ll-`, so `en-AA` works); a consonant gesture names a base (`tt-alveolar-closure`)
and the score blends its three variants `(a)`, `(i)`, `(u)` by where the current vowel lies between
JD3's /a/, /i/ and /u/ (`map_to_vowel_subspace`, separately for tongue and lips). While a consonant
is active its whole blended shape is the target, and its own articulator (lips: LP LD; tongue tip:
TTX TTY TS3; tongue body: TCX TCY TS2) is its alone when consonants overlap. All three variants
must exist, or the consonant is silently replaced by the neutral tract (a test checks the new
ones through a score). `create_from_segment_sequence` has German SAMPA wired in (vowel names,
"r" as uvular fricative, "j" as palatal fricative); English needs its own score builder, with
this table.

| phone (crates/english) | IPA | shape(s) | gesture type | glottal shape | shape is |
|---|---|---|---|---|---|
| IY | i | en-IY | vowel | modal | new |
| IH | ɪ | en-IH | vowel | modal | new |
| EY | eɪ | en-EY1 → en-EY2 | two vowel gestures (as VTL's diphthongs) | modal | new |
| EH | ɛ | en-EH | vowel | modal | new |
| AE | æ | en-AE | vowel | modal | new |
| AA | ɑ | en-AA | vowel | modal | new |
| AO | ɔ | en-AO | vowel | modal | new |
| OW | oʊ | en-OW1 → en-OW2 | two vowel gestures | modal | new |
| UH | ʊ | en-UH | vowel | modal | new |
| UW | u | en-UW | vowel | modal | new |
| AH | ʌ | en-AH | vowel | modal | new |
| AX | ə | en-AX | vowel | modal | new |
| ER, AXR | ɝ, ɚ | en-ER | vowel | modal | new |
| AY | aɪ | en-AY1 → en-AY2 | two vowel gestures | modal | new |
| AW | aʊ | en-AW1 → en-AW2 | two vowel gestures | modal | new |
| OY | ɔɪ | en-OY1 → en-OY2 | two vowel gestures | modal | new |
| P, P_h | p, pʰ | ll-labial-closure | lip | voiceless-plosive (aspiration: a longer VOT) | JD3 |
| B | b | ll-labial-closure | lip | voiced-plosive | JD3 |
| T, T_h | t, tʰ | tt-alveolar-closure; tt-postalveolar-closure next to ʃ ʒ (and before ɹ) | tongue tip | voiceless-plosive | JD3 |
| D | d | as T | tongue tip | voiced-plosive | JD3 |
| K, K_h | k, kʰ | tb-velar-closure | tongue body | voiceless-plosive | JD3 |
| G | ɡ | tb-velar-closure | tongue body | voiced-plosive | JD3 |
| F | f | ll-dental-fricative (labiodental) | lip | voiceless-fricative | JD3 |
| V | v | ll-dental-fricative | lip | voiced-fricative | JD3 |
| TH | θ | tt-dental-fricative | tongue tip | voiceless-fricative | JD3 |
| DH | ð | tt-dental-fricative | tongue tip | voiced-fricative | JD3 |
| S | s | tt-alveolar-fricative | tongue tip | voiceless-fricative | JD3 |
| Z | z | tt-alveolar-fricative | tongue tip | voiced-fricative | JD3 |
| SH | ʃ | tt-postalveolar-fricative | tongue tip | voiceless-fricative | JD3 |
| ZH | ʒ | tt-postalveolar-fricative | tongue tip | voiced-fricative | JD3 |
| HH | h | none (the tract takes the next vowel's shape) | — | h | JD3 |
| CH | tʃ | tt-postalveolar-closure, then tt-postalveolar-fricative (VTL splits affricates 33/67%) | tongue tip | voiceless-plosive, voiceless-fricative | JD3 |
| JH | dʒ | tt-postalveolar-closure, then tt-postalveolar-fricative (40/60%) | tongue tip | voiced-plosive, voiced-fricative | JD3 |
| M | m | ll-labial-closure + velic opening | lip, velic | modal | JD3 |
| N | n | tt-alveolar-closure + velic opening | tongue tip, velic | modal | JD3 |
| NG | ŋ | tb-velar-closure + velic opening | tongue body, velic | modal | JD3 |
| EN | n̩ | as N, with no vowel gesture of its own (the tier holds the neighbour's or en-AX) | tongue tip, velic | modal | JD3 |
| L | l (onset) | tt-alveolar-lateral-clear | tongue tip | modal | new |
| LX | ɫ (coda) | tt-alveolar-lateral-dark | tongue tip | modal | new |
| EL | ɫ̩ | tt-alveolar-lateral-dark, vowel tier en-AX | tongue tip | modal | new |
| R | ɹ | tt-postalveolar-approximant | tongue tip | modal | new |
| W | w | ll-labial-approximant | lip | modal | new |
| Y | j | tb-palatal-approximant | tongue body | modal | new |
| DX | ɾ | tt-alveolar-closure as a short closing gesture (about 20–30 ms), voiced throughout | tongue tip | modal | JD3 |
| Q | ʔ | none | — | stop | JD3 |

What English needs that JD3 lacks: every vowel (JD3's are German: no /æ ʌ ɑ ɝ/, and its /i u e o/
are tenser), the rhotic approximant /ɹ/, /w/, an approximant /j/ (JD3's `tb-palatal-fricative` is
German /j ç/, a fricative's narrowing), and American /l/, which is darker than German /l/ even in
the onset (Espy-Wilson's prevocalic F2 ≈ 1000 Hz for men against 1450–1900 Hz for JD3's
`tt-alveolar-lateral`). Nothing new is needed for stops, fricatives, nasals, /h/, the flap and the
glottal stop: they are gestures and glottal shapes JD3 has.

## Ultron's vowels (`speaker/ultron.speaker`, `speaker/ultron-all.speaker`)

Filip, 2026-12-01, on what is least like Ultron: "the voice: not his timbre, another man's
voice". His target is the clone of the actor (a neural voice on his PC, made from the film's
clips), which spoke 94 lines for this (`/mnt/storage/plint/tract/clone`, 298 s). So the clone's
vowels were measured one by one and the 21 vowel shapes fitted again to them, for the throat as
the character speaks with it (6% longer, `Fit::Ultron`). Two files came of it:

- `speaker/ultron-all.speaker`: the vowels fitted to his, all the way. Its audio has his vowels,
  and the recogniser loses the words (below).
- `speaker/ultron.speaker`: every vowel half of the way from the men's shape to that one,
  parameter by parameter (`targets::ULTRON_SHARE`). The file to speak with.

JD3 and the five consonants are the same shapes in all three files: the consonants' variants are
built on JD3's own /a i u/, not on the English vowels, so nothing in them hangs on this fit;
they sound 6% lower through the longer throat, as before.

```
… fit_shapes -- --fit ultron --threads 2    # the 21 vowels (35 min on 2 threads): ultron-all.speaker,
                                            # ultron-fit.tsv, and ultron.speaker half of the way
… fit_shapes -- --fit ultron --tube FILE.speaker     # the tube's formants of a file's new shapes, 6% longer
… fit_shapes -- --blend A.speaker,B.speaker,0.25 --out C.speaker   # vowels a share of the way, no fit
```

### Measuring a voice's vowels (`tools/vowels.py`)

- **Where each vowel is.** The phones of a line come from Tract's front end (`say --plan`). In
  Tract's own render their times are the plan's. In the clone, the audio is warped onto Tract's
  render of the same line (dynamic time warping of mel cepstra and level, each voice's mean
  cepstrum taken off) and the plan's times are carried over; a vowel whose middle then lies
  outside its word as the recogniser timed it is dropped. The recogniser's word times alone,
  shared out by the planned durations, were tried first and were too coarse.
- **The ruler.** Burg LPC as Praat does it, with six pole pairs (the clone's upper formants are
  weak: with five, F2 of its back vowels and F3 of its front ones go missing), at three ceilings
  (4.5, 5, 5.5 kHz); F1-F4 named from the poles by range and distance; the median over the
  middle 30% of the vowel (12-28% and 72-88% of a diphthong), then over the ceilings.
- **Left out:** vowels under 50 ms, before /ɹ/ or dark /l/, not voiced, without an F1 or F2,
  placed elsewhere by the recogniser, or whose F1 or F2 moves more than 1 Bark over the measured
  stretch (on its way, not at its middle). Of the clone's 1029 vowel points 570 are used.
- **Weights:** carrier words ("Say beat again.") 3, content words of one syllable 2, others 1,
  function words 0.5.
- **Does it recover Tract's own vowels?** On Tract's render of the 94 lines as the fitted
  speaker (`--character plain`), against the tube's formants of each shape: the audio differs by
  2.9% in F1, 3.9% in F2 and 1.2% in F3 on average (it is the higher one, by about 2% and 3% in
  F1 and F2), and 56 of the 63 values are within 5%. The seven outside are F2 of back vowels and
  glides next to other sounds (/oʊ/ start +12.6%, end +6.6%, /aʊ/ end +8.7%, /ʌ/ +7.0%, /aɪ/
  start +6.8%), F1 of /ʊ/ (+6.8%, 8 tokens) and of /aʊ/'s end (+5.1%): running speech, not the
  ruler. The warping, where the truth is known (Tract as Ultron at 85% of the pace, placed from
  Tract plain): vowel middles off by 3 ms (median), 90% within 6 ms. That is an easy case. On
  the clone it cannot be checked that way, and by eye it is worse: in "Say rat again" the vowel
  was placed 80 ms early.
- **The character moves F1.** The same lines as Ultron (the longer tube, the soft voice) against
  the tube with its length scale: the audio's F1 is 9% higher on average (/ɑ/ +18%, /ɔ/ +21%,
  /ʊ/ +17%) and F2 6%; as the plain speaker it is 2% and 3%. The character's open glottis lifts
  the first formant, most where it is high, and by a different amount for each shape. That part
  of the gap to the clone's low F1 is not in the shapes, and the tube the fit looks at (glottis
  0.025 cm²) does not see it.

### His vowels

The clone's vowels (`sources/ultron-clone-vowels.tsv`), and against Tract as Ultron on the same
lines, token by token (`sources/ultron-clone-pairs.tsv`). Hz; spread is the quartile range of
the tokens in Bark; SE the standard error of the median difference.

| vowel | his F1 F2 F3 F4 | spread F1 F2 F3 | tokens (with F3; clean) | clean tokens alone | Tract, same lines | his − Tract, Bark (SE) | pairs | how sure |
|---|---|---|---|---|---|---|---|---|
| i | 317 2040 2432 3626 | 0.84 0.69 0.59 | 34 (28; 10) | 282 2055 2407 (10) | 352 2243 2736 | -0.55 (0.25) -0.40 (0.13) -0.57 (0.13) | 29 | solid |
| ɪ | 364 1422 2355 3355 | 0.64 1.08 0.36 | 49 (49; 7) | 376 1489 2326 (7) | 437 1963 2635 | -0.63 (0.10) -1.88 (0.13) -0.66 (0.05) | 46 | solid |
| eɪ (start) | 429 1699 2381 3385 | 0.64 0.77 0.33 | 51 (51; 18) | 462 1684 2370 (18) | 474 1947 2613 | -0.43 (0.08) -0.92 (0.11) -0.62 (0.05) | 51 | solid |
| eɪ (end) | 360 1913 2250 3431 | 0.69 0.75 0.57 | 50 (43; 17) | 383 1903 2248 (17) | 393 2042 2603 | -0.35 (0.12) -0.43 (0.11) -0.85 (0.10) | 50 | solid |
| ɛ | 540 1491 2443 3301 | 0.48 0.70 0.33 | 31 (31; 13) | 544 1437 2468 (13) | 605 1758 2589 | -0.48 (0.09) -1.16 (0.14) -0.37 (0.06) | 31 | solid |
| æ | 664 1463 2364 3303 | 0.65 0.72 0.27 | 11 (11; 4) | 678 1379 2327 (4) | 617 1923 2546 | +0.41 (0.22) -1.84 (0.27) -0.44 (0.09) | 11 | solid |
| ɑ | 601 1130 2362 3190 | 0.70 0.66 0.96 | 10 (10; 2) | 635 1082 2114 (2) | 844 1368 2381 | -1.74 (0.29) -1.19 (0.24) -0.06 (0.31) | 10 | solid |
| ɔ | 547 1004 2371 3001 | 0.31 0.27 0.40 | 3 (3; 1) | 547 983 2446 (1) | 766 1051 2353 | -1.85 (0.21) -0.27 (0.40) +0.06 (0.24) | 3 | thin: F1 F2 F3 (few tokens) |
| oʊ (start) | 439 1087 2277 3060 | 1.20 0.97 0.75 | 23 (23; 12) | 442 1089 2282 (12) | 546 1075 2361 | -0.88 (0.19) +0.10 (0.24) -0.24 (0.11) | 23 | solid |
| oʊ (end) | 344 982 2157 3214 | 0.91 1.48 0.31 | 25 (25; 13) | 344 1006 2143 (13) | 397 920 2389 | -0.57 (0.35) +0.07 (0.25) -0.71 (0.07) | 25 | solid |
| ʊ | 361 1126 2231 3100 | 0.19 0.79 0.87 | 5 (5; 4) | 361 1102 2271 (4) | 533 1135 2378 | -1.51 (0.16) -0.08 (0.44) -0.44 (0.39) | 5 | thin: F1 F2 F3 (few tokens) |
| u | 293 1149 2116 3208 | 0.74 0.77 0.32 | 19 (19; 8) | 298 1155 2126 (8) | 313 947 2273 | +0.24 (0.41) +0.90 (0.20) -0.42 (0.15) | 6 | thin: F1 (spread) |
| ʌ | 509 1180 2290 3171 | 0.73 1.04 0.68 | 10 (10; 8) | 504 1211 2291 (8) | 664 1236 2439 | -1.18 (0.20) -0.20 (0.37) -0.46 (0.20) | 10 | thin: F2 (spread) |
| ə | 364 1281 2340 3254 | 0.57 1.01 0.62 | 107 (106; 0) | - | 503 1429 2444 | -1.29 (0.07) -0.63 (0.09) -0.25 (0.05) | 104 | solid |
| ɝ ɚ | 365 1212 1757 3146 | 0.24 0.44 1.42 | 29 (29; 9) | 364 1211 1788 (9) | 462 1404 1713 | -0.90 (0.08) -0.99 (0.12) +0.10 (0.32) | 29 | solid |
| aɪ (start) | 575 1199 2369 3225 | 0.93 0.96 0.50 | 39 (39; 13) | 567 1171 2367 (13) | 750 1378 2412 | -1.30 (0.16) -0.91 (0.19) -0.12 (0.07) | 39 | solid |
| aɪ (end) | 438 1607 2258 3274 | 1.29 1.72 0.55 | 45 (44; 13) | 404 1607 2256 (13) | 423 2040 2593 | +0.09 (0.23) -1.41 (0.19) -0.97 (0.08) | 45 | solid |
| aʊ (start) | 651 1339 2400 3219 | 0.46 1.05 0.45 | 10 (10; 4) | 657 1388 2412 (4) | 752 1457 2394 | -0.79 (0.16) -0.53 (0.27) +0.02 (0.13) | 10 | solid |
| aʊ (end) | 504 1061 2225 3061 | 0.67 0.51 0.43 | 11 (11; 4) | 515 1039 2216 (4) | 614 1271 2466 | -1.07 (0.19) -1.03 (0.16) -0.70 (0.09) | 11 | solid |
| ɔɪ (start) | 398 849 2119 2897 | 0.34 0.97 0.22 | 4 (4; 3) | 395 820 2127 (3) | 555 983 2650 | -1.33 (0.16) -0.79 (0.43) -1.49 (0.11) | 4 | thin: F1 F2 F3 (few tokens) |
| ɔɪ (end) | 425 1470 2110 3071 | 0.97 1.16 0.19 | 4 (4; 3) | 424 1506 2117 (3) | 367 1941 2630 | +0.57 (0.50) -1.83 (0.56) -1.38 (0.12) | 4 | thin: F1 F2 F3 (few tokens) |

A vowel is "solid" with at least 6 pairs and a standard error of at most 0.35 Bark in each of
F1-F3. By eye in the carrier words (formant tracks every 20 ms, no warping): /ɪ/ in "bit" and
"thin" 400/1500/2300, /ɛ/ in "wet" 570/1480, /ʌ/ in "cut" 600/1350, /ɑ/ in "pot" 650/1100, /ɔ/
in "dog" 570/1070, /u/ in "food" 265/1000, /ʊ/ in "book" 365/1070, /i/ in "beat" 270/2200: the
table's values.

What it says: his vowels are lower than the average man's, and they lie closer together. A line
through the solid vowels, his against Tract's in Bark: where Tract's F1 is 505 Hz his is 429,
F2 1625 against 1434, F3 2466 against 2293, and his spread is 76% of Tract's in F1, 81% in F2,
71% in F3. The front vowels /ɪ ɛ æ/ have an F2 near 1450 Hz (the average man's 1800-2030): they
are centralised; his back vowels' F2 is where Tract's is, his /u/ fronted (1150 Hz). His F3
hardly moves between vowels (2110-2440 Hz), /ɝ/ apart. The recogniser understands the clone all
the same: 3 errors in the 240 Harvard words, none in the 116 of the Ultron lines, 2 in the 292
of the manner set, 20 of the 24 carrier words heard.

### All the way to his vowels: the words go (`speaker/ultron-all.speaker`)

Targets (`sources/ultron-vowel-targets.tsv`, by `vowels.py targets`): for each shape, the tube
Tract spoke with (the men's shape, 6% longer) moved by his − Tract of that vowel, F1-F3. The
difference is between two audios measured alike, so what the ruler, running speech and the
character's glottis do to a vowel is in both and falls out. Where a vowel is not solid ("ratio"
in the file: /ɔ ʊ ɔɪ/, F1 of /u/, F2 of /ʌ/), by his average there: the line above, not followed
beyond the vowels it was drawn through. No F4: it was not measured well enough to aim at.

The fit reached every target within 0.6% (`speaker/ultron-fit.tsv`), and the render with it,
measured again, has his vowels: his − Tract is −0.07, 0.00, −0.15 Bark on average (before:
−0.68, −0.80, −0.50), most vowels within 0.2 Bark (/ɪ/ 414/1487 against his 377/1419, /ɛ/
534/1461 against 541/1438, /eɪ/ 414/1656 → 384/1865 against 416/1647 → 366/1885). One round
lands the audio on him.

And the recogniser no longer follows: 113 errors in the 240 Harvard words (before 40), 25 in
the 116 of the Ultron lines (5), 5 of the 24 carrier words heard (9), 51 in the 292 of the
manner set (25). "Again" is heard as "gun". His vowels sit that close together (in the tube all
the way: /ɪ/ 0.9 Bark from /ə/, /ɑ/ 0.5 from /ʌ/), and the clone is understood because
everything else in it is a person's; Tract's consonants and timing do not carry a word whose
vowel is only half told apart.

### Where it stopped: half of the way (`speaker/ultron.speaker`)

How far can the vowels go before the words suffer? Files with the vowels a share of the way
between the men's shapes and the all-the-way ones (`--blend`, no fit), the three listening sets
with each (64 lines), the judge (`tools/judge.py`: likeness to the clone by speaker embedding,
UTMOS's naturalness) on the same 64 lines:

| vowels | of his − Tract in the tube's F1, F2, F3 | errors: Harvard (240), Ultron lines (116), carrier (72; words heard of 24) | all (428) | like the clone | natural |
|---|---|---|---|---|---|
| the men's (`tract.speaker`) | 0 | 40, 5, 32 (9) | 77 | 0.076 | 3.27 |
| a quarter of the way | 0.13, 0.14, 0.26 | 43, 4, 39 (7) | 86 | 0.084 | 3.33 |
| half of the way (`ultron.speaker`) | 0.32, 0.33, 0.58 | 48, 6, 38 (8) | 92 | 0.097 | 3.30 |
| all the way (`ultron-all.speaker`) | 1, 1, 1 | 113, 25, 58 (5) | 196 | 0.103 | 2.87 |
| a fit to a quarter in F1 and F2, F3 and F4 in full | 0.25, 0.25, 1 | 52, 5, 44 (6) | 101 | 0.070 | 3.13 |

(Shapes mixed in their parameters do not move the formants in step: half of the way in the
shapes is a third of the way in F1 and F2 and six tenths in F3.)

On Harvard and the Ultron lines together (356 words; ULTRON.md: a change that should not matter
moves these by up to 7): 45 before, 47 a quarter of the way, 54 half of the way, 138 all the
way. Half of the way is at the edge of that noise, with nearly all of the likeness that all the
way gets (0.097 of 0.103) and no loss in naturalness; so that is where it stopped. The last row
is a fit of its own that was tried and dropped: F1 and F2 a quarter of the way, his F3 and F4 in
full (the lead's finding that the embedding hears him in the fine shape of the spectrum up to
3-5 kHz). Its tube was on target, but its audio's F1 came out higher than before (the new shapes
let the character's open glottis lift F1 more: /ɪ/ 465 Hz against 437), F4 could not follow for
the front vowels (4-12% under), and it lost words and likeness both.

`speaker/ultron.speaker` as it speaks, on all 94 lines (before → after; the clone):

| | before (`tract.speaker`) | after (`ultron.speaker`) | all the way (`ultron-all.speaker`) | the clone |
|---|---|---|---|---|
| vowels, his − Tract, mean over the vowels (Bark): F1, F2, F3 | −0.68, −0.80, −0.50 | −0.53, −0.52, −0.27 | −0.07, 0.00, −0.15 | 0 |
| `timbre.py`, the 40 Ultron lines, medians over all voiced frames: F1 F2 F3 F4 (Hz) | 486 1496 2378 3346 | 468 1444 2383 3372 | 445 1393 2383 3508 | 361 1288 2243 3432 |
| `timbre.py`, third-octave bands, RMS distance from the clone's | 3.24 dB | 3.44 dB | 3.52 dB | 0 |
| `judge.py`, like the clone (94 lines; the actor's film clips against the clone: 0.68) | 0.075 | 0.097 | 0.103 | |
| `judge.py`, natural (UTMOS, 1-5; the lead's figure for the clone: 2.1) | 3.23 | 3.25 | 2.79 | |
| word errors, Harvard (240 words) | 40 | 46 | 113 | 3 |
| Ultron lines (116) | 5 | 5 | 25 | 0 |
| carrier words (72; target words heard of 24) | 32 (9) | 39 (7) | 58 (5) | 15 (20) |
| manner set (292) | 25 | 17 | 51 | 2 |
| all four sets (720) | 102 | 107 | 247 | 20 |

The vowels' own formants went a fifth (F1), a third (F2) and half (F3) of the way to his in the
audio. The words are where they were: 51 errors on Harvard and the Ultron lines against 45 (the
noise there is 7), 7 fewer on the manner set, 7 more on the carrier words; the same render heard
twice by the recogniser differs by up to 2 words a set. Likeness went from 0.075 to 0.097 and
naturalness stayed. `timbre.py` sees less: its medians over all voiced frames (consonants and
transitions with them) moved a seventh of the way in F1 and a quarter in F2, F3 and F4 not, and
the long-term spectrum is no nearer (3.44 dB against 3.24): the clone's hump at 315-400 Hz and
its hollow at 630-800 Hz are still not there, with all of his vowels (3.52 dB) as little as
with half.

In the tube, the vowels of `ultron.speaker` are closer together than the men's: the mean
distance over all pairs of monophthongs (F1-F3, Bark) is 2.60 against 3.00 (−13%; all the way
−19%), each vowel's nearest neighbour 0.97 Bark on average against 1.18; the nearest pair is
/ɔ/ and /ʌ/, 0.49 Bark (the men's nearest: /ɛ/ and /æ/, 0.40). The pairs that came closer by
more than a third: /æ ɑ/ 2.80 → 1.62, /æ ɔ/ 4.07 → 2.57, /æ ʌ/ 3.14 → 2.09, /ɑ ɔ/ 1.65 → 1.05,
/ɑ ʌ/ 1.12 → 0.67, /ɔ ʌ/ 0.95 → 0.49, /ʊ u/ 1.12 → 0.64. `cargo test -p voice --test shapes`
holds the nearest neighbour at 0.4 Bark and the mean at 85% of the men's, the all-the-way file
within 5% of its targets, and `ultron.speaker` at exactly half of the way.

What this says about his voice: putting every vowel on his formants costs the words and moves
the embedding's likeness from 0.076 to 0.103, where two different men are at 0.1-0.3. Where the
formants of his vowels are is not what makes the voice his, for that measure; and by
`tools/timbre.py` the long-term spectrum did not come nearer either (the table). What is left
was not looked for here. It is not where the vowels' formants are; how strong and how narrow
they are, the consonants and the source are what remains to look at.

### Not done here

- Measured again with a steadiness rule on F2 alone (a low F1 hops between two harmonics and
  fails the rule without the vowel moving), 639 of the clone's points are used instead of 570,
  and the targets come out within about 3% of the fitted ones, but for F1 of /æ/ (576 against
  610 Hz), /ɑ/ (563 against 497) and /ɔ/ (415 against 489), and F2 of /ʌ/ (1089 against 1036).
  Not refitted.
- A fit of its own to targets part of the way (rather than shapes mixed half of the way) has to
  correct for the character's glottis shape by shape: `vowels.py targets --again` does one such
  round (the fit, a render, the measurement again, new targets for the vowels whose audio missed
  by more than 0.3 Bark). It was written and not run to the end.
- The /w j ɹ l/ shapes were left as they are. Their targets (Espy-Wilson's) could be moved by
  his average as the vowels' were; the clone's own approximants were not measured.
- His F4: measured (the table), not fitted.

## What this does not do, and what was not checked

- The English gestural score is `src/score.rs` (it follows the table above, with three
  departures found by listening: /ɹ/ also puts en-ER on the vowel tier, affricates release
  straight into their fricative, short fricatives get longer gestures); how it sounds in running
  speech, and what the recogniser makes of it: `LISTEN.md`.
- The consonants are fitted on the formants that define them; the others follow the articulation
  (in their context) and were not measured: Espy-Wilson gives means over all contexts, not per
  context vowel, and over two men and two women, scaled to men.
- The diphthongs /aɪ aʊ ɔɪ/ are fitted to points at about 5% and 95% of the diphthong (Lee et
  al.), /eɪ oʊ/ to 20% and 80% (Hillenbrand): the two sources do not sample alike.
- Schwa's target is the centre of the vowel space, not a measured schwa.
- /ɹ/ is a raised, drawn-back tongue tip in the (a) variant and a bunched tongue in (i) and (u)
  (the fit kept whichever start reached the lower cost); the score blends between them, so the
  tongue takes intermediate shapes between contexts, which were not checked. All three have the
  same low F3.
- The approximants were checked as sustained sounds. Their F1 by LPC depends on F0 (above), and
  their transitions, which carry much of how /w j ɹ l/ sound, come from the score, not from here.
- The lateral is VocalTractLab's: the tongue tip on the alveolar ridge with TS3 = −1 (a lateral
  channel the tube sees as one area); only the tongue body, the larynx and the jaw were fitted.
  The onset /l/'s F1 and F3 in the /a/ context are about 10% above Espy-Wilson's means (lightly
  weighted).
- Formant bandwidths are not fitted, and F4 only lightly: the audio's F4 is off by up to 14%.
- Listening, a recogniser's verdict and nasalised vowels: not done.
