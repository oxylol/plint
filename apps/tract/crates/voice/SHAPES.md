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
