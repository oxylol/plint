# His manner: timing and melody

Filip listened on 2026-12-01 and said the voice "still needs to sound more human and like
Ultron". Asked what is off he picked, among others, "the way he talks: melody and rhythm, flat or
sing-song pitch, every word the same weight, odd pauses" and "his manner: he does not talk like
him, the slow weight, the pauses, the dry rise and fall". Nobody here can hear, so this was done
by measuring against a reference he chose: his voice clone of the actor.

What follows: the reference, the measure (`tools/manner.py`) and what its instruments are worth,
what the clone does that Tract did not, every change with its numbers on lines it was set on and
on lines kept apart, the guards, and what is left.

The voice stays what it was: rules and a simulated throat. The clone and the recognisers are
only something to measure against; nothing of them is in the output, and no line's contour was
copied: every rule below is stated for text never seen, and judged on the held-back lines.

## The reference

`/mnt/storage/plint/tract/clone/<name>.wav` (24 kHz) with `index.tsv` (`name<TAB>text`): 94
lines, 298 s, said by the neural clone of the actor on Filip's PC. They are the four listening
sets of `crates/voice/listen`: 30 Harvard sentences (`h`), 10 Ultron lines (`u`), 24 carrier
words "Say ___ again." (`w`), 30 more Ultron lines of varied build, questions included (`m`).

It is a text-to-speech voice, not the actor: what it does at a comma or with a question is its
own habit as much as his. It is gravelly, its pauses hiss and breathe at 25 to 30 dB under its
speech, and it has few questions (three lines with a yes/no question, five with a wh-question).

## The measure

```
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-manner ~/.cargo/bin/cargo build --release -p prosody
P=/mnt/storage/plint/tract/judge/.venv/bin/python
$P apps/tract/tools/manner.py                    # the table: the clone against Tract's plan
$P apps/tract/tools/manner.py --brief            # one line per split
$P apps/tract/tools/manner.py --set valley_dip=0.4 --set timing.comma_ms=250    # a setting changed, no build
$P apps/tract/tools/manner.py --tract DIR        # against Tract's audio in DIR (say --list SETS --dir DIR)
$P apps/tract/tools/manner.py --align-check DIR  # the word times found in Tract's audio against its plan
TRACT_SPEECH="valley_dip=0.4 timing.comma_ms=250" say --list SETS --dir DIR     # audio with a setting changed, no build
```

It runs with the Python of `tools/judge.py` (torch, torchaudio, librosa) and calls the
recogniser's own Python for the words heard. The first run analyses the clone (about 20 minutes
on the busy box, most of it the recogniser) and keeps the result; after that a table takes
seconds. `prosody-cli --manner lines.tsv` gives Tract's side: the plan of each line as JSON
(phrases, words with stress and accent, phones, tones, F0 and loudness every 10 ms), with any
speech setting changed by `--set key=value` (`speech::Params::set`; `timing.<key>` for
`english::Timing`). No synthesis is needed to compare plans. For audio, the same names in the
environment (`TRACT_SPEECH`) change what `say` and the listening sets speak with.

From a recording:

- **Which words.** faster-whisper small.en must hear the known words, or the line is dropped.
  Five of the clone's 94 are: h01-10 ("size and stockings"), h03-03, h03-09, h03-10, m09.
- **Where the words are.** The letters of the known text are aligned to the sound by a wav2vec
  2.0 recogniser (torchaudio's `WAV2VEC2_ASR_BASE_960H`, 360 MB, fetched once to
  `$MANNER_HOME/models`). A boundary between two words is half way between the last letter of
  one and the first of the next, or at the edges of a silence where there is one.
- **Pauses.** Silences of 150 ms and more between words; silence is 22 dB under the line's loud
  frames.
- **Pitch.** pYIN every 10 ms, set to accept a rougher voice than librosa's defaults (see below).
- **Loudness.** RMS in dB; a word's level is the mean of its louder half, against the median
  word of its line.

From both sides the same numbers: word lengths (log ratio, its spread, its correlation), ms per
syllable by the word's place and kind, syllables a second with and without pauses; pauses
(count, place, length, by punctuation mark); the pitch's median and percentiles, the slope
through a phrase, the highest word of a phrase and its place, how each kind of phrase ends; the
distance between the two contours in semitones, word by word and at three points a word, with
and without each line's mean; the same by the word's place in the phrase and by accent; word
levels. The kind of a word (function word, accented, nuclear, last of its phrase) is the plan's.
Pitch levels are in semitones from the clone's median for both voices, so a row compares where
the voices are, not only how they move.

**The split.** Every third line of each set is held back (the second, fifth, ... of the set:
31 lines, 29 usable; the other 63, 60 usable, are the tuning lines). Rules and values were chosen
on the tuning lines; the held-back lines were looked at as totals only, to keep a rule or drop
it, and their numbers are the ones that count. Both parts have questions.

### What the instruments are worth

- **Word times.** On Tract's own audio, where the plan says where each word is (94 lines, 720
  words): boundaries 12 to 15 ms late, spread (sd) 24 ms; pauses all found, 12 to 20 ms short,
  spread 29 to 35 ms. A short word's length is therefore uncertain by a sixth (sd of the log
  ratio 0.17), and that is the floor under "word length error" below: of the 0.26 to 0.29
  between clone and Tract, about 0.2 is real. The aligner gives short function words a little
  more room than the plan does (Tract's own, found against planned: +12%) and final words a
  little less, so lengths by kind are compared audio against audio, not plan against audio.
- **Pitch.** The first numbers on these lines (plain YIN as in `tools/voice_stats.py`: clone
  median 92 Hz, 5th to 95th percentile 72 to 181 Hz against Tract's 66 to 116) said the clone's
  pitch moves far more than Tract's. That was the tracker. On the line looked at, plain YIN
  finds a pitch in a quarter of the clone's sounding frames, and it calls some words an octave
  up; pYIN with librosa's defaults finds one in half and leaves out the low, rough ends of
  sentences. With the settings here it is 82% of the sounding frames over all lines (Tract's clean voice: 93%, the same numbers either way), and the
  clone reads **median 88 Hz, 5th to 95th percentile 66 to 120 Hz: a range of 10 semitones, as
  wide as Tract's was**. What differs is where in that range the voice spends its time.
  Four words still read an octave up ("blue", "lemons", "bonds", "believe": 176 to 182 Hz, with
  nothing between 9 and 11 semitones over the median). The spectrum of "blue" has the harmonics
  of 180 Hz with weak ones of 90 Hz between: a doubled period in a rough voice. Frames more
  than 9.5 semitones over a line's median are halved (120 of the clone's 18951, none of
  Tract's).
- **The ends of sentences.** The clone often creaks where a sentence ends, and creak has no
  pitch to measure: its last word has a pitch in three quarters of its time, Tract's in five
  sixths. "Where a statement ends" is where the clone's pitch was last seen, which may be above
  where it went. That is why Tract's final fall was brought half way, not all the way.
- **Plan against audio.** Measured from Tract's rendered audio exactly as the clone is, the
  table says the same as from its plan (median within 1.5 Hz, contour distances within 0.05
  semitones, pauses the same). Changes were chosen on the plan (seconds) and confirmed on audio.
- **How near can it get.** Unknown. The clone said each line once; how much it would differ
  from itself on a second take is not known, and a rule cannot follow what is not in the text
  (the clone lifts "You are all killers" 8 semitones). The contour's correlation with Tract's
  is 0.4 to 0.6; the changes below move the levels far more than the correlation.

## What the clone does that Tract did not

On the tuning lines, checked on the held-back ones:

1. **A short phrase is spoken lower than a long one.** The first accent of a phrase with one
   accent tops at +2.7 semitones over the median, with two +3.2, three +4.0, four +5.4. Tract
   started every phrase at +4.9. The steps down from accent to accent were already about his
   (his 1.7 to 2.0 semitones a step, Tract's 1.4 to 1.9).
2. **Accents are peaks on a low line.** His accented words top at +3.3 and are back at +0.9 in
   their last third; the words between two accents sit at -0.4. Tract held the height from one
   accent to the next (+3.0 in the last third, +1.1 between): its median was 96 Hz against his
   88 with the same top and bottom. This is the "sing-song": a staircase where he has peaks.
3. **Before a comma he does not rise.** The last word before a comma starts high (+3.0 tuning,
   +1.4 held back), falls and ends at -1.3 to -1.9: well above the end of a statement (-3.3)
   and without the rise Tract made there (+1.5 semitones up from the word's bottom; his +0.3
   and -0.6).
4. **A statement ends less deep.** -3.3 and -3.5 semitones under the median where his pitch
   can be seen; Tract -4.3 and -4.5, falling 6 semitones over the last word against his 4.5 to
   5.
5. **The last word of a sentence is longer.** 392 and 371 ms a syllable; Tract (audio) 338 and
   339. Inside a phrase the two were alike (236 and 230 against 240 and 239).
6. **Pauses.** After a sentence about 500 ms where there is one (Tract 660). At a comma either
   none (4 of 12, 5 of 8) or a long one (680 and 490 ms); Tract paused 220 ms at every comma.
   The commas without a pause have a short phrase on one side ("I had strings, but now I am
   free").
7. **Accents are not louder.** His accented words are as loud as the median word of the line
   (-0.1 dB), Tract's 0.8 dB over; the last word of a sentence is 1.1 to 1.4 dB under, Tract's
   0.5.
8. **Words after the last accent.** Where Tract ended a phrase on a low tail after a verb
   ("think it through", "while you can", "say this once"), the clone has the movement on the
   last word.

What it does not show: a wider range than Tract's (see above), more contrast in length between
function words and accented words (his function words are 60% of an accented word's length a
syllable, Tract's 61% on the audio), or a different speaking rate (3.9 to 4.0 syllables a second
without the pauses, both).

## The log

Each change on top of the kept ones before it, from Tract's plan: tuning / held-back lines. The
first row is the clone. "Words" is the distance of the word levels, "3 points" the distance at
three points a word and the correlation, both with absolute pitch (semitones); the lower, and
the higher correlation, the better.

Melody (`speech::Params`):

| | change, and why | median Hz | 5th-95th Hz | words, st | 3 points, st / r | other | kept |
|---|---|---|---|---|---|---|---|
| | the clone | 87.6 / 89.1 | 66-120 / 68-120 | | | phrase peak +4.9 / +4.9 | |
| m0 | as it was | 95.6 / 95.6 | 66-116 / 66-117 | 2.94 / 2.37 | 3.24, 0.37 / 2.74, 0.56 | peak +4.9 / +4.8 | |
| m1 | the range of a phrase is `range_st` x (0.72 + 0.11 for each accent after the first), at most 1.25 (finding 1) | 93.4 / 94.1 | 67-113 / 66-114 | 2.74 / 2.19 | 3.05, 0.39 / 2.57, 0.57 | peak +4.2 / +4.0 | yes |
| m2 | between two accents the pitch comes down to 0.55 of the lower one's height, from 150 ms after the first peak to 100 ms before the next, for accents 150 ms apart and more (was: one dip to 0.75 midway, 300 ms and more) (finding 2) | 87.3 / 86.7 | 67-112 / 66-114 | 2.57 / 2.13 | 2.91, 0.41 / 2.54, 0.55 | function words -0.3 / -0.2 (his -0.2 / -0.4; were +0.5 / +0.9) | yes |
| m3 | accents 1.1 of the range: m1 and m2 took the top of the distribution away (95th percentile 112 Hz, his 120), this gives it back | 88.0 / 87.8 | 67-117 / 66-119 | 2.63 / 2.17 | 2.98, 0.41 / 2.57, 0.56 | peak +4.8 / +4.6, peak error 2.4 -> 2.2 both | yes, for the range: it costs 0.05 st of distance |
| m4 | a function word that ends its phrase in its strong form (particle, stranded preposition, auxiliary; not a pronoun) can take the nucleus (finding 8) | 88.2 / 88.0 | 67-117 / 67-119 | 2.60 / 2.14 | 2.95, 0.42 / 2.54, 0.57 | | yes |
| m5 | a statement's L% 0.05 of the interval under the baseline, was 0.20 (finding 4) | 88.3 / 88.1 | 69-117 / 69-119 | 2.60 / 2.14 | 2.94, 0.42 / 2.54, 0.56 | statement ends at -3.8 / -4.0 (his -3.3 / -3.5; was -4.3 / -4.5) | yes, half way (creak, above) |
| m6 | before a comma: the last accent at least as high as the phrase's full range, then a fall to 0.35 of it, no rise (was: low 0.15, rise to 0.50) (finding 3) | 88.6 / 88.2 | 69-117 / 69-119 | 2.59 / 2.13 | 2.92, 0.42 / 2.52, 0.57 | comma ends at -1.8 / -1.8 (his -1.6 / -2.2; was -1.3 / -1.6 after a rise of +1.5 / +1.2) | yes |
| m7 | downstep 0.8 towards 0.2 of the range (was 0.7 towards 0.45) | 88.6 / 88.2 | | 2.59 / 2.13 | 2.93, 0.42 / 2.52, 0.57 | | no: nothing moves |
| m8 | downstep towards 0.3 | 87.4 / 87.0 | | 2.59 / 2.15 | 2.92, 0.42 / 2.53, 0.57 | | no |
| m9 | a phrase starts at 0.45 of the range (0.30) | 89.8 / 89.0 | | 2.62 / 2.20 | 2.95, 0.42 / 2.58, 0.55 | | no: worse |
| m10 | nuclear accent 0.9 | 87.9 / 87.9 | | 2.58 / 2.13 | 2.92, 0.43 / 2.52, 0.57 | | no: nothing moves |
| m11 | declination 0.7 st/s (1.0) | 89.7 / 89.4 | | 2.61 / 2.14 | 2.94, 0.42 / 2.52, 0.57 | | no |
| m12 | a question's H% 1.0 (1.2) | 88.6 / 88.2 | | 2.59 / 2.14 | 2.92, 0.42 / 2.53, 0.56 | a yes/no question ends at +3.1 / +3.3 without it (his +2.7 / +2.3, three questions; was +5.5 / +5.4 before m1) | no: m1 had done it |
| m13 | no clash rule (both of two accents on neighbouring syllables stay) | 90.5 / 91.1 | 69-119 / 69-123 | 2.62 / 2.16 | 2.98, 0.44 / 2.57, 0.59 | | no: correlation up, distance up |
| m14 | words said before keep their accent | 88.7 / 88.2 | | 2.54 / 2.13 | 2.88, 0.44 / 2.52, 0.57 | | no: three tuning lines gain, the held-back ones have no such word |
| m15 | valleys down to 0.35 | 84.9 / 84.0 | | 2.69 / 2.36 | 3.07, 0.40 / 2.78, 0.52 | | no: too deep |

Timing (`english::Timing` in `speech::Params::timing`, and the rate) and loudness:

| | change, and why | last word of a sentence, ms/syllable | syllables/s, no pauses | pauses: same place / only the clone / only Tract | pause length error, ms | kept |
|---|---|---|---|---|---|---|
| | the clone | 392 / 371 | 3.92 / 4.02 | | | |
| | as it was (after m6) | 349 / 353 | 4.07 / 4.06 | 20, 0, 7 / 9, 1, 5 | 384 / 248 | |
| t1 | Klatt's rule 2 (the last syllable's rhyme before a pause) x1.9 at the end of a sentence and x1.6 before a comma, was x1.4 (finding 5) | 402 / 407 | 3.93 / 3.91 | | | yes |
| t2 | rate 0.92 (0.90): with longer ends the rest a little faster, as his | 393 / 398 | 4.02 / 4.00 | | | yes |
| t3 | 460 ms after a sentence at rate 1 (600): 500 ms as spoken (finding 6) | | | 20, 0, 7 / 9, 1, 5 | 350 / 237 | yes |
| t4 | no pause at a comma with a phrase of fewer than 5 syllables on either side (finding 6) | | | 20, 0, 4 / 7, 3, 0 | 350 / 163 | yes: wrong places 7 -> 4 and 6 -> 3 |
| t5 | the other commas 350 ms at rate 1 (200): 380 ms as spoken | | | 20, 0, 4 / 7, 3, 0 | 269 / 170 | yes |
| t6 | fewer than 6 syllables | | | 19, 1, 3 / 7, 3, 0 | 257 / 170 | no: the same |
| l1 | the drop in loudness at a sentence's end over 450 ms (300): his last word is quieter (finding 7) | | | | | yes: last word of a sentence +0.1 -> -0.7 / +0.2 -> -0.5 dB from the line's median word (his -1.4 / -1.1); correlation of word levels 0.29 -> 0.37 / 0.27 -> 0.31 |
| l2 | accents +2 dB (prenuclear +3, nuclear +4): his accented words are no louder than the rest (finding 7) | | | | | yes: accented words +0.8 -> +0.3 / +0.6 -> +0.2 dB (his -0.1 / -0.1), last word of a sentence -1.5 / -1.3, correlation 0.43 / 0.36. The recogniser's errors move from the sentences to the carrier words with it and stay the same in all (Guards) |

Looked at and not built, because the held-back lines did not bear it out:

- **Pause length from the length of the phrases around it.** On the tuning lines a pause grows
  with the syllables of the phrase after it (fitted: error 199 to 219 ms against 408). On the
  held-back lines every such model is worse than the plain table (272 to 325 against 239).
  Only the rule of t4 (pause or none) held on both.
- **"You" accented.** On the tuning lines the clone's "you" tops 3 semitones over Tract's (13
  words); on the held-back lines 0.4 under (7).
- **A phrase's first accent lower when it is the first word.** Tuning +3.3 against Tract's
  +4.8 (11 words outside the carrier set), held back +4.7 against +4.9 (10).
- **Quantifiers and negatives higher** ("all", "no", "only", "never"): +0.2 and +0.7 over
  Tract's, within the noise.

## Before and after

The clone against Tract's rendered audio, both measured the same way (`--tract DIR`), before
(main at 724aff5) and after. The plan's table says the same.

| | tuning: clone | before | after | held back: clone | before | after |
|---|---|---|---|---|---|---|
| lines, words | 60, 466 | | | 29, 216 | | |
| **timing** | | | | | | |
| word length error (sd of the log ratio; the floor is 0.17) |  | 0.262 | 0.257 |  | 0.221 | 0.219 |
| correlation of the length a syllable |  | 0.83 | 0.84 |  | 0.88 | 0.88 |
| ms a syllable: inside a phrase | 236 | 240 | 235 | 230 | 239 | 233 |
| ms a syllable: last word before a comma | 433 | 367 | 373 | 394 | 388 | 387 |
| ms a syllable: last word of a sentence | 392 | 338 | 384 | 371 | 339 | 386 |
| ms a syllable: function words | 169 | 180 | 173 | 159 | 176 | 170 |
| ms a syllable: accented words | 280 | 295 | 290 | 273 | 294 | 284 |
| ms a syllable: first word of a phrase | 198 | 222 | 222 | 212 | 237 | 236 |
| syllables a second, pauses in | 3.65 | 3.70 | 3.69 | 3.73 | 3.73 | 3.79 |
| syllables a second, pauses out | 3.92 | 4.03 | 3.96 | 4.02 | 4.03 | 3.97 |
| **pauses** | | | | | | |
| pauses | 20 | 27 | 24 | 10 | 14 | 7 |
| at the same place / only the clone / only Tract |  | 20 / 0 / 7 | 20 / 0 / 4 |  | 9 / 1 / 5 | 7 / 3 / 0 |
| pause length error, ms (RMS) |  | 383 | 271 |  | 233 | 170 |
| after a comma (12, 8): pauses, their mean ms | 8, 682 | 12, 218 | 9, 362 | 3, 493 | 8, 206 | 1, 330 |
| after a full stop (12, 5) | 9, 501 | 12, 656 | 12, 482 | 5, 504 | 5, 650 | 5, 486 |
| **melody** | | | | | | |
| F0 median, Hz | 87.6 | 96.0 | 89.6 | 89.1 | 96.6 | 89.1 |
| 5th to 95th percentile, semitones from the voice's own median | -4.9 to +5.5 | -6.3 to +3.4 | -4.6 to +4.7 | -4.6 to +5.2 | -6.4 to +3.5 | -4.7 to +5.2 |
| a phrase's highest word, st over the clone's median | +4.9 | +5.1 | +5.0 | +4.9 | +5.0 | +4.8 |
| its height error, st (RMS) |  | 2.4 | 2.2 |  | 2.3 | 2.3 |
| its place in the phrase (0 start, 1 end) | 0.27 | 0.19 | 0.16 | 0.35 | 0.22 | 0.21 |
| on the same word as the clone's |  | 52 of 81 | 52 of 81 |  | 25 of 37 | 25 of 37 |
| slope through a phrase, st/s | -2.32 | -3.33 | -3.63 | -2.95 | -3.71 | -3.97 |
| statement (71, 31): ends at, st | -3.3 | -4.5 | -4.0 | -3.5 | -4.7 | -4.3 |
| statement: fall from the last word's top, st | -4.5 | -6.6 | -5.3 | -5.2 | -6.9 | -5.5 |
| comma (12, 8): ends at, st | -1.6 | -0.4 | -1.7 | -2.2 | -0.4 | -1.9 |
| comma: rise from the last word's bottom, st | +0.3 | +1.8 | -0.1 | -0.6 | +1.4 | +0.1 |
| yes/no question (1, 2): ends at, st | +2.7 | +6.2 | +3.5 | +2.3 | +5.4 | +3.4 |
| wh-question (3, 2): ends at, st | -2.2 | -4.1 | -4.0 | -4.1 | -5.0 | -4.5 |
| **contour** | | | | | | |
| distance of word levels, st (RMS) |  | 2.93 | 2.58 |  | 2.40 | 2.13 |
| three points a word, st (RMS) / correlation |  | 3.23 / 0.39 | 2.91 / 0.44 |  | 2.80 / 0.55 | 2.54 / 0.57 |
| each line's mean taken out |  | 2.65 / 0.46 | 2.50 / 0.52 |  | 2.38 / 0.58 | 2.33 / 0.60 |
| words inside a phrase: level, st | +0.5 | +1.9 | +0.8 | +0.4 | +1.8 | +0.5 |
| function words: level, st | -0.2 | +0.6 | -0.2 | -0.4 | +1.0 | -0.1 |
| accented words: level, st | +1.6 | +3.5 | +2.9 | +1.7 | +3.2 | +2.7 |
| nuclear words: level, st | -1.0 | -0.2 | -1.0 | -1.0 | -0.6 | -1.3 |
| first word of a phrase: level, st | +0.8 | +2.0 | +1.9 | +1.3 | +2.6 | +2.4 |
| **loudness** | | | | | | |
| correlation of word levels |  | 0.35 | 0.40 |  | 0.28 | 0.34 |
| accented and nuclear words, dB from the line's median word | -0.1 | +0.8 | +0.3 | -0.1 | +0.8 | +0.3 |
| last word of a sentence, dB | -1.4 | -0.5 | -1.5 | -1.1 | -0.5 | -1.4 |

Read: on the held-back lines the pitch now sits where his does (median 89.1 Hz both, the same
5th and 95th percentile), function words and the words between accents are at his level (were a
semitone and more over it), commas end as his do, sentence ends are as long as his, pauses are
in the wrong place 3 times where it was 6, and the contour is 0.27 semitones nearer (2.40 to
2.13). What did not move: the correlation of the contours (0.55 to 0.57) and which word of a
phrase is the highest (25 of 37): Tract puts its peak on the first accent every time, the clone
on a later word in a third of the phrases, and nothing in the text was found that says when.

What is still off, by the same table:

- Accented words are a semitone higher than his on average (+2.7 against +1.7) while their tops
  are the same: his accents are still narrower peaks than Tract's. m3 is the price of keeping
  the top of the range.
- Phrases start higher and fall more steeply (first word +2.4 against +1.3; slope -4.0 against
  -3.0 st/s). A good part is the carrier set: the clone says "Say" low and lifts the word after
  it, Tract accents "Say" as the first content word. Without that set the slopes are -2.4
  against -1.7 (the plan's, held back).
- The last word before a comma is as it was in length (387 against his 394 held back, 373
  against 433 tuning: 20 commas in all).
- The first word of a phrase measures longer in Tract's audio (236 ms a syllable held back)
  than in its plan (225), against his 212: the difference between the two Tracts is the
  voice's onset, not a rule of timing, and the rest is within what the tuning lines disagree
  about (198 against 201 in the plan).

## Guards

**The recogniser** (`tools/wer_sets.py`, faster-whisper small.en, as LISTEN.md; the four sets
rendered with `say --list`, as Ultron, the throat alone, fast solver), errors over words:

| | Harvard (240) | Ultron (116) | carrier words (72) | manner (292) | all (720) |
|---|---|---|---|---|---|
| before (main at 724aff5; ULTRON.md's "throat alone") | 41 (17.1%) | 5 (4.3%) | 34 (47.2%), 9 of 24 target words | 25 (8.6%) | 105 |
| after | 43 (17.9%) | 5 (4.3%) | 44 (61.1%), 9 of 24 | 23 (7.9%) | 115 |
| after, with the accents as loud as before (l2 off) | 47 (19.6%) | 5 (4.3%) | 35 (48.6%), 9 of 24 | 29 (9.9%) | 116 |

Ten words more in 720, and where they fall depends on l2. With the softer accents the three
sets of sentences are where they were (71 errors before, 71 after) and the carrier set loses
ten, all in its frame: "Say" and "again" ("Save me the pen", "Say Church N.", and one line
heard as "See you in the next video!", which alone counts four); the target words are heard as
before, 9 of 24. With the accents as loud as before the carrier set is where it was and the
sentences lose ten. ULTRON.md says the Harvard set loses a few words to any change of the voice
(two changes that should not matter cost 2 and 7 of 356), so ten of 720 is at the edge of that;
l2 was kept because it does not cost the sentences anything, is nearer to him, and scores
higher below.

The carrier set alone, the final settings with one change taken back (`TRACT_SPEECH`): loudness
as before 33, l2 off 35, l1 off 42, sentence ends x1.4 41, the melody as before 41, rate 0.90
39. So of its ten words, nine are the softer accents and nothing else stands out of the noise.

**The judge** (`tools/judge.py`: UTMOS's predicted naturalness, 1 to 5, and the speaker
embedding's likeness to the clone and to the film clips; means per set, the same 94 lines):

| | natural: h | u | w | m | like the clone: h | u | w | m | like the film: h | u | w | m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 3.10 | 3.26 | 3.50 | 3.12 | 0.076 | 0.071 | 0.079 | 0.073 | 0.103 | 0.100 | 0.071 | 0.097 |
| after | 3.17 | 3.31 | 3.51 | 3.15 | 0.092 | 0.089 | 0.115 | 0.088 | 0.104 | 0.113 | 0.100 | 0.104 |
| after, l2 off | 3.13 | 3.27 | 3.45 | 3.08 | 0.092 | 0.091 | 0.113 | 0.085 | 0.104 | 0.112 | 0.094 | 0.101 |

Small and all one way: predicted naturalness up on every set (0.01 to 0.07), likeness to the
clone up on every set (by 0.015 to 0.036 on a scale where the same man on two days is 0.6 to
0.8: it is a different voice still, this crate does not change the voice). Nothing was tuned
to either.

**Tests.** `cargo test -p english -p prosody -p voice` and the server's against the stand-in
pass. Singing is untouched: songs take `english::Options::default()` (Klatt's own numbers), and
the song tests (14) and the voice's sung reply hold their written notes as before. Three speech
tests were rewritten for what changed (the comma's tune, the accent on a strong final function
word, a comma that is run on), one bound was moved (the loudness step with emphasis at twice the
liveliness, 0.5 to 0.6 dB a frame), the calibration test follows the clone's register (median
85 to 93 Hz), and one line of the voice crate's chunk test got a comma between two longer
phrases. A reply's tracks are now cut to the frame count of its length: the join of speech and
song could leave one frame too many, which the new timings brought out in a test.

## Not done, not verified

- **Nobody has heard it.** Every number here is an instrument's. The rules that change what a
  listener notices first are t4 (some commas now have no pause at all) and m6 (no rise before a
  comma): both follow the clone on the held-back lines, and both are one setting each to take
  back (`timing.short_phrase_syllables = 0`; `continuation_low 0.15`, `continuation_rise 0.50`,
  `continuation_nuclear 0`).
- **Questions.** Eight lines in all. A yes/no question ends 3 semitones over the median now
  (his 2.3 to 2.7, by way of m1); his one-word question "Worthy?" is high throughout where
  Tract's starts low and rises. Not enough to make a rule of.
- **Creak.** Where his voice goes at the very end of a sentence cannot be measured in pitch;
  a creaky end would be a matter of the voice quality (`voice::Character`), not of this crate.
- **The actor himself.** The clone is the reference Filip chose; the film's two clips
  (ULTRON.md) are too short for any of this.
- **Emphasis, exclamations, dashes, ellipses, colons**: none in the 94 lines; their settings
  are as they were.
