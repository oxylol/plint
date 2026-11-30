# Listening to the voice

How the English voice (`src/score.rs`, `src/render.rs`) was checked and tuned: a speech
recogniser's word error rate (WER) on three sets, the pitch and pace against Ultron's film voice,
the singing against the written notes, and the speed. Every change was made one at a time and
measured on all three sets; the log is below. The recogniser is a stand-in for a listener, not
the goal: no change was kept that makes the voice louder, harsher or stranger to please it.

## The sets

`listen/`, one `name<TAB>text` line each (`say --list` renders them):

- `harvard.tsv`: the Harvard sentences, lists 1-3 (30 sentences, 240 words). IEEE Recommended
  Practice for Speech Quality Measurements, IEEE Trans. Audio and Electroacoustics 17(3),
  225-246, 1969, Appendix C (doi:10.1109/TAU.1969.1162058); text from
  cs.columbia.edu/~hgs/audio/harvard.html, fetched 2026-11-30.
- `ultron.tsv`: ten lines in Ultron's manner, written for this check (116 words).
- `words.tsv`: 24 words in "Say ___ again.", together every General American vowel (15, and
  ɚ ə) and consonant (24).

## How to run it

```
CARGO_TARGET_DIR=/mnt/storage/plint/tract/target-say ~/.cargo/bin/cargo build --release -p voice --bins
apps/tract/tools/listen.sh DIR [--opt key=value ...]     # renders the sets into DIR, then the WER
apps/tract/tools/wer_sets.py --rescore DIR crates/voice/listen/*.tsv   # again from DIR/asr.tsv
```

`listen.sh` runs `say --list` (3 lines at a time, one thread each) and `tools/wer_sets.py`
(faster-whisper small.en, beam 5, as `asr.py`): per set the WER (errors over all its words), the
words missed and what was heard. Numbers written as digits count as words ("5" is "five"). A
setting of the score can be changed without building: `--opt key=value` (`ScoreOptions::set`).
For looking inside: `cargo run --release -p voice --example probe -- "text" [from_ms to_ms]
[--formants]` prints every 2.5 ms the phone, the narrowest section of the tract, the pressures
below and above the glottis and in the mouth, or the tube's formants; `tools/phone_stats.py`
gives each phone's level, voicing and spectral centroid in a WAV.

## The log

WER per set, errors/words. Each line is the one before it plus the change.

| # | change | Harvard | Ultron | words |
|---|---|---|---|---|
| e00 | the builder as first written: VTL's rules for German, with English phones, approximants, flap, glottal stop, aspiration only where marked, no final devoicing | 0.163 (39/240) | 0.086 (10/116) | 0.903 (65/72) |
| e01 | a consonant after a pause is in place before the voice starts (VTL starts the first segment's gestures at t = 0; the builder had dropped that, and every phrase that starts with a consonant began with a short "uh": "Did Dan" was heard "It didn't") | 0.154 (37) | 0.078 (9) | 0.792 (57) |
| e02 | voiced stops: a small velic leak (VO 0.1) during the closure, for a voice bar. Rejected: "box" heard "marks", "birch" "can" (nasal); fixed only the carrier's "again" | 0.171 (41) | 0.121 (14) | 0.486 (35) |
| e03 | affricates: the fricative follows the closing gesture at once and holds to 30 ms before the end, one glottal opening for CH (VTL's split leaves no fricative gesture after a short English closure: the shifted fricative gesture ends before the closure does). Kept: "huge river", "watch the judge", "each child chose" now heard; "birch canoe" worse | 0.158 (38) | 0.095 (11) | 0.792 (57) |
| e04 | the lung pressure falls 60 ms before the end of a breath group, not 120 (VTL's 120 ms took the voice off the last phone of every phrase: final nasals and "garbage" were half voiceless) | 0.150 (36) | 0.103 (12) | 0.611 (44) |
| e05 | a fricative's oral gesture at least 80 ms (short English fricatives, DH and V of 35-50 ms, never reached their constriction with VTL's timing). Neutral on the sets, kept as the sound is right | 0.150 (36) | 0.086 (10) | 0.639 (46) |
| e06 | approximants' gestures 20 ms later (end 35 ms before the segment's end). Rejected | 0.163 (39) | 0.095 (11) | 0.653 (47) |
| e07 | speech diphthongs hold their first vowel for 35% of the diphthong. Rejected | 0.158 (38) | 0.129 (15) | 0.639 (46) |
| e08 | (from e05) approximants' gestures start 30 ms earlier (85 ms before the segment). Kept | 0.142 (34) | 0.086 (10) | 0.653 (47) |
| e09 | ... 50 ms earlier. Rejected | 0.171 (41) | 0.069 (8) | 0.639 (46) |
| e10 | (from e08) /ɹ/ also puts en-ER on the vowel tier. The probe showed why /ɹ/ was weak: F3 only fell to about 2100 Hz (target 1665) in "breeze", because a consonant overlapping another controls only its own articulator (VTL), so the bunched tongue of /ɹ/ was averaged with the B's shape until 20 ms before the vowel took over. With en-ER on the vowel tier F3 reaches about 1870 Hz and the r-colouring lasts into the vowel. Kept: "breeze", "read verse", "rat" heard | **0.138 (33)** | **0.043 (5)** | **0.611 (44)** |
| e11 | dark /l/ (LX) also puts en-UH on the vowel tier. Same words heard; not kept | 0.138 (33) | 0.043 (5) | 0.611 (44) |
| e12 | e10 again, from the committed defaults and `tools/listen.sh` | 0.138 (33) | 0.043 (5) | 0.611 (44) |
| e13 | aspirated stops release at the end of their segment and aspirate into the vowel (Klatt's durations count the aspiration in the vowel, rule 11; VTL's builder in the stop, so P_h T_h K_h get closures of only 25-35 ms). Rejected: "the tall rider" heard "the tolerator", "clear spring" "Glierspring"; the carrier words gained 3 | 0.175 (42) | 0.043 (5) | 0.569 (41) |

The defaults of `ScoreOptions` are e10 (= e12). Start to end: Harvard 16.3% → 13.8%, Ultron
8.6% → 4.3%, carrier words 90% → 61%.

Tried on smaller probe sets and not taken further (no gain or worse): faster articulators (the
time constants of lips, tongue tip and body divided by 1.5 or 3), shorter VOTs for B D G
(5/8/12 ms), velic leaks of 0.03 and 0.06, and, by editing a WAV, an added voice bar in the
closure of /b/ (the recogniser still heard "Save it again" for "Say beat again").

## What still fails (e10)

- Harvard, 33 of 240: "a" at the start of a sentence heard as "the" (4); r-less or r-weak words
  ("far" as "foul", "short" as "shard", "reared" as "trailed", "colt" as "cold"); /ɑ/ heard as
  British "part" for "pot" and as "sack" for "sock"; "tea" as "the" and "helps" as "house" in one
  sentence; "the girl at the booth" as "the burlata booth"; "planks" as "legs"; plurals lost
  ("lemons", "bonds").
- Ultron, 5 of 116: function words only ("that" as "there", "you" as "to"/"we", "are" as
  "were", "every" as "ever").
- Carrier words, 44 of 72, most from the frame: "Say" before a labial or dental is heard as
  "save"/"safe" (15 times), and "again" after a consonant-final word as "pen"/"the pen" (9).
  The target words themselves: 6 of 24 exactly, and "rat" as "red", "caught" as "card", "dog"
  as "talk", "yellow" as "hello", "wet" as "word", "cut" as "God", "pot" as "part". "Beat
  again" alone is heard right, "I said beat again" too: the frame's "Say" + consonant is what
  goes wrong, not the word. In "I said ___ again." (a diagnostic, not one of the sets) 11 of
  24 target words are heard; the misses are /ʌ ɑ ɔ/ swapped ("cut" as "card", "caught" as
  "cut", "pot" as "part"), "bait" as "wait", "bit" as "it", "bird" as "word", "goat" as
  "code" (the flapped T of "goat again", right for American English), and short words lost
  between "said" and "again". Voiced stops in clusters still sound voiceless ("Big dogs bark":
  "TikTok's back"): their closures are silent, as the oral pressure reaches the lung pressure
  within 5 ms of the closure in this tube model.

## Pitch and pace

`tools/voice_stats.py` (YIN, frames within 35 dB of the loudest) on the ten Ultron lines (e10),
pooled, against the film clips' calm numbers:

| | output | film (calm) |
|---|---|---|
| F0 median | 96.4 Hz | 90-98 Hz |
| F0 p5-p95 | 65.6-115.3 Hz | about 70-120 Hz |
| range p5-p95 | 9.8 st | 9-14 st |
| pace, whole lines (pauses, 0.1 s lead, 0.3 s tail) | 3.52 syl/s | about 3-3.5 syl/s |
| pace, over the voiced frames only | 4.36 syl/s | |

The Harvard set: median 94.5 Hz, p5-p95 66.0-115.8 Hz, 9.7 st, 3.33 syl/s over whole lines.
The low end is a little lower than the film's (the statement-final fall to about 63 Hz).

## Singing

`examples/sing_notes.rs` renders a reply and writes its notes; `tools/sing_check.py` measures
them. SONG.md's three examples (Daisy Bell, Twinkle Twinkle, the reply that talks, sings and
talks), 42 notes:

- Pitch: every note's track is within 6.3 cents of the written pitch. In the audio, YIN puts 39
  of 42 notes within 20 cents (most within 5); the three others are /i/ notes ("sy", "me", "zy",
  +20 to +45 cents by YIN), which an autocorrelation over the same stretch puts at +10, +5 and
  +0.5 cents: YIN is pulled by the strong F1 near the second and third harmonic, the voice is
  on pitch.
- Onsets: where a consonant ends on the beat, the vowel reaches its level (within 6 dB) after the
  consonant's quietest point: 21 of 36 within 30 ms of the beat. Stops are on time (D, G, K 0 to
  +20 ms; T +38); fricatives late by 35-45 ms (F, V, DH, HH: the vowel's level comes after the
  glottis has closed); sonorant onsets (W, M, N, R, Y) read 25-70 ms early, as they are almost
  as loud as the vowel and this measure has no edge to find there. Vowel-initial syllables
  (sung legato from the vowel before) have no onset to measure.

## Speed

A two-sentence reply ("I have no wish to frighten you. I simply want you to listen.", 4.87 s of
audio with lead and tail) on 3 synthesis threads plus the score builder, Plint's i5-4690 while
another build ran: 4.2-4.3 s (0.86-0.88 s per second of audio), first audio after 363-382 ms.
Each stretch between pauses is its own score: the first is built (about 350 ms) while nothing
else runs, the next ones while the one before is synthesised. The closure search was VTL's
step by step (867 and 1185 ms for the two scores); it now doubles and bisects over the same
2.5 ms grid (350 and 522 ms), and a test checks that it puts the same gestures as VTL's.
Synthesis alone: 0.78 s per second of audio on 3 threads, 2.35 on one.

## Level

`GAIN` 4 on VTL's samples (+12 dB): the sets peak at -5 to -9 dBFS (mean -6.9), RMS about
-24 dBFS over whole lines; a soft limit above 0.9 so loud singing never clips. Nothing in the
sets reached it.
