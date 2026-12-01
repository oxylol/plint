# Listening to the voice

How the English voice (`src/score.rs`, `src/render.rs`) was checked and tuned: a speech
recogniser's word error rate (WER) on three sets, the pitch and pace against Ultron's film voice,
the singing against the written notes, and the speed. Every change was made one at a time and
measured on all three sets; the log is below. The recogniser is a stand-in for a listener, not
the goal: no change was kept that makes the voice louder, harsher or stranger to please it.

The first log below (e00 to e13) was made with the speaker as fitted (JD3, modal voice:
`Character::plain()`, `say --character plain`) on the first three sets. The voice that speaks
now is Ultron's (`ULTRON.md`: its numbers on the same sets, and what a change of the voice does
to them, are there). The consonant round further down (e14 on) was made with Ultron's voice, on
six sets, with two recognisers and two controls for the noise of the measure.

## The sets

`listen/`, one `name<TAB>text` line each (`say --list` renders them):

- `harvard.tsv`: the Harvard sentences, lists 1-3 (30 sentences, 240 words). IEEE Recommended
  Practice for Speech Quality Measurements, IEEE Trans. Audio and Electroacoustics 17(3),
  225-246, 1969, Appendix C (doi:10.1109/TAU.1969.1162058); text from
  cs.columbia.edu/~hgs/audio/harvard.html, fetched 2026-11-30.
- `ultron.tsv`: ten lines in Ultron's manner, written for this check (116 words).
- `words.tsv`: 24 words in "Say ___ again.", together every General American vowel (15, and
  ɚ ə) and consonant (24).
- `manner.tsv`: thirty more lines for Ultron, most from the film (292 words).
- `pairs.tsv`: 94 minimal pairs for the consonants, one word a line in a neutral frame: voiced
  against voiceless stops at the start of a word, in a cluster, between vowels ("I said ___
  again.") and at its end ("The word is ___."), /r l w/, and plurals against the word without
  the /s/. The third column's first word is the group.
- `starts.tsv`: sixteen sentences: eight that start with "A", four of them again with "The",
  four with short function words inside (125 words).

The same texts said by Filip's voice clone (the first four sets; `/mnt/storage/plint/tract/clone`)
are what a person scores with the same recogniser: small.en hears Harvard 1.3% (3/240), the
Ultron lines 0% (0/116), the carrier words 20.8% (15/72, 20 of 24 target words), manner 0.7%
(2/292); medium.en 2.1% (5), 0.9% (1), 19.4% (14, 17 of 24), 0.3% (1). The carrier words are
the text's fault, not the throat's: the clone's "Say bit again" is "Save it again" too, "Say
bird again" "Savor it again", "Say boy again" "Same way again".

## How to run it

```
apps/tract/tools/listen.sh DIR [--opt key=value ...]     # renders the sets into DIR, then the WER
apps/tract/tools/wer_sets.py --rescore DIR crates/voice/listen/*.tsv   # again from DIR/asr.tsv
apps/tract/tools/pair_sounds.py DIR [DIR ...] -- crates/voice/listen/pairs.tsv   # the consonants of the pairs
```

`listen.sh` renders the sets (`say --list`) and hears them (`tools/wer_sets.py`:
faster-whisper small.en, beam 5, as `asr.py`; `LISTEN_MODELS="small.en medium.en"` for a second
recogniser): per set the WER (errors over all its words), the words missed and what was heard,
and for the pairs the target words heard by group. Both halves run on Filip's PC
(`tools/pc_say.sh`, `tools/pc_wer.sh`: this checkout's code there, all six sets rendered in 45 s
and heard in 4 minutes, medium.en in 17) or, with `LISTEN_ON=plint` or when the PC is off, here
(an hour when the box is busy; it needs `cargo build --release -p voice --bins` and
`CARGO_TARGET_DIR`). The two machines differ in the samples' last digits and the recogniser in
a word here and there (the baseline's carrier words: 34 errors here, 37 there), so a before and
an after come from the same machine. Numbers written as digits count as words ("5" is "five").
`pair_sounds.py` counts, by spelling, whether the consonant a pair tests was heard, whatever
became of the rest of the word ("dupe" for "dip" has its /d/). A setting of the score can be
changed without building: `--opt key=value` (`ScoreOptions::set`).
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

The defaults of `ScoreOptions` were e10 (= e12) to here (now e14, below). Start to end: Harvard 16.3% → 13.8%, Ultron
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

## The consonant round (2026-12-01)

Filip, after listening: "the words: sounds are mushy or wrong, consonants missing, words running
together, hard to follow". This round looked for the cause of each known fault in the physics
or in the score. The voice is Ultron's now (`Character::ultron()`), so the base is not e10's
row above but ULTRON.md's: Harvard 41, Ultron lines 5, carrier words 34.

### The measure and its noise

Everything in the table below was rendered and heard on Filip's PC, small.en, all six sets
(1221 words). Two controls that should not matter give the noise: half a semitone lower and 3%
faster.

| | Harvard | Ultron | words (targets) | manner | pairs (targets) | consonants of the pairs | starts | all |
|---|---|---|---|---|---|---|---|---|
| the voice before the round | 41 | 5 | 37 (8) | 24 | 76 (38) | 62/94 | 22 | 205 |
| control: `--pitch -0.5` | 42 | 4 | 44 (6) | 21 | 72 (38) | 65/94 | 23 | 206 |
| control: `--rate 1.03` | 45 | 5 | 44 (6) | 22 | 79 (33) | 58/94 | 22 | 217 |

So a set moves by up to 7 errors and the sum by up to 12 for no reason, and a group of nine
pairs by up to 3 (voiceless stops at the start of a word: 7, 7 and 4 of 9). medium.en on the
voice before the round: Harvard 23, Ultron 5, words 39 (8), manner 21, pairs 75 (40), 59/94,
starts 13, all 176; on the first control 25, 5, 39, 19, 68, 62/94, 16, all 172. The clone
(above) is the ceiling: 3 and 0 errors where Tract has 41 and 5.

### The faults and where they come from

- **Voiced stops heard as voiceless** (of nine /b d g/ at the start of a word, one was heard as
  voiced; "Big dogs bark": "TikTok's back"). Their closures were silent: the probe shows the
  mouth at the lung pressure 5 ms after the closure. The model's walls do give (`tds.rs`: mass,
  resistance and stiffness per section, and the sound of the wall is radiated: VocalTractLab
  can make a voice bar), but its wall resistance is five times the measured one (5000 against
  800-1600 dyn·s/cm³, for the sake of F1, says its source), so the walls take little at first
  (by a rough sum a flow of P/50, in cgs units), and the glottis leaks more than that: the chink
  between the arytenoids, 0.05 cm² in JD3's modal voice, 0.1 in Ultron's and in VTL's own
  "voiced-plosive" shape, passes about 140 cm³/s at once. The mouth fills, the pressure across the folds is gone, and the folds' swing (which
  goes with the root of that pressure) with it. With the chink shut only the pulses fill the
  mouth, the walls take them up (their time constant is 50 ms), and the voice goes on for the
  whole closure, 12 to 15 dB under the vowels, all of it below 400 Hz. Making the mouth larger
  (the larynx down, the pharynx wide) does nothing in this model: a section's pressure is
  worked out from the flows in and out, with no term for its volume changing.
- **/t/ and /d/ heard as /p/ and /b/** ("dip": "BIP", "tip": "beep"; "rare dish": "rare
  bitch" once the /d/ was voiced). Not mended in the defaults (`t_burst_s`). VTL's noise source at the teeth is a plosive's (below
  1.5 kHz) or a fricative's (to 5 kHz) by how far the sides of the tongue tip are raised (TS3:
  0 in the closure's shape, 1 in the fricative's): at the release of its /t/ there is nothing
  above 2 kHz (-85 dB against the loudest frame, then -30), where an English /t/ has its burst.
- **A stop before another stop is released** (`stop_overlap_s`, off; "said pat": between the
  two closures the tract opens for 20 ms and gives a voiced blip of -12 dB). VTL's builder releases every stop a VOT
  before its end: German. English holds the first closure until the second is made.
- **Aspirated stops**: the voice starts 25 ms after the release (the glottal gesture ends 7 to
  30 ms after it, and with English segment lengths the closure is only 45 ms), and the breath
  noise is 25 dB weaker above 2 kHz than the clone's in "pot" (-34 to -38 dB against -10); at
  the model's loudest setting (AS 0 dB; every glottal shape of JD3 has -10) still 13 dB. The
  bursts of /k g/ are the weakest (a wall source below 800 Hz at 0.4 of the fricatives' gain):
  in a cluster with /l r/, whose rounded lips are there before the release, they are heard as
  labials ("glass": "bless", "grow": "bro"). The noise sources are the engine's.
- **/l/ heard as /w/** ("lip": "whip", "lay": "way", "blade": "wait"). The tube has no side
  branch, so the lateral has no zero and is as loud as the vowel after it (-17 dB in "blade");
  with F2 near 1000 Hz, where the fit put it, that is a /w/. After another tongue tip
  consonant ("said lip", "slip") its gesture cannot start before the other's ends: 50 ms of it
  are left and F2 only comes down to 1300 Hz.
- **/r/ in a coda** ("dark", "short", "far"): F3 only reaches 1850-2170 Hz (target 1570). In
  "dark" the /k/'s gesture takes the tongue body while the /r/ is still on.
- **"A" at the start of a sentence heard as "The"**: a schwa of 78 ms that fades in on a
  breath while the lung pressure rises. A hard attack (below) changes the sound and not what
  is heard; both recognisers write "The". Its length is `english`'s and `prosody`'s.
- **"Say" before a labial heard as "save"**: the clone's is heard so too. The text's fault.
- **Plurals**: a final /z/ after /n/ or /d/ has 60 ms, its gesture cannot start before the
  other's ends, and the pressure falls from 60 ms before the end: the constriction is there for
  30 ms. Before a pause they are heard all the same (5 or 6 of 6); "lemons makes" inside a
  sentence is not.

### The log

Errors per set (of 240, 116, 72, 292, 376, 125 words; all: of 1221), in brackets the target
words heard (of 24 and 94); "consonants": `pair_sounds.py`, of 94. Each numbered line is the
last kept one plus the change; a letter is a change that was not carried on.

| # | change | Harvard | Ultron | words | manner | pairs | consonants | starts | all |
|---|---|---|---|---|---|---|---|---|---|
| | the voice before the round (e10 as Ultron) | 41 | 5 | 37 (8) | 24 | 76 (38) | 62 | 22 | 205 |
| e14 | voiced stops close with the voice as it is but without its chink (the glottal shape `voiced-closure`, a virtual target of -0.25 cm² as VTL's "stop" shape has one), from 40 ms before the closure to 70 ms before the release; not after a pause. Kept: seven of nine /b d g/ at the start of a word are heard as voiced (one before), eight of eight at its end (five) | 45 | 5 | 31 (11) | 26 | 54 (45) | 76 | 14 | 175 |
| e14a | a vowel after a pause starts with the folds together and the pressure up (a hard attack). Rejected: "A" is "The" as before | 46 | 5 | 31 (11) | 26 | 56 (45) | 79 | 15 | 179 |
| e14b | aspirated stops release at the end of their segment (e13 again) and the folds stay apart until 30 ms after the release: a closure of 85 ms, the voice 60 ms after the release. Not kept: Harvard loses five again | 50 | 5 | 30 (12) | 22 | 54 (45) | 77 | 17 | 178 |
| e14c | ... and the breath noise of an aspirated stop at the model's loudest (AS 0 dB). Not kept: no change, and louder | 51 | 5 | 30 (13) | 21 | 53 (46) | 77 | 18 | 178 |
| e14d | ... and T and D let go through the alveolar fricative's shape for 30 ms (before vowels, pauses and every approximant) | 47 | 6 | 30 (13) | 21 | 55 (45) | 73 | 14 | 173 |
| e14e | ... and a stop before a stop or nasal of another place is not released | 48 | 6 | 30 (13) | 26 | 56 (45) | 74 | 14 | 180 |
| e14f | ... and /l/ or /r/ after another tongue tip consonant ends its gesture 20 ms before its segment's end, not 55. Not kept | 47 | 6 | 30 (13) | 28 | 53 (47) | 76 | 14 | 178 |
| e14g | (from e14e) the onset /l/ is JD3's own lateral (F2 1450-1900 Hz). Not kept: no more /l/ heard (3 of 6), and it is a German /l/ | 46 | 6 | 29 (13) | 26 | 59 (42) | 71 | 13 | 179 |
| e14h | ... and a fricative before a pause is held 40 ms longer and a voiced one opens its glottis from 30% on. Not kept: the plurals before a pause were heard already | 46 | 6 | 29 (13) | 26 | 57 (44) | 72 | 12 | 176 |
| e14i | ... and /r/ in a coda 30 ms earlier, the approximants' gestures faster (8 ms). Not kept | 43 | 9 | 30 (13) | 27 | 54 (48) | 76 | 10 | 173 |
| e14j | (from e14) T and D let go through the alveolar fricative's shape, and a stop before another stop is not released (e14d and e14e without the aspirated stops' changes). Not on: inside the noise, and it made "said rip" "said drip" (three of the six /r/ pairs) | 44 | 6 | 31 (11) | 27 | 50 (49) | 74 | 11 | 169 |

The defaults of `ScoreOptions` are e14: the voice bar, the one change the recogniser hears
beyond its noise (30 errors fewer in all, 22 of them in the pairs, 14 more of the pairs'
consonants; Harvard's four more are what the controls give). Everything after it is inside the
noise (169 to 180 against 175) and is left as a switch, off: `t_burst_s` and `stop_overlap_s`
(e14j: a measured fault behind each, the best sum of all, and the next to try by ear; since
that run the burst before an approximant is only made inside a word, which has not been
measured), `aspiration_in_vowel`, `aspirated_glottal_s` and `aspiration_db` (the voice 25 ms
after the release is a measured fault too, but the change cost Harvard words both times it was
tried: e13, e14b), `vowel_attack`, `approx_lead_after_tip_s`, `l_jd3`, `final_fric_hold_s`,
`final_fric_devoice_at`, `r_coda_extra_s`, `r_coda_lead_s`.

How the voice bar was found, on Plint before the PC was used (not comparable with the table to
the word): the first version took VTL's "voiced-plosive" folds, held the gesture to the release
and voiced stops after a pause as well. The pairs gained (voiced stops at the start of a word
8 of 9) but the voiceless ones were lost (2 of 9, from 7) and Harvard went from 41 to 60
errors. The chink stayed shut for 70 ms after every release, and Ultron's voice without its
chink is 8 dB louder and 10 dB brighter above 2 kHz: every vowel after a /b d g/ jumped out
("rare dish": "rare bitch", "Glue": "Bow" with 100 ms of voice before the release). Ending the
gesture 70 ms before the release brings the chink back as the stop lets go: the bar is as
strong (-13 to -16 dB against the loudest frame, through the whole closure) and the vowel
after it starts as the vowels do.

The second recogniser and the judge on the kept steps (`LISTEN_MODELS`, the lead's
`tools/judge.py` on the Harvard, Ultron and manner lines, 70 files):

| | medium.en: Harvard | Ultron | words | manner | pairs | consonants | starts | all | natural (UTMOS) | like the clone |
|---|---|---|---|---|---|---|---|---|---|---|
| before the round | 23 | 5 | 39 (8) | 21 | 75 (40) | 59 | 13 | 176 | 3.13 | 0.074 |
| control `--pitch -0.5` | 25 | 5 | 39 (7) | 19 | 68 (45) | 62 | 16 | 172 | 3.14 | 0.077 |
| e14 (the defaults) | not run | | | | | | | | 3.14 | 0.077 |
| e14j | 27 | 6 | 36 (10) | 23 | 61 (47) | 69 | 9 | 162 | 3.17 | 0.086 |

medium.en was run on e14j and not on e14 itself (the round was stopped there): with the voice
bar and the two switches it hears 14 errors fewer than before the round (the control: 4
fewer), the same direction as small.en. Neither judge is moved by any step (the two controls:
3.14 and 3.15, 0.077 and 0.072).

Tried on the probe and on short runs and not taken further: a back vowel on the vowel tier
under the consonant before an /l/ (F2 1307 against 1312 Hz); K and G let go through JD3's
palatal or uvular fricative (no more noise above 2 kHz, the release 15 ms later); the
voiceless stops' glottal gesture 30 and 45 ms before the closure instead of 10 (their closures
are silent after 30 ms either way); the lung pressure of a final fricative falling later
(1.6 dB).

### What still fails (e14)

- Voiceless stops after "said" are heard as /h/ or a voiced stop about as often as before
  ("cap": "help", "pear": "there", "town": "down"): the short voice onset time and the weak
  breath above. The bursts of /k g/ and of /p b/ are VTL's, low and weak.
- /l/ before a vowel (3 of 6 pairs heard, as before; "lake": "wake", "lay": "way") and in clusters
  ("played": "late", "blade": "wait"): the missing zero.
- "A" at the start of a sentence (still "The" most of the time, with either recogniser), "tea" as "the",
  "lemons makes" as "lemon makes", short function words ("are" as "were", "you" as "to"):
  lengths, which are `english`'s and `prosody`'s. A sentence-initial "A" has 78 ms; the plural
  /z/ after a nasal 60.
- Vowels, in the pairs more than anything else ("cab": "keb", "bet": "bad", "dug": "dog",
  "lock": "luck", "down": "done"): not this round's.
- "Say" + labial: the frame; the clone fails it too.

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
audio with lead and tail). Each stretch between pauses is its own score: the first is built
while nothing else runs (the first audio waits for it), the next ones while the one before is
synthesised. The closure search was VTL's step by step (867 and 1185 ms for the two scores); it
doubles and bisects over the same 2.5 ms grid, and a test checks that it puts the same gestures
as VTL's. Synthesis: worker threads work out the vocal tract shapes ahead, the calling thread
runs the acoustics (the glottis and the TdsModel, sample by sample, which cannot be split).

The speed round of 2026-12-01 (every change below gives the same samples to the last bit; the
tests against the C++ pass as they were). Seconds of computing per second of audio, each stage
alone on one thread, Plint's i5-4690:

| | before | after |
|---|---|---|
| the scores (closure searches) | 0.20 | 0.10 |
| the vocal tract shapes (`calculate_all`, `get_tube`) | 1.60 | 0.84 |
| the acoustics | 0.75 | 0.53 |
| a whole render, all threads together | 2.6 | 1.5 |

The whole render on 3 synthesis threads plus the score builder was 4.2-4.3 s (0.86-0.88 s per
second of audio) with the first audio after 363-382 ms. Measured again with two other jobs on
the box, before and after in turns: 4.54 s (0.93) and 462 ms before, 3.04 s (0.63) and 227 ms
after; on 4 threads 4.39 s and 3.13 s; the synthesis alone on 3 threads 4.01 s (0.82) and
2.72 s (0.56). The acoustics are the limit now: the calling thread is busy 0.56 s per second of
audio (it was 0.80), and a fourth thread adds nothing. The first score takes about 190 ms
(350 before).

What was changed:

- The shapes (`surface.rs`, `vocal_tract.rs`): a cross-section cuts eleven surfaces with a
  plane, 165 times a frame. Before each cut the C++ clears a flag on every vertex and edge of
  the surface: now a counter of the planes (a sixth of the time). The tile lists name a triangle
  once for every tile it lies in and the C++ cuts it each time: now once (the repeats changed no
  profile; their place in the C++ list still counts for its limit of 2048 cuts). A triangle
  with its three corners on one side of the plane is not cut: its edges are not looked at. The
  cuts read coordinates and corner numbers from short lists beside the 96-byte vertices and
  136-byte triangles, and walk the tiles' own lists instead of a copy.
- The acoustics (`tds.rs`): the Cholesky solve runs over row slices instead of index lists,
  does the forward substitution along with the factorization, and leaves out the products with
  the zeros outside a row's envelope where they cannot change the number. The network
  components of a section (a dozen divisions and roots) are kept while its geometry has the
  same bits: half of the sections never change. For the others, and for the new pressures and
  wall currents, each division is done for eight sections at once, which the compiler packs two
  to the divider's turn. A noise source that is off no longer clears its buffers every sample.
- The scores (`gestural_score.rs`): every closure check computes the curves, and each time all
  25 were cleared over their whole 60 s and the F0 curve converted to Hz over 60 s: now over the
  score's length.

Tried and left out: link-time optimisation, one codegen unit and `target-cpu=haswell` (the
same bits each time, no gain outside the noise of the measurement); the Cholesky envelope
copied into one short stretch of memory (3% slower); reusing a frame's shape when its
parameters repeat (at most 5% of the frames of a line do). Not built: the tube's interpolation, its
area filter and the moving sections' components do not depend on the acoustics and could be
worked out ahead by another thread, about a seventh of the calling thread's time, at the price
of 5 kB a sample handed between threads.

Two switches give up the last bits for more (`vtl::parallel::Options`, both off; `voice` reads
them from the environment; `crates/vtl/tests/options.rs` holds each to a tolerance):

| | whole render, 3 threads | calling thread busy | against the exact samples |
|---|---|---|---|
| exact | 3.04 s (0.63); all threads together 1.5 | 0.56 | |
| `TRACT_FAST_SOLVER=1` | 2.42 s (0.50) | 0.44 | 131-157 dB below the signal over five texts, the worst 50 ms 96 dB; the 16-bit WAV of the line above differs in 4 bytes |
| both | 2.26 s (0.46); all threads together 0.93 | 0.42 | as the next row |
| `TRACT_GEOMETRY_STEP=2` alone | 2.89 s (0.59); all threads together 1.45 to 1.04 | 0.54 | 12-26 dB below the signal (24-36 dB with the noise sources off) |

- `fast_solver`: the acoustics' equations (97 flows a sample) are solved by eliminating the
  flows from the ends of the branches inwards, without the fill and the one long chain of
  divisions of VTL's envelope Cholesky (`tds::SolverType::LeavesFirst`). The same solution up to
  rounding; nothing to hear is expected, and nothing can be seen in a 16-bit file.
- `geometry_step 2`: the vocal tract is worked out for every second frame (5 ms) and the tubes
  between are interpolated. Closures and releases move by up to about a millisecond and the
  noise is another draw of the same noise, so the samples differ much more than the sound should;
  it wants a listen and a word error rate before it is switched on. Steps 3 and 4 measure about
  the same.

On the quiet box afterwards (2026-12-01, the same line, 3 threads, as Ultron): exact 2.84-2.94 s
(0.58-0.60 s per second of audio), `TRACT_FAST_SOLVER=1` 2.30-2.31 s (0.47), first audio after
180-230 ms either way; a fourth thread changes nothing. The fast solver against the exact
samples on another line: 137 dB below the signal, the worst 50 ms 113 dB. The `tract` stack
runs with `TRACT_FAST_SOLVER=1`; `geometry_step` stays off (14 dB on that line: not the same
sound until someone has listened). Through the server and the page (scratch, real voice): a
line of 27 characters, one of 60 and a reply of 342 (24.7 s of audio) start to sound 0.52,
0.49 and 0.60 s after SPEAK and render at 0.49-0.57 s per second; a song with no pause in it is
one score, so Daisy Bell (29.3 s) starts after 1.7 s (its score takes 1.4 s).

To measure (the head of `crates/voice/examples/speed.rs` lists the stages; each prints a hash of
its bits, the same before and after a change that keeps the samples):

```
cargo build --release -p voice --bins --examples
S=$CARGO_TARGET_DIR/release/examples/speed
T="I have no wish to frighten you. I simply want you to listen."
perf stat -e task-clock,instructions $S render "$T" 3      # whole render: wall, calling thread, first audio
$S dump "$T" /tmp/line.frames                              # the frames, for the stages alone:
$S geometry /tmp/line.frames; $S acoustics /tmp/line.frames 2; $S synth /tmp/line.frames 3; $S score "$T" 2
TRACT_FAST_SOLVER=1 $S render "$T" 3; $S diff "$T" 3       # a switch, and each switch against the exact samples
TRACT_TIMING=1 $CARGO_TARGET_DIR/release/say "$T" -o /tmp/x.wav
```

## Level

`GAIN` 4 on VTL's samples (+12 dB): the sets peak at -5 to -9 dBFS (mean -6.9), RMS about
-24 dBFS over whole lines; a soft limit above 0.9 so loud singing never clips. Nothing in the
sets reached it.
