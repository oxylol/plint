# Ultron's voice

What makes the fitted speaker (VocalTractLab's JD3, a German man, with the English shapes) into
Ultron, how each part was set against the actor's voice, and what the numbers say. Filip asked
on 2026-12-01 that it sound like Ultron ("which it currently does not"), with a switch between
the throat alone and the throat with the film's effect, "to compare and tune towards the actor".

Two things, kept apart:

- **the character** (`voice::Character::ultron()`, applied by `Voice::load`): what is his in
  the throat itself. All physics. This is the dry signal.
- **the film's layer** (`voice::effect`): what a studio did to the actor. Signal processing
  after the throat. Dry and wet go out side by side; the page's EFFECT switch picks one.

## The actor's clips

`data/ultron/voice/ultron-ref.wav` and `ultron-ref-b.wav` (the clips his VoiceStudio clone is
made from; not in git): 14.5 s, 24 kHz, two lines of the film. Film sound, so the actor through
whatever the studio did, with no silence between the words. Everything below is measured on
these two lines and on the same two lines spoken by Tract (`tools/timbre.py`):

```
/mnt/storage/plint/tract/asr/.venv/bin/python apps/tract/tools/timbre.py \
  actor=data/ultron/voice/ultron-ref.wav,data/ultron/voice/ultron-ref-b.wav  tract=a.wav,b.wav
```

It gives, over the voiced frames: the long-term spectrum in third-octave bands (against its own
mean, so the level does not count) and its RMS distance from the first name's; H1-H2 (the first
two harmonics: higher is a softer, breathier voice); the cepstral peak prominence (how regular
the voice is: a synthetic buzz is very high); jitter; the harmonics' slope; low against middle
and high bands; formant medians by LPC.

## What was measured

On the actor's two lines, by `tools/timbre.py` (2026-12-01):

| | the actor | before (JD3, modal) | Ultron, throat alone | Ultron, with the film's layer |
|---|---|---|---|---|
| spectrum: RMS distance of the third-octave bands from the actor's | 0 | 4.8 dB | 3.3 dB | 1.8 dB |
| low (0.1-1 kHz) over middle (1-4 kHz) | 17.6 dB | 12.0 | 16.1 | 18.0 |
| low over high (4-8 kHz) | 30.4 dB | 32.9 | 29.1 | 30.2 |
| harmonics' slope | -8.1 dB/octave | -7.0 | -8.0 | -8.0 |
| H1-H2 | 2.1 dB | -0.8 | 1.8 | 1.2 |
| cepstral peak prominence | 12.5 dB | 20.6 | 14.5 | 13.2 |
| jitter | 0.66% | 0.44 | 0.68 | 0.62 |
| F0 median (p5-p95) | 90 Hz (56-128) | 94 (66-115) | 94 (66-115) | the same |
| F1 median (LPC) | 357 Hz | 485 | 475 | 382 |

The bands themselves (dB against each one's own mean), where the three differ most:

| band | the actor | before | throat alone | with the layer |
|---|---|---|---|---|
| 315 Hz | 12.8 | 8.6 | 6.2 | 11.0 |
| 400 Hz | 13.5 | 6.4 | 6.5 | 10.6 |
| 630 Hz | 1.1 | 9.1 | 7.5 | 4.3 |
| 800 Hz | -3.6 | 3.8 | 3.1 | -1.4 |
| 1.6 kHz | -7.0 | -1.7 | -4.5 | -5.4 |
| 2.5 kHz | -8.8 | -2.5 | -6.1 | -6.7 |
| 3.15 kHz | -11.5 | -6.0 | -9.7 | -10.3 |
| 5 kHz | -16.0 | -20.9 | -16.2 | -15.9 |
| 6.3 kHz | -16.7 | -22.9 | -16.8 | -16.8 |

The actor's pitch goes lower than Tract's (p5 56 Hz against 66) and he creaks a little more
(12% of the voiced frames below 70 Hz against 9%): not changed here, it is prosody's floor.
The formant medians are rough (LPC on film sound) and are not what the settings were chosen
by; the bands and the source measures are.

Read: the fitted speaker is too bright and far too regular (a buzz): 6 dB too much between 1 and
4 kHz against the lows, the folds closing harder than his (H1-H2), every period like the last
(CPP 21 against 12). The character brings each of these to the actor's side. What is left in
the dry signal is a hump the actor has at 315-400 Hz and a hollow at 630-800 Hz, which no
setting of the throat moved (a throat up to 18% longer, a less open jaw and an open velum were tried: the
jaw at 30% takes the 630-800 Hz away and the vowels with it; the velum makes it worse). That
part is the equaliser of the film's layer.

## The character

| what | value | why |
|---|---|---|
| throat length | 1.06 | a larger body: every resonance lower by the same ratio, the shapes as fitted (`VocalTract::tube_length_scale`, applied to the tube's lengths; 1 is VocalTractLab's tube to the bit) |
| folds apart (modal XB, XT) | 0.0197, 0.0305 cm (VTL's "breathy" shape; modal is 0.0102, 0.0204) | less energy above 1 kHz, H1 up |
| chink (CA) | 0.10 cm² (0.05) | breath through the voice |
| phase lag (PL) | 0.9 rad (1.22) | H1-H2 to the actor's 2 dB |
| double pulsing (DP) | 0.2 (0.05) | every second pulse opens a tenth less: his gravel; brings CPP from 18 to 14 and jitter to his 0.7% |
| flutter (FL) | 40% (25) | slow wander of the pitch |
| aspiration (AS) | -8 dB (-10) | breath noise in the voice |
| gain | 1.45 | the softer voice is 3.3 dB quieter at the same lung pressure |

Only the "modal" shape of the geometric glottis is changed, so every voiced sound has it and the
consonants' own glottal gestures are VocalTractLab's.

## The film's layer

- **The close microphone** (measured): two bells, +6.5 dB at 360 Hz (Q 1.8) and -6 dB at 690 Hz
  (Q 2.2), fitted to the band differences left after the character (a free fit asks for 8 dB
  each and stops at the limit: two lines are not enough to trust that).
- **The twin, the shell, the room** (set by hand, lightly): a second voice 22 cents lower and
  14 to 38 ms behind at -8 dB; three damped feedback delays of 2.9, 4.4 and 6.1 ms fed with the
  voice above 300 Hz at -17 dB (a voice inside metal); five early reflections and a tail of
  0.28 s at -19 dB. The clips do not show how the film did it: their averaged cepstrum has no
  peak that stays put between 0.5 and 8 ms and the long-term spectrum no regular ripple, so
  there is no fixed short delay to copy. These three are for Filip's ear.
- A soft knee, and a gain that keeps the wet signal as loud as the dry one (within 0.5 dB on the
  two lines), so the switch compares the sound and not the level.

## Words

The recogniser (LISTEN.md's three sets, faster-whisper small.en), errors over words:

| | Harvard | Ultron lines | carrier words | all |
|---|---|---|---|---|
| before (JD3, modal) | 13.8% (33/240) | 4.3% (5/116) | 61.1% (44/72), 6 of 24 target words | 19.2% (82/428) |
| Ultron, throat alone | 17.1% (41) | 4.3% (5) | 47.2% (34), 9 of 24 | 18.7% (80) |
| Ultron, with the film's layer | 18.3% (44) | 6.9% (8) | 56.9% (41), 10 of 24 | 21.7% (93) |

The Harvard set was what the score's timings were tuned on with the old voice (LISTEN.md's
log), so any change of the voice loses a few of its words: two changes that should not matter
gave 15.4% and 6.9% (half a semitone lower: 37 and 8 words) and 15.0% and 3.4% (3% faster: 36
and 4). Against those, on Harvard and Ultron lines together (356 words; before 38, the two
controls 45 and 40):

| | errors |
|---|---|
| throat 5% longer, nothing else | 43 |
| throat 10% longer, nothing else | 47 |
| the voice quality at -6 dB aspiration, nothing else | 45 |
| both, 10% and -6 dB (the first candidate) | 50 |
| the character as it is (6%, -8 dB) | 46 |
| the same with the film's layer | 52 |

So the character costs the recogniser about as much as noise does, a tenth-longer throat a
little more (which is why it is 6% and not 10%: the spectrum's distance from the actor's is
the same for both, 3.3 dB), and the film's layer costs a few words more: the price of the
equaliser's cut at 690 Hz and of the second voice.

## Not done

- The actor's low first resonance in the throat itself (see above): it is in the film's layer.
- His manner beyond pitch and pace (LISTEN.md): where he pauses, which words he leans on.
- More of the actor: two lines are little. With more clean clips the same tools give a better fit.

## Round two (2026-12-01): against the clone

Filip listened and said it still needed to sound more human and more like Ultron: the tone, the
way he talks and the words; the voice and his manner. He chose his voice clone of the actor as
the thing to tune against. It has said 94 lines (`/mnt/storage/plint/tract/clone`, `index.tsv`;
the four sets in `listen/`), and three tools measure against it: `tools/judge.py` (likeness by
a speaker embedding, naturalness by UTMOS), `tools/manner.py` (timing and melody,
`crates/prosody/MANNER.md`), `tools/vowels.py` (his vowels one by one, SHAPES.md "Ultron's
vowels"). `tools/pc_say.sh` and `tools/pc_wer.sh` render and recognise on his PC.

On all 94 lines, the throat alone:

| | first night | + manner and jitter | + vowels half way |
|---|---|---|---|
| likeness to the clone (the film clips: 0.68; two different men: 0.1-0.3) | 0.075 | 0.115 | 0.145 |
| naturalness, UTMOS (1-5) | 3.23 | 3.26 | 3.27 |
| words wrong of 720 (Harvard, Ultron lines, carrier words, manner) | 105 | 116 | 115 |

What the measures showed on the way:

- Likeness is in the fine shape of the spectrum sound by sound. The clone's own LPC filter
  (order 20) driven by a plain pulse train keeps 0.53 of its 0.79, at order 8 only 0.13; Tract's
  filter with the same pulse train gives 0.01. A long-term equaliser changes nothing (Tract
  with the clone's long-term spectrum 0.055; the clone with Tract's 0.78).
- Double pulsing at 0.2 (the first night's gravel) put a line halfway between the harmonics
  (90th percentile +7.8 dB over its surroundings; the clone +2.8). It is back at 0.05, and the
  pitch wanders 2.5% at random instead (`render::Quality::jitter`): the line is gone (+0.8),
  likeness on six lines 0.056 to 0.082, UTMOS 3.07 to 3.14.
- The folds: soft (the character) likeness 0.145 and UTMOS 3.27; half way to modal 0.112 and
  3.40; modal 0.069 and 3.53; the words the same. The two measures pull apart, so this is for
  Filip's ear (clips in the listen folder). The soft folds also lift F1 by about 9%.
- No machine ear says "human": UTMOS gives the clone 2.1 and Tract 3.2 (NISQA and torchaudio's
  SQUIM likewise): they reward a clean signal. UTMOS is used between two versions of the same
  voice only.
- The first night's numbers above were against two film clips; the equaliser of the film's
  layer is still the one fitted to those and has not been fitted again to the clone.
