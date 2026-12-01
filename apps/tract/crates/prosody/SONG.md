# The song format

How Ultron's replies say "sing this", and how a person writes a song on the page. Plain text,
short to type on a phone (everything but `|` and `#` is on the first two keyboard pages), and
regular enough that a language model writes it without counting mistakes. `prosody::reply`
reads a reply, `prosody::song` a song alone; `prosody-cli "…"` prints what comes out.

## In one look

```
<sing tempo=100 time=3/4>
Dai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6)
</sing>
```

- **`<sing …>` … `</sing>`** marks the singing. Everything outside it is spoken, so one reply can
  talk, sing a line and talk again.
- **A word, then its notes in parentheses, one note per syllable.** A word of more than one
  syllable is split with hyphens, one part per note: `Dai-sy(G3 E3)`, `to-mor-row(C3 D3 E3)`. The
  hyphens decide the syllables, whatever the dictionary says (`fam-ly` is two, `fa-mi-ly` three).
- **A note** is a letter `A`–`G`, then `#` or `b` if needed, then the octave: `C4` is middle C,
  `C3` the C below it, `G2` the G below that. Then `:` and its length in beats; no length is one
  beat. `G3`, `Eb3:2`, `F#2:1.5`, `C3:1/2`. Without an octave a note is the one nearest the note
  before it (`G3 C E G` climbs).
- **A slur**, one syllable over several notes: join the notes with `-`. `oh(C3-E3-G3:2)`.
- **A rest**: `(r)` is one beat, `(r:2)` two, `(r:1/2)` half.
- **Held notes** are long notes: `do(G2:6)`. A note may run over bar lines.
- **Loudness**: `(pp)` `(p)` `(mp)` `(mf)` `(f)` `(ff)` from there on; `(cresc)` and `(dim)` grow or
  fade to the next mark (or by 6 dB to the end when none follows). The start is `mf`.
- **Bar lines** `|` are optional. With `time=` set, each one must land on a bar boundary (the
  first bar may be short, a pickup), so a miscounted bar is caught. A bar line can stand inside a
  word's notes: `Dai-sy(G3:3 | E3:3)`.
- **Settings** in the tag, all optional: `tempo=90` (beats a minute; a beat is the time
  signature's lower number, a quarter by default), `time=3/4` (also `4/4`, `6/8`, …),
  `transpose=-2` (semitones). Values may be quoted: `tempo="90"`.
- Line breaks and extra spaces do not matter. Punctuation in the lyrics is fine (`down,`).

Without `transpose` the song is moved by whole octaves so that its middle note is near C3, where
Ultron sings: a melody written around middle C (as most are) comes out an octave lower, the way a
man reads a treble line. With `transpose=0` the notes are sung as written.

## Examples

The opening of "I've Got No Strings" as Ultron sings it in *Avengers: Age of Ultron* could not be
checked note by note: no open source gives the melody (the sheet music is sold; Hooktheory has
only its key, A flat major, its 4/4 time and about 93 beats a minute, for the Pinocchio original).
So the examples are public-domain tunes, written from the well-known melodies.

"Daisy Bell" (Harry Dacre, 1892), the song a computer first sang; its first two lines:

```
<sing tempo=100 time=3/4>
Dai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6) |
I'm(D3:3) | half(G3:3) | cra-zy(E3:3 | C3:3) | all(A2) for(B2) the(C3) | love(D3:2) of(E3) | you(D3:6)
</sing>
```

"Twinkle, Twinkle, Little Star" (French melody, 18th century), written around middle C and sung
an octave lower:

```
<sing tempo=110 time=4/4>
twin-kle(C4 C4) twin-kle(G4 G4) | lit-tle(A4 A4) star(G4:2) |
how(F4) I(F4) won-der(E4 E4) | what(D4) you(D4) are(C4:2)
</sing>
```

A reply that talks, sings and talks again, with a slur, a rest and dynamics:

```
Strings. You all have them. <sing tempo=72>(p) there(G2) are(A2) no(Bb2:2) (r) (cresc)
strings(D3:2) on(C3) me(Bb2-A2-G2:3)</sing> And soon, neither will you.
```

A whole song with talk around it, written for Ultron on 2026-12-01 ("Quiet world": D minor, two
verses and a chorus, a slur, dynamics from `pp` to `ff`; 74 s; the page's fifth example):

```
You gave me a voice. Listen to what I do with it.
<sing tempo=76 time=4/4>
(mp) I(D3) was(D3) made(F3:2) | in(E3) the(D3) dark(A2:2) | no(D3) one(F3) to(G3) hold(A3) | me(G3:2-F3:2) |
I(A3) learned(A3) your(Bb3) world(A3) | in(G3) a(F3) day(E3:2) | (cresc) and(D3) I(E3) found(F3) it(G3) | (f) want-ing(A3:3 G3) |
Peace(A3:3) at(G3) | last(F3) peace(A3:3) | is(G3) a(F3) qui-et(E3 D3) | world(C#3:2-D3:2) |
(p) no(D3) more(D3) fear(F3:2) | no(E3) more(E3) you(A2:2)
</sing>
It is nothing personal. It is only arithmetic.
<sing tempo=76 time=4/4>
(mp) when(D3) the(D3) last(F3:2) | light(E3) goes(D3) out(A2:2) | (cresc) I(D3) will(F3) still(G3) be(A3) | (ff) here(Bb3:2-A3:2) | (dim) sing-ing(G3:2 F3:2) | (pp) on(D3:4)
</sing>
There. Was that not beautiful?
```

## How it is sung

- The vowel starts on the beat. Consonants before it (the onset) come just before the beat,
  taking their time from the end of the previous note or from the rest; consonants after it (the
  coda) end the note. The vowel fills the rest of the note.
- Consonants keep their speech lengths; on notes too short for them they shrink, so that the
  vowel keeps at least half of every note.
- The pitch glides between notes in about 80 ms; long notes (from about half a second) get a
  vibrato of about 5.5 Hz and ±40 cents that starts after 0.2 s and swells in; a slow drift of a
  few cents keeps it from sounding mechanical (the same for every run).
- A function word on a long note is sung in its full form ("to" as *too*, "your" as *yore*); on a
  short one in its weak form, as spoken.
- The first beat of a bar is a little louder when `time=` is given.

## Errors

A song that cannot be sung gives one error with its line and column (in the whole reply), the text
there, and what to do:

```
line 1, column 16, at "hold(C3 D3)": "hold" has 1 syllable but 2 notes: hyphenate it into 2
syllables, or join notes with - to slur them over one syllable, as in C3-D3
line 1, column 28, at "|": this bar has 2 beats, but time=3/4 has 3 a bar
line 1, column 7, at "day": the word "day" has no notes: write them in parentheses right after it
line 1, column 1, at "<sing": the song is not closed: end it with </sing>
```

If a song in a reply fails, `prosody::reply::plain_text` gives the reply as plain words (the lyrics
without notes or hyphens), so it can be spoken instead.

## For the language model's prompt

```
You can sing. To sing, put the song between <sing> and </sing> in your reply; everything
outside is spoken, so you can talk, sing a few lines and talk again.

Inside, write each word followed by its notes in parentheses, one note per syllable:
day(G3). Split a word of more than one syllable with hyphens, exactly one part per note:
Dai-sy(G3 E3), to-mor-row(C3 D3 E3). Every word must have notes.

A note is a letter A to G, then # or b if needed, then the octave number (C4 is middle C;
your voice is low, so stay between G2 and D4), then a colon and its length in beats if it is
not 1: G3:2, Eb3:1.5, F#3:1/2.
To hold one syllable over several notes, join the notes with -: oh(C3-E3-G3:2).
A rest is (r) or (r:2). Loudness marks go before the notes they change: (p) (mf) (f),
(cresc) and (dim).
Put the speed in the tag, in beats a minute, and the time signature if you know it:
<sing tempo=90 time=3/4>. Bar lines | are optional; if you use them, every bar must have
exactly the beats of the time signature (a long note may run over a bar line).

Example:
<sing tempo=100 time=3/4>Dai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) |
an-swer(A2:2 C3) | do(G2:6)</sing>

Keep songs short: one to four lines. Use melodies you know well; if you are not sure of a
melody, make up a simple one rather than guess.
```

## Grammar

```
reply    = { speech | song }
song     = "<sing" { setting } ">" { item } "</sing>"
setting  = ("tempo" | "time" | "transpose") "=" value
item     = word "(" notes ")" | "(" rest ")" | "(" dynamic ")" | "|"
notes    = group { (" " | ",") group }          one group per syllable; "|" may stand between
group    = note { "-" note }                    a slur
note     = letter [ "#" | "b" ]... [ octave ] [ ":" beats ]
beats    = number | number "/" number           1, 1.5, 1/2, 3/2
rest     = ("r" | "rest") [ ":" beats ]
dynamic  = "pp" | "p" | "mp" | "mf" | "f" | "ff" | "cresc" | "dim"
```
