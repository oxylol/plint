#!/usr/bin/env python3
"""How well a rendered song keeps its notes: for each note the F0 sung (YIN, the median over the
note without its glides) against the written pitch in cents, and for each note that starts a
syllable the vowel's onset in the audio against the beat.
   sing_check.py out.wav        (out.notes.tsv beside it, from the voice crate's sing_notes example)
The onset is measured where a consonant ends on the beat: the first 5 ms frame after the
consonant's quietest frame that is within 6 dB of the vowel's level (the median over 40-160 ms
after the beat). A syllable that starts with its vowel, sung legato from the vowel
before, has no onset to measure. Prints one line per note (with the F0 of the track the voice
was given, to tell the score's error from the measure's) and the summary: notes within 20
cents, onsets within 30 ms."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voice_stats import read, yin

VOWELS = set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW AX AXR EL EN'.split())


def main(wav):
    x, sr = read(wav)
    f0, db = yin(x, sr, fmin=55, fmax=500, hop=0.005, win=0.04)
    notes, track, phones = [], [], []
    for line in open(wav[:-4] + '.notes.tsv'):
        c = line.rstrip('\n').split('\t')
        if c[0] == 'note':
            notes.append((float(c[1]), float(c[2]), float(c[3]), c[4], c[5] == '1'))
        elif c[0] == 'f0':
            track.append((float(c[1]), float(c[2])))
        elif c[0] == 'phone':
            phones.append((float(c[1]), float(c[2]), c[3]))
    track = np.array(track) if track else np.zeros((0, 2))
    fr = lambda t_ms: int(round(t_ms / 5.0))
    ok_pitch = ok_onset = n_onset = 0
    worst_c, worst_o = 0.0, 0.0
    for i, (a, b, hz, lyric, slurred) in enumerate(notes):
        L = b - a
        s0 = a + min(100.0, 0.3 * L)
        s1 = b - min(80.0, 0.2 * L)
        v = f0[fr(s0):fr(s1)]
        v = v[v > 0]
        if len(v) == 0:
            print(f'{a:8.0f} {lyric:>6} {hz:6.1f} Hz  no voice'); continue
        sung = float(np.median(v))
        cents = 1200 * np.log2(sung / hz)
        ok_pitch += abs(cents) <= 20
        worst_c = max(worst_c, abs(cents))
        line = f'{a:8.0f} {lyric:>6} {hz:6.1f} Hz sung {sung:6.1f} Hz {cents:+6.1f} cents'
        if len(track):
            tv = track[(track[:, 0] >= s0) & (track[:, 0] < s1), 1]
            if len(tv):
                line += f' (track {1200 * np.log2(np.median(tv) / hz):+5.1f})'
        # the consonant that ends on the beat (none: a vowel-initial syllable, sung legato
        # from the vowel before, has no onset to measure)
        cons = [p for p in phones if abs(p[1] - a) < 1.0 and p[2].rstrip('_h') not in VOWELS]
        if not slurred and cons:
            c0 = cons[0][0]
            ref = np.median(db[fr(a + 40):fr(a + 160)])
            k0, k1 = fr(c0), fr(a + 20)
            trough = k0 + int(np.argmin(db[k0:k1])) if k1 > k0 else k0
            onset = None
            for k in range(trough, fr(a + 120)):
                # (not also "voiced": YIN loses the voice in the glide between notes)
                if k < len(db) and db[k] >= ref - 6:
                    onset = k * 5.0; break
            n_onset += 1
            if onset is not None:
                d = onset - a
                ok_onset += abs(d) <= 30; worst_o = max(worst_o, abs(d))
                line += f'   {cons[0][2]:>4} -> vowel onset {d:+5.0f} ms'
            else:
                line += f'   {cons[0][2]:>4} -> vowel onset not found'
        print(line)
    print(f'{ok_pitch}/{len(notes)} notes within 20 cents (worst {worst_c:.1f}); '
          f'{ok_onset}/{n_onset} onsets within 30 ms of the beat (worst {worst_o:.0f} ms)')


if __name__ == '__main__':
    main(sys.argv[1])
