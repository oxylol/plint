#!/usr/bin/env python3
"""What each phone of a rendered line sounds like, in numbers: for the plan `say --plan` prints
and the WAV `say` made from the same text, per phone its level (mean and lowest RMS over 5 ms
frames, dB re full scale), how much of it is voiced (YIN), F0, and the spectral centroid (Hz).
   say --plan "text" > plan.txt; phone_stats.py file.wav plan.txt
A closure shows as a low minimum level, a fricative as a high centroid, a voiced stretch as a
voicing near 1."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voice_stats import read, yin


def main(wav, plan):
    x, sr = read(wav)
    hop = int(0.005 * sr)
    n = len(x) // hop
    rms = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) + 1e-9 for i in range(n)])
    db = 20 * np.log10(rms)
    f0, _ = yin(x, sr, fmin=50, fmax=300, hop=0.005, win=0.03)
    spec_win = int(0.02 * sr)
    for line in open(plan, encoding='utf-8'):
        c = line.split()
        if len(c) < 4: continue
        start, dur, sym = float(c[0]) / 1000, float(c[1]) / 1000, c[2]
        word = c[4] if len(c) > 4 else ''
        a, b = int(start / 0.005), max(int(start / 0.005) + 1, int((start + dur) / 0.005))
        seg = db[a:b]
        v = f0[a:min(b, len(f0))]
        voiced = float(np.mean(v > 0)) if len(v) else 0.0
        f0m = float(np.median(v[v > 0])) if np.any(v > 0) else 0.0
        s0, s1 = int(start * sr), int((start + dur) * sr)
        y = x[s0:s1]
        if len(y) >= 64:
            sp = np.abs(np.fft.rfft(y * np.hanning(len(y))))
            fr = np.fft.rfftfreq(len(y), 1 / sr)
            cent = float(np.sum(sp * fr) / (np.sum(sp) + 1e-12))
        else:
            cent = 0.0
        print(f'{start*1000:7.0f} {dur*1000:5.0f}  {sym:<4} {word:<10} level {np.mean(seg):6.1f} min {np.min(seg):6.1f}  voiced {voiced:4.2f}  f0 {f0m:5.0f}  centroid {cent:5.0f}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
