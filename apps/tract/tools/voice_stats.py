#!/usr/bin/env python3
"""Pitch, range and pace of a voice from WAV files: what "near his film voice" is measured against.
   voice_stats.py file.wav[:text] ...   (text = the words spoken, for syllables per second)
Pitch by YIN (de Cheveigné & Kawahara 2002) every 10 ms; speech = frames above -35 dB of the loudest."""
import sys, wave, re
import numpy as np

def read(path):
    w = wave.open(path)
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    x = x.reshape(-1, ch).mean(axis=1) / (2 ** (8 * sw - 1))
    return x, sr

def yin(x, sr, fmin=55.0, fmax=400.0, hop=0.01, win=0.04, thresh=0.15):
    W, H = int(win * sr), int(hop * sr)
    tmin, tmax = int(sr / fmax), int(sr / fmin)
    f0, rms = [], []
    for s in range(0, len(x) - W - tmax, H):
        fr = x[s:s + W + tmax]
        rms.append(np.sqrt(np.mean(fr[:W] ** 2)) + 1e-12)
        d = np.array([np.sum((fr[:W] - fr[t:t + W]) ** 2) for t in range(tmax + 1)])
        c = d[1:] * np.arange(1, tmax + 1) / (np.cumsum(d[1:]) + 1e-12)
        c = np.concatenate([[1.0], c])
        idx = np.where(c[tmin:] < thresh)[0]
        if len(idx) == 0:
            f0.append(0.0); continue
        t = idx[0] + tmin
        while t + 1 <= tmax and c[t + 1] < c[t]:
            t += 1
        a, b, g = c[t - 1], c[t], c[t + 1] if t + 1 <= tmax else c[t]
        den = a - 2 * b + g
        tt = t + (0.5 * (a - g) / den if abs(den) > 1e-12 else 0.0)
        f0.append(sr / tt)
    return np.array(f0), 20 * np.log10(np.array(rms))

def syllables(text):
    # vowel groups, a rough count; the English crate will give the real one
    words = re.findall(r"[a-zA-Z']+", text.lower())
    n = 0
    for w in words:
        g = len(re.findall(r"[aeiouy]+", w))
        if w.endswith('e') and not w.endswith(('le', 'ee')) and g > 1: g -= 1
        n += max(1, g)
    return n

def stats(path, text=None):
    x, sr = read(path)
    f0, db = yin(x, sr)
    speech = db > db.max() - 35
    v = f0[(f0 > 0) & speech]
    st = 12 * np.log2(v / 100.0)
    out = {
        'file': path.split('/')[-1], 'seconds': round(len(x) / sr, 2),
        'voiced_frames': len(v),
        'f0_median_hz': round(float(np.median(v)), 1),
        'f0_p5_p95_hz': [round(float(np.percentile(v, 5)), 1), round(float(np.percentile(v, 95)), 1)],
        'range_st_p5_p95': round(float(np.percentile(st, 95) - np.percentile(st, 5)), 1),
        'speech_seconds': round(float(speech.sum()) * 0.01, 2),
    }
    if text:
        out['syllables'] = syllables(text)
        out['syll_per_s_speech'] = round(out['syllables'] / out['speech_seconds'], 2)
    return out

if __name__ == '__main__':
    for a in sys.argv[1:]:
        p, _, t = a.partition(':')
        if not t and p.endswith('.wav'):
            try: t = open(p[:-4] + '.txt').read()
            except OSError: t = None
        print(stats(p, t))
