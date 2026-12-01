#!/usr/bin/env python3
"""The colour of a voice in numbers, to set the simulated throat against the actor's clips:
   timbre.py name=file.wav[,file.wav...] ...        (a table, one column per name)
   timbre.py --json out.json name=...               (the same, and the long-term spectrum)

Over the voiced frames (YIN finds a pitch, within 30 dB of the loudest), at 16 kHz:
 - the long-term average spectrum in 1/3-octave bands, dB against its own mean (the voice's colour
   without its level), and the fall from 0.1-1 kHz to 1-4 kHz and to 4-8 kHz;
 - the spectral slope of the harmonics (dB an octave, 100 Hz to 4 kHz);
 - formants by LPC (Burg, order 18 at 16 kHz, pre-emphasis 0.97): the medians of F1 to F4, and the
   length of a uniform tube with the same F3 and F4 (c = 35000 cm/s; F3 = 5c/4L, F4 = 7c/4L);
 - H1-H2 (the first two harmonics, dB: breathy is high, pressed is low), the cepstral peak
   prominence (dB: a clear, regular voice is high), jitter (cycle to cycle, %) from YIN's pitch;
 - the share of creak: voiced frames below 70 Hz.
"""
import sys, wave, json
import numpy as np
from scipy.signal import resample_poly, lfilter

SR = 16000

def read(path):
    w = wave.open(path)
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    x = x.reshape(-1, ch)[:, 0] / (2 ** (8 * sw - 1))
    g = np.gcd(int(sr), SR)
    return resample_poly(x, SR // g, sr // g)

def yin(x, sr, fmin=50.0, fmax=300.0, hop=0.01, win=0.04, thresh=0.3):
    W, H = int(win * sr), int(hop * sr)
    tmin, tmax = int(sr / fmax), int(sr / fmin)
    f0, rms = [], []
    for s in range(0, len(x) - W - tmax, H):
        fr = x[s:s + W + tmax]
        rms.append(np.sqrt(np.mean(fr[:W] ** 2)) + 1e-12)
        a = fr[:W]
        # difference function by correlation
        e0 = np.sum(a * a)
        cs = np.concatenate([[0.0], np.cumsum(fr * fr)])
        et = cs[np.arange(tmax + 1) + W] - cs[np.arange(tmax + 1)]
        corr = np.correlate(fr, a, mode='valid')[:tmax + 1]
        d = e0 + et - 2 * corr
        c = d[1:] * np.arange(1, tmax + 1) / (np.cumsum(d[1:]) + 1e-12)
        c = np.concatenate([[1.0], c])
        idx = np.where(c[tmin:] < thresh)[0]
        if len(idx) == 0:
            f0.append(0.0); continue
        t = idx[0] + tmin
        while t + 1 <= tmax and c[t + 1] < c[t]:
            t += 1
        if t + 1 > tmax or t < 1:
            f0.append(sr / t); continue
        aa, b, g = c[t - 1], c[t], c[t + 1]
        den = aa - 2 * b + g
        f0.append(sr / (t + (0.5 * (aa - g) / den if abs(den) > 1e-12 else 0.0)))
    return np.array(f0), 20 * np.log10(np.array(rms))

def burg(x, order):
    """Burg's method: the LPC polynomial a (a[0] = 1)."""
    f = x.astype(np.float64).copy(); b = f.copy()
    a = np.array([1.0])
    for m in range(order):
        ff, bb = f[m + 1:], b[m:-1]
        den = np.dot(ff, ff) + np.dot(bb, bb)
        k = -2.0 * np.dot(ff, bb) / den if den > 0 else 0.0
        a = np.concatenate([a, [0.0]]); a = a + k * a[::-1]
        fn = ff + k * bb; bn = bb + k * ff
        f[m + 1:], b[m + 1:] = fn, bn
    return a

def formants(frame):
    fr = lfilter([1, -0.97], [1], frame) * np.hamming(len(frame))
    a = burg(fr, 18)
    r = np.roots(a)
    r = r[np.imag(r) > 0]
    f = np.angle(r) * SR / (2 * np.pi)
    bw = -np.log(np.abs(r)) * SR / np.pi
    keep = (f > 200) & (f < 5500) & (bw < 500)
    return np.sort(f[keep])

THIRD = [100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300]

def analyse(files):
    spec_sum, n_frames = None, 0
    F = [[], [], [], []]
    h1h2, cpp, f0s, jit, slopes = [], [], [], [], []
    N = 1024
    win = np.hanning(N)
    freqs = np.fft.rfftfreq(N, 1 / SR)
    for path in files:
        x = read(path)
        f0, db = yin(x, SR)
        top = db.max()
        hop = int(0.01 * SR)
        prev = 0.0
        for i, (f, d) in enumerate(zip(f0, db)):
            if f <= 0 or d < top - 30:
                prev = 0.0; continue
            s = i * hop
            fr = x[s:s + N]
            if len(fr) < N:
                break
            f0s.append(f)
            if prev > 0:
                jit.append(abs(1 / f - 1 / prev) * (f + prev) / 2)
            prev = f
            S = np.abs(np.fft.rfft(fr * win)) ** 2
            spec_sum = S if spec_sum is None else spec_sum + S
            n_frames += 1
            # harmonics
            def harm(k):
                lo, hi = np.searchsorted(freqs, [k * f * 0.92 - 8, k * f * 1.08 + 8])
                return 10 * np.log10(S[lo:hi + 1].max() + 1e-20)
            h1h2.append(harm(1) - harm(2))
            ks = np.arange(1, int(4000 / f) + 1)
            hs = np.array([harm(k) for k in ks])
            if len(ks) >= 8:
                slopes.append(np.polyfit(np.log2(ks * f), hs, 1)[0])
            # cepstral peak prominence
            logS = 10 * np.log10(S + 1e-20)
            cep = np.abs(np.fft.irfft(logS))
            q = np.arange(len(cep)) / SR
            lo, hi = int(SR / 300), int(SR / 50)
            pk = lo + np.argmax(cep[lo:hi])
            sel = slice(int(0.001 * SR), int(0.025 * SR))
            p = np.polyfit(q[sel], cep[sel], 1)
            cpp.append(20 * np.log10(cep[pk] / max(np.polyval(p, q[pk]), 1e-9)))
            fm = formants(x[s:s + int(0.03 * SR)])
            # the first four in their usual ranges
            for j, (a, b) in enumerate([(250, 900), (800, 2300), (1800, 3200), (2900, 4500)]):
                c = fm[(fm >= a) & (fm <= b)]
                if len(c):
                    F[j].append(c[0])
    ltas = 10 * np.log10(spec_sum / max(n_frames, 1) + 1e-20)
    bands = []
    for fc in THIRD:
        lo, hi = np.searchsorted(freqs, [fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)])
        bands.append(10 * np.log10(np.sum(spec_sum[lo:hi + 1]) / max(n_frames, 1) + 1e-20))
    bands = np.array(bands); bands -= bands.mean()
    def band(a, b):
        lo, hi = np.searchsorted(freqs, [a, b])
        return 10 * np.log10(np.sum(spec_sum[lo:hi]) + 1e-20)
    med = lambda v: float(np.median(v)) if len(v) else float('nan')
    f3, f4 = med(F[2]), med(F[3])
    f0s = np.array(f0s)
    return {
        'voiced_s': n_frames * 0.01,
        'f0_median': med(f0s), 'f0_p5': float(np.percentile(f0s, 5)), 'f0_p95': float(np.percentile(f0s, 95)),
        'creak_share': float(np.mean(f0s < 70)),
        'F1': med(F[0]), 'F2': med(F[1]), 'F3': f3, 'F4': f4,
        'tube_cm_F3': 5 * 35000 / (4 * f3), 'tube_cm_F4': 7 * 35000 / (4 * f4),
        'h1_h2_db': med(h1h2), 'cpp_db': med(cpp), 'jitter_pct': 100 * med(jit),
        'slope_db_oct': med(slopes),
        'low_minus_mid_db': band(100, 1000) - band(1000, 4000),
        'low_minus_high_db': band(100, 1000) - band(4000, 8000),
        'thirds': dict(zip(THIRD, [round(float(b), 1) for b in bands])),
        'ltas': [round(float(v), 2) for v in ltas], 'ltas_hz': SR / N,
    }

def main():
    args = sys.argv[1:]
    out = None
    if args and args[0] == '--json':
        out, args = args[1], args[2:]
    res = {}
    for a in args:
        name, files = a.split('=', 1)
        res[name] = analyse(files.split(','))
    names = list(res)
    keys = ['voiced_s', 'f0_median', 'f0_p5', 'f0_p95', 'creak_share', 'F1', 'F2', 'F3', 'F4', 'tube_cm_F3', 'tube_cm_F4',
            'h1_h2_db', 'cpp_db', 'jitter_pct', 'slope_db_oct', 'low_minus_mid_db', 'low_minus_high_db']
    print(f"{'':20}" + ''.join(f"{n:>12}" for n in names))
    for k in keys:
        print(f"{k:20}" + ''.join(f"{res[n][k]:12.2f}" for n in names))
    print('1/3-octave bands, dB against the mean:')
    for fc in THIRD:
        print(f"{fc:>18} Hz" + ''.join(f"{res[n]['thirds'][fc]:12.1f}" for n in names))
    if len(names) > 1:
        ref = np.array(list(res[names[0]]['thirds'].values()))
        for n in names[1:]:
            d = np.array(list(res[n]['thirds'].values())) - ref
            print(f"{n}: RMS distance of the bands from {names[0]}: {np.sqrt(np.mean(d ** 2)):.2f} dB")
    if out:
        json.dump(res, open(out, 'w'))

if __name__ == '__main__':
    main()
