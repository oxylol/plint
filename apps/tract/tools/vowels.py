#!/usr/bin/env python3
"""A voice's vowels, one by one: F1-F4 at the middle of every vowel of a set of spoken lines
(at 20% and 80% for the diphthongs), per vowel class, with spread and counts. Made to measure
the clone of the actor (/mnt/storage/plint/tract/clone) and, with the same ruler, Tract's own
renders of the same lines, so the vowel shapes can be fitted to his vowels (SHAPES.md).

   vowels.py words   WAVDIR index.tsv words.json             the recogniser's word times (faster-whisper)
   vowels.py measure WAVDIR index.tsv tokens.tsv --say SAY [--rate R]
                     [--like TRACTDIR [--like-rate R] [--words words.json]]
                                                             every vowel token: where it is, F1-F4
   vowels.py table   tokens.tsv [--min-weight W]             per vowel class: medians, spread, counts
   vowels.py pair    his.tsv tract.tsv                       his vowels against Tract's, token by token
   vowels.py times   warped.tsv plan.tsv                     how far warped vowel times are from the true ones
   vowels.py targets his.tsv tract.tsv tube.tsv [--pull 1] [--pull3 1] [--pull4 1]
                     [--again his2.tsv,tract2.tsv,tube2.tsv]
                     [--min-pairs 6] [--max-se 0.35]
                                                             the fit's targets (sources/ultron-vowel-targets.tsv)
   vowels.py apart   new.tsv old.tsv                         how far apart the vowels are in two tables of shapes
                                                             (targets, or `fit_shapes --tube`)

Where a vowel is: the phones of each line come from Tract's own front end (`say --plan`, which
also gives their true times in a render by Tract: that is `measure` without --like). For another
voice, --like names a folder with Tract's render of the same lines: the other voice's audio is
warped onto it (dynamic time warping of mel cepstra and level, the mean cepstrum of each voice
taken off), and the plan's phone times are carried over. With --words the recogniser checks it:
a vowel whose middle is outside its word as the recogniser timed it is left out ("off").

Formants: Burg LPC as Praat's "To Formant (burg)" does it (resampled to twice the ceiling,
pre-emphasis from 50 Hz, Gaussian window of 25 ms), with six pole pairs (the clone's upper
formants are weak, and five pairs lose them), at three ceilings (4500, 5000, 5500 Hz); per
frame the poles with a bandwidth under 700 Hz, named F1-F4 by range and distance
(name_formants); per token the median over the frames of the middle 30% of the vowel (for a
diphthong 12-28% and 72-88%), then the median of the three ceilings. F3 and F4 may be missing.

Weights (the cleanest count most): the carrier words ("Say beat again.") 3, a word of one
syllable that is not a function word 2, other words 1, function words 0.5. Left out of the
tables: a vowel shorter than 50 ms, one before /ɹ/ or a dark /l/ in its word (coloured by it),
one where the voice is not voiced for 60% of the measured stretch, one without an F1 or F2, a
monophthong whose F1 or F2 moves more than a Bark over the measured stretch, and one the
recogniser puts elsewhere.

Run with the recogniser's venv: /mnt/storage/plint/tract/asr/.venv/bin/python."""
import sys, os, re, json, wave, subprocess
import numpy as np
from math import gcd
from scipy.signal import resample_poly

VOWELS = ['IY', 'IH', 'EY', 'EH', 'AE', 'AA', 'AO', 'OW', 'UH', 'UW', 'AH', 'AX', 'ER', 'AXR', 'AY', 'AW', 'OY']
DIPHTHONGS = {'EY', 'OW', 'AY', 'AW', 'OY'}
FUNCTION = set('''a an the of to and or but in on at for from with by as is are was were be been am it its
it's i you he she we they me my your his her our their them us that this these those there then than so
if not no do does did have has had will would can could shall should may might must what which who whom
when where how why all only into out up'''.split())
CEILINGS = [4500.0, 5000.0, 5500.0]


def bark(f):
    return 26.81 * f / (1960.0 + f) - 0.53


def hz(z):
    return 1960.0 * (z + 0.53) / (26.81 - (z + 0.53))


def norm_word(w):
    return re.sub(r"[^a-z0-9']", '', w.lower())


def read_wav(path):
    w = wave.open(path)
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    return x.reshape(-1, ch)[:, 0] / (2 ** (8 * sw - 1)), sr


def resample(x, sr, to):
    g = gcd(int(sr), int(to))
    return resample_poly(x, int(to) // g, int(sr) // g) if sr != to else x


def read_index(path):
    out = []
    for line in open(path, encoding='utf-8'):
        if not line.strip() or line.startswith('#'):
            continue
        c = line.rstrip('\n').split('\t')
        if len(c) >= 2:
            out.append((c[0], c[1]))
    return out


# ---------------------------------------------------------------------------------------------
# The plan: phones with Tract's times, grouped into words.
# ---------------------------------------------------------------------------------------------

def plan(say, text, rate=1.0):
    """[(start_s, dur_s, symbol, word)] from `say --plan`."""
    out = subprocess.run([say, '--rate', str(rate), '--plan', text], capture_output=True, text=True, check=True).stdout
    phones = []
    for line in out.splitlines():
        c = line.split()
        if len(c) >= 5:
            phones.append((float(c[0]) / 1000, float(c[1]) / 1000, c[2], c[4]))
    return phones


def plan_words(phones):
    """The plan's words in order: [{'word', 'phones': [index...]}]; a new word where the word
    changes or the phones are not adjacent in time (a pause)."""
    words = []
    for i, (s, d, sym, w) in enumerate(phones):
        new = not words or words[-1]['word'] != w
        if not new:
            ps, pd = phones[i - 1][0], phones[i - 1][1]
            new = s - (ps + pd) > 0.02
        if new:
            words.append({'word': w, 'phones': []})
        words[-1]['phones'].append(i)
    return words


def base(sym):
    return sym.split('_')[0]


# ---------------------------------------------------------------------------------------------
# The recogniser's word times.
# ---------------------------------------------------------------------------------------------

def cmd_words(wavdir, index, out):
    from faster_whisper import WhisperModel
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=2,
                     download_root=os.path.join(os.path.dirname(sys.executable), '..', '..', 'models'))
    res = {}
    for name, text in read_index(index):
        x, sr = read_wav(os.path.join(wavdir, name + '.wav'))
        segs, _ = m.transcribe(resample(x, sr, 16000).astype(np.float32), language='en', beam_size=5,
                               condition_on_previous_text=False, word_timestamps=True)
        ws = []
        for s in segs:
            for w in s.words or []:
                ws.append([round(float(w.start), 3), round(float(w.end), 3), w.word.strip()])
        res[name] = ws
        print(name, ' '.join(w[2] for w in ws), flush=True)
        with open(out + '.part', 'w') as f:
            json.dump(res, f, indent=0)
    os.replace(out + '.part', out)


def align_words(ref, hyp):
    """Levenshtein alignment of two word lists: for each ref index the hyp index it matches
    (equal words only), or None."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    out = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


# ---------------------------------------------------------------------------------------------
# The signal: voicing and level, and formants.
# ---------------------------------------------------------------------------------------------

HOP = 0.005


def voicing(x, sr):
    """Per 5 ms: is there a pitch (autocorrelation peak between 50 and 300 Hz above 0.45, level
    within 35 dB of the file's loudest), and the level in dB."""
    y = resample(x, sr, 8000)
    W, H = 320, 40
    lo, hi = 8000 // 300, 8000 // 50
    n = max(0, (len(y) - W - hi) // H)
    v = np.zeros(n, dtype=bool)
    db = np.full(n, -120.0)
    peak = np.zeros(n)
    for i in range(n):
        fr = y[i * H:i * H + W + hi]
        a = fr[:W]
        e0 = np.dot(a, a)
        db[i] = 10 * np.log10(e0 / W + 1e-12)
        if e0 <= 0:
            continue
        cs = np.concatenate([[0.0], np.cumsum(fr * fr)])
        et = cs[np.arange(hi + 1) + W] - cs[np.arange(hi + 1)]
        corr = np.correlate(fr, a, mode='valid')[:hi + 1]
        r = corr / np.sqrt(e0 * et + 1e-20)
        peak[i] = r[lo:].max()
    v = (peak > 0.45) & (db > np.percentile(db, 95) - 20)
    # the frame's centre is 20 ms after its start
    return v, db, 0.02


def voiced_share(v, t0, a, b):
    """The share of the 5 ms frames between a and b that are voiced."""
    ia, ib = int(round((a - t0) / HOP)), int(round((b - t0) / HOP)) + 1
    seg = v[max(0, ia):max(0, min(len(v), ib))]
    return float(np.mean(seg)) if len(seg) else 0.0


# ---------------------------------------------------------------------------------------------
# Another voice's times: its audio warped onto Tract's render of the same line.
# ---------------------------------------------------------------------------------------------

FHOP = 0.01


def features(x, sr):
    """Per 10 ms: 12 cepstral coefficients of a mel spectrum (without the level), their mean
    over the line's speech taken off (what is the voice's own colour, or a microphone's, goes
    with it), the level against the line's loudest (floored at -40 dB), and the slopes of all
    of these over 50 ms; each scaled to unit spread over the line."""
    from scipy.fft import dct
    y = resample(x, sr, 16000)
    y = np.concatenate([[y[0]], y[1:] - 0.97 * y[:-1]])
    N, H = 400, 160
    n = max(1, 1 + (len(y) - N) // H)
    idx = np.arange(N)[None, :] + H * np.arange(n)[:, None]
    fr = y[np.minimum(idx, len(y) - 1)] * np.hamming(N)
    S = np.abs(np.fft.rfft(fr, 512)) ** 2
    mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    edges = 700 * (10 ** (np.linspace(mel(80), mel(7600), 26) / 2595) - 1)
    freqs = np.fft.rfftfreq(512, 1 / 16000)
    fb = np.zeros((24, len(freqs)))
    for k in range(24):
        lo, c, hi = edges[k], edges[k + 1], edges[k + 2]
        fb[k] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    logmel = np.log(S @ fb.T + 1e-10)
    c = dct(logmel, type=2, norm='ortho', axis=1)[:, 1:13]
    e = 10 * np.log10(np.sum(fr * fr, axis=1) + 1e-12)
    e = np.maximum(e - np.percentile(e, 95), -40.0)
    speech = e > -25
    if speech.sum() > 5:
        c = c - c[speech].mean(axis=0)
    base_f = np.column_stack([c, e])
    pad = np.pad(base_f, ((2, 2), (0, 0)), mode='edge')
    delta = (2 * (pad[4:] - pad[:-4]) + (pad[3:-1] - pad[1:-3])) / 10
    f = np.column_stack([base_f, delta])
    f = f / (f.std(axis=0) + 1e-9)
    f[:, 12] *= 2.0      # the level counts double: silence on silence, speech on speech
    return f


def dtw_map(ft, fx):
    """Dynamic time warping of the features of Tract's render (ft) onto the other voice's
    (fx): a function from a time in Tract's render to the time in the other audio."""
    from scipy.spatial.distance import cdist
    D = cdist(ft, fx)
    n, m = D.shape
    A = np.full((n + 1, m + 1), np.inf)
    A[0, 0] = 0.0
    for i in range(1, n + 1):
        row, prev, d = A[i], A[i - 1], D[i - 1]
        for j in range(1, m + 1):
            a, b, c = prev[j - 1], prev[j], row[j - 1]
            row[j] = d[j - 1] + (a if a <= b and a <= c else (b if b <= c else c))
    i, j = n, m
    sums, counts = np.zeros(n), np.zeros(n)
    while i > 0 and j > 0:
        sums[i - 1] += j - 1
        counts[i - 1] += 1
        a, b, c = A[i - 1, j - 1], A[i - 1, j], A[i, j - 1]
        if a <= b and a <= c:
            i, j = i - 1, j - 1
        elif b <= c:
            i -= 1
        else:
            j -= 1
    jm = sums / np.maximum(counts, 1)
    jm = np.maximum.accumulate(jm)
    ti = np.arange(n) * FHOP + 0.0125
    return lambda t: float(np.interp(t, ti, jm * FHOP + 0.0125))


def burg(x, order):
    f = x.astype(np.float64).copy()
    b = f.copy()
    a = np.array([1.0])
    for m in range(order):
        ff, bb = f[m + 1:], b[m:-1]
        den = np.dot(ff, ff) + np.dot(bb, bb)
        k = -2.0 * np.dot(ff, bb) / den if den > 0 else 0.0
        a = np.concatenate([a, [0.0]])
        a = a + k * a[::-1]
        fn, bn = ff + k * bb, bb + k * ff
        f[m + 1:], b[m + 1:] = fn, bn
    return a


class Formants:
    """The signal resampled for each ceiling, and the formants of a frame around a time."""

    def __init__(self, x, sr):
        self.sig = {}
        for c in CEILINGS:
            fs = int(2 * c)
            y = resample(x, sr, fs)
            pre = np.exp(-2 * np.pi * 50.0 / fs)
            y = np.concatenate([[y[0]], y[1:] - pre * y[:-1]])
            self.sig[c] = (y, fs)

    def frame(self, t, c):
        y, fs = self.sig[c]
        half = int(0.025 * fs)  # Praat: the Gaussian window is twice the "window length" long
        i = int(round(t * fs))
        if i - half < 0 or i + half >= len(y):
            return []
        n = 2 * half + 1
        k = (np.arange(n) - half) / half
        win = (np.exp(-12.0 * k * k) - np.exp(-12.0)) / (1 - np.exp(-12.0))
        fr = y[i - half:i + half + 1] * win
        if np.dot(fr, fr) < 1e-14:
            return []
        a = burg(fr, ORDER)
        r = np.roots(a)
        r = r[np.imag(r) > 0]
        f = np.angle(r) * fs / (2 * np.pi)
        bw = -np.log(np.abs(r) + 1e-12) * fs / np.pi
        keep = (f > 150) & (f < c - 50) & (bw < 700)
        return name_formants(sorted(f[keep]))

    def at(self, a, b):
        """F1-F4 over the frames between a and b (every 5 ms, at least three frames): per
        ceiling the median of each formant over the frames that have it (at least half of them
        must); then the median over the ceilings. A formant not found is nan. Also how far F1
        and F2 move over the stretch (the larger of their ranges, Bark, at the middle ceiling).
        None when F1 or F2 is not found."""
        mid, span = 0.5 * (a + b), max(b - a, 0.012)
        ts = np.arange(mid - span / 2, mid + span / 2 + 1e-9, 0.005)
        per, move = [], np.nan
        for c in CEILINGS:
            rows = np.array([self.frame(t, c) for t in ts])
            ok = np.sum(~np.isnan(rows), axis=0) >= max(2, (len(ts) + 1) // 2)
            with np.errstate(all='ignore'):
                med = np.where(ok, np.nanmedian(np.where(np.isnan(rows), np.nan, rows), axis=0), np.nan)
            per.append(med)
            if c == CEILINGS[1] and ok[0] and ok[1]:
                z = bark(rows[:, :2])
                move = float(np.nanmax(np.nanmax(z, axis=0) - np.nanmin(z, axis=0)))
        per = np.array(per)
        with np.errstate(all='ignore'):
            f = np.where(np.sum(~np.isnan(per), axis=0) >= 2, np.nanmedian(per, axis=0), np.nan)
        if np.isnan(f[0]) or np.isnan(f[1]):
            return None
        return f, move


ORDER = 12


def name_formants(poles):
    """F1-F4 from a frame's poles (ascending): each the lowest pole in its range and far enough
    above the one before (F1 180-1000 Hz; F2 from 150 Hz above F1, 600-2600; F3 from 250 Hz
    above F2, up to 3300; F4 from 300 Hz above F3 or F2, 2700-4700); nan when there is none.
    With six pole pairs a broad peak can take two poles: the gaps keep that from being counted
    as two formants."""
    out = [np.nan] * 4
    f1 = [p for p in poles if 180 <= p <= 1000]
    if f1:
        out[0] = f1[0]
    lo = max(600.0, (out[0] if f1 else 0.0) + 150.0)
    f2 = [p for p in poles if lo <= p <= 2600]
    if f2:
        out[1] = f2[0]
        f3 = [p for p in poles if out[1] + 250 <= p <= 3300]
        if f3:
            out[2] = f3[0]
        top = out[2] if f3 else out[1]
        f4 = [p for p in poles if max(2700.0, top + 300) <= p <= 4700]
        if f4:
            out[3] = f4[0]
    return out


# ---------------------------------------------------------------------------------------------
# measure: every vowel token.
# ---------------------------------------------------------------------------------------------

def weight_of(name, word, n_vowels):
    carrier = name.startswith('w')
    if carrier and word not in ('say', 'again'):
        return 3.0
    if word in FUNCTION or (carrier and word in ('say', 'again')):
        return 0.5
    return 2.0 if n_vowels == 1 else 1.0


def cmd_measure(wavdir, index, out, say, rate, like, like_rate, words_json):
    heard = json.load(open(words_json)) if words_json else None
    rows = []
    for name, text in read_index(index):
        path = os.path.join(wavdir, name + '.wav')
        if not os.path.exists(path):
            continue
        x, sr = read_wav(path)
        fm = Formants(x, sr)
        v, db, t0 = voicing(x, sr)
        times = {}
        how = {}
        if like is None:
            phones = plan(say, text, rate)
            words = plan_words(phones)
            for i, p in enumerate(phones):
                times[i] = (p[0], p[0] + p[1])
                how[i] = 'plan'
        else:
            # Tract's render of the line (its phones' times are the plan's) warped onto this audio
            phones = plan(say, text, like_rate)
            words = plan_words(phones)
            xt, srt = read_wav(os.path.join(like, name + '.wav'))
            warp = dtw_map(features(xt, srt), features(x, sr))
            for i, p in enumerate(phones):
                times[i] = (warp(p[0]), warp(p[0] + p[1]))
                how[i] = 'warped'
            if heard is not None:
                # the recogniser's check: a vowel whose middle is not inside its word as the
                # recogniser timed it (50 ms to spare) is "off"; a word it heard as another is
                # "unheard"
                hw = heard.get(name, [])
                match = align_words([norm_word(w['word']) for w in words], [norm_word(w[2]) for w in hw])
                for w, j in zip(words, match):
                    for i in w['phones']:
                        if j is None:
                            how[i] = 'unheard'
                        else:
                            mid = 0.5 * (times[i][0] + times[i][1])
                            if not hw[j][0] - 0.05 <= mid <= hw[j][1] + 0.05:
                                how[i] = 'off'
        for w in words:
            idx = w['phones']
            n_vowels = sum(base(phones[i][2]) in VOWELS for i in idx)
            for k, i in enumerate(idx):
                sym = base(phones[i][2])
                if sym not in VOWELS or i not in times:
                    continue
                a, b = times[i]
                d = b - a
                prev = base(phones[idx[k - 1]][2]) if k > 0 else '#'
                nxt = base(phones[idx[k + 1]][2]) if k + 1 < len(idx) else '#'
                points = [('20', 0.12, 0.28), ('80', 0.72, 0.88)] if sym in DIPHTHONGS else [('50', 0.35, 0.65)]
                for point, p0, p1 in points:
                    got = fm.at(a + p0 * d, a + p1 * d) if d > 0.02 else None
                    # no voice there, no vowel there
                    if got is not None and voiced_share(v, t0, a + p0 * d, a + p1 * d) < 0.6:
                        got = None
                    cells = ['', '', '', '', '']
                    if got is not None:
                        cells = ['' if np.isnan(q) else f'{q:.0f}' for q in got[0]] + ['' if np.isnan(got[1]) else f'{got[1]:.2f}']
                    rows.append([name, f'{i}', w['word'], sym, point, prev, nxt, f'{a:.3f}', f'{d:.3f}',
                                 f'{weight_of(name, w["word"], n_vowels):g}', how[i]] + cells)
        print(name, flush=True)
    with open(out, 'w', encoding='utf-8') as fo:
        fo.write('line\ttoken\tword\tvowel\tpoint\tprev\tnext\tstart_s\tdur_s\tweight\tplaced\tF1\tF2\tF3\tF4\tmove\n')
        # the token's number is its phone's place in the line's plan, so two measurements of the
        # same lines pair up
        for r in rows:
            fo.write('\t'.join(r) + '\n')


# ---------------------------------------------------------------------------------------------
# table, pair, times.
# ---------------------------------------------------------------------------------------------

def read_tokens(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        head = f.readline().rstrip('\n').split('\t')
        for line in f:
            c = line.rstrip('\n').split('\t')
            r = dict(zip(head, c))
            r['dur_s'], r['start_s'], r['weight'] = float(r['dur_s']), float(r['start_s']), float(r['weight'])
            r['F'] = [float(r[k]) if r.get(k) else np.nan for k in ('F1', 'F2', 'F3', 'F4')] if r.get('F1') else None
            r['move'] = float(r['move']) if r.get('move') else np.nan
            rows.append(r)
    return rows


# A monophthong whose F1 or F2 moves more than this (Bark) over the measured stretch is on its
# way somewhere: not its middle. (It also drops a vowel whose F1 is so low that it hops between
# two harmonics from frame to frame: most of Tract's /i/ and /u/ once their F1 is under 300 Hz.)
MAX_MOVE = 1.0


def usable(r):
    if r['F'] is None or r['dur_s'] < 0.05 or r['next'] in ('R', 'LX', 'EL') or r['placed'] == 'off':
        return False
    return r['point'] != '50' or not r['move'] > MAX_MOVE


def stats(z, w):
    """Weighted median, quartile spread and count of the values that are there."""
    z, w = np.asarray(z, float), np.asarray(w, float)
    ok = ~np.isnan(z)
    if ok.sum() == 0:
        return np.nan, np.nan, 0, 0.0
    z, w = z[ok], w[ok]
    neff = w.sum() ** 2 / (w * w).sum()
    return wmedian(z, w), wquant(z, w, 0.75) - wquant(z, w, 0.25), int(ok.sum()), float(neff)


def wmedian(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(0.5 * w.sum(), c, v))


def wquant(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(q * w.sum(), c, v))


def classes():
    out = []
    for v in VOWELS:
        out += [(v, '20'), (v, '80')] if v in DIPHTHONGS else [(v, '50')]
    return out


def summarise(rows, min_weight=0.0):
    """Per (vowel, point): weighted medians of F1-F4 (in Bark, given in Hz), the quartile
    spread of F1-F3 in Bark, the count and the weight."""
    res = {}
    for v, p in classes():
        t = [r for r in rows if r['vowel'] == v and r['point'] == p and usable(r) and r['weight'] >= min_weight]
        if not t:
            continue
        w = [r['weight'] for r in t]
        med, iqr, n3 = [], [], 0
        for k in range(4):
            m, i, n, _ = stats([bark(r['F'][k]) for r in t], w)
            med.append(hz(m))
            iqr.append(i)
            if k == 2:
                n3 = n
        res[(v, p)] = {'n': len(t), 'n3': n3, 'w': sum(w), 'F': med, 'iqr': iqr, 'clean': sum(1 for r in t if r['weight'] >= 2)}
    return res


def cmd_table(path, min_weight):
    rows = read_tokens(path)
    res = summarise(rows, min_weight)
    print('vowel\tpoint\ttokens\twith F3\tclean\tweight\tF1\tF2\tF3\tF4\tIQR F1 Bark\tIQR F2 Bark\tIQR F3 Bark')
    for (v, p), s in res.items():
        print(f"{v}\t{p}\t{s['n']}\t{s['n3']}\t{s['clean']}\t{s['w']:g}\t" + '\t'.join(f'{x:.0f}' for x in s['F']) + '\t'
              + '\t'.join(f'{x:.2f}' for x in s['iqr'][:3]))
    skipped = sum(1 for r in rows if not usable(r))
    print(f'# {len(rows)} vowel points, {skipped} left out (no F1 or F2, unvoiced, under 50 ms, moving, before r or dark l, or placed elsewhere by the recogniser)')


def pairs(his_path, tract_path):
    """Token by token (the same line, the same vowel point): his formants against Tract's, in
    Bark. Per class: the pairs, the weighted medians of both, the weighted median of the
    differences, its quartile spread, and a standard error (the median's: 1.25 x IQR/1.35 /
    sqrt(effective n)). ER and AXR are one class here (one shape, en-ER)."""
    his = {(r['line'], r['token'], r['point']): r for r in read_tokens(his_path)}
    tract = {(r['line'], r['token'], r['point']): r for r in read_tokens(tract_path)}
    one = lambda v: 'ER' if v == 'AXR' else v
    res = {}
    for v, p in classes():
        if v == 'AXR':
            continue
        t = []
        for key, r in his.items():
            q = tract.get(key)
            if q is None or one(r['vowel']) != v or r['point'] != p or one(q['vowel']) != v:
                continue
            if usable(r) and usable(q):
                t.append((r, q))
        if not t:
            continue
        w = np.array([r['weight'] for r, _ in t])
        s = {'n': len(t), 'clean': sum(1 for r, _ in t if r['weight'] >= 2), 'w': float(w.sum()),
             'his': [], 'tract': [], 'd': [], 'iqr': [], 'se': [], 'nk': []}
        for k in range(4):
            zh = np.array([bark(r['F'][k]) for r, _ in t])
            zt = np.array([bark(q['F'][k]) for _, q in t])
            s['his'].append(hz(stats(zh, w)[0]))
            s['tract'].append(hz(stats(zt, w)[0]))
            m, i, n, neff = stats(zh - zt, w)
            s['d'].append(m)
            s['iqr'].append(i)
            s['nk'].append(n)
            s['se'].append(1.2533 * i / 1.349 / np.sqrt(neff) if n else np.nan)
        res[(v, p)] = s
    return res


def cmd_pair(his_path, tract_path):
    res = pairs(his_path, tract_path)
    print('vowel\tpoint\tpairs\twith F3\tclean\tweight\this F1\this F2\this F3\this F4\ttract F1\ttract F2\ttract F3\ttract F4'
          '\td F1 Bark\td F2 Bark\td F3 Bark\td F4 Bark\tIQR d F1\tIQR d F2\tIQR d F3\tSE d F1\tSE d F2\tSE d F3')
    for (v, p), s in res.items():
        print(f"{v}\t{p}\t{s['n']}\t{s['nk'][2]}\t{s['clean']}\t{s['w']:g}\t"
              + '\t'.join(f'{x:.0f}' for x in s['his']) + '\t' + '\t'.join(f'{x:.0f}' for x in s['tract']) + '\t'
              + '\t'.join(f'{x:+.2f}' for x in s['d']) + '\t' + '\t'.join(f'{x:.2f}' for x in s['iqr'][:3]) + '\t'
              + '\t'.join(f'{x:.2f}' for x in s['se'][:3]))
    if res:
        W = np.array([s['w'] for s in res.values()])
        mean = [float(np.sum(W * np.array([s['d'][k] for s in res.values()])) / W.sum()) for k in range(4)]
        print('# mean difference over the classes (by weight), Bark: ' + ' '.join(f'{x:+.2f}' for x in mean))


SHAPE_OF = {('IY', '50'): 'en-IY', ('IH', '50'): 'en-IH', ('EY', '20'): 'en-EY1', ('EY', '80'): 'en-EY2', ('EH', '50'): 'en-EH',
            ('AE', '50'): 'en-AE', ('AA', '50'): 'en-AA', ('AO', '50'): 'en-AO', ('OW', '20'): 'en-OW1', ('OW', '80'): 'en-OW2',
            ('UH', '50'): 'en-UH', ('UW', '50'): 'en-UW', ('AH', '50'): 'en-AH', ('AX', '50'): 'en-AX', ('ER', '50'): 'en-ER',
            ('AY', '20'): 'en-AY1', ('AY', '80'): 'en-AY2', ('AW', '20'): 'en-AW1', ('AW', '80'): 'en-AW2',
            ('OY', '20'): 'en-OY1', ('OY', '80'): 'en-OY2'}


def read_tube(path):
    out = {}
    for line in open(path, encoding='utf-8'):
        c = line.rstrip('\n').split('\t')
        if len(c) >= 4 and c[0] != 'shape' and not c[0].startswith('#'):
            out[c[0]] = [float(x) for x in c[1:5]]
    return out


def cmd_targets(his_path, tract_path, tube_path, again, min_pairs, max_se, pull, pull3, pull4):
    """The targets of the fit, from his vowels against Tract's own (the same lines, the same
    ruler). For each shape: the tube Tract spoke with (tube.tsv: `fit_shapes --tube`, with the
    character's length scale) moved by the difference his - Tract in Bark, F1-F4. That
    difference is the vowel's own where it is solid (at least --min-pairs pairs with that
    formant and a standard error of at most --max-se Bark: "measured"), else what his average
    does to a vowel there ("ratio"): a straight line per formant, his Bark against Tract's,
    through the solid vowels (his vowels are not only lower, they lie closer together, so one
    ratio for all would be wrong for most).

    --pull says how far to go: every vowel's F1 and F2 are moved that share of the way from
    the tube to his vowel (in Bark; 1 is all the way); F3 by --pull3 and F4 by --pull4 (each
    the one before it when not given; --pull4 0 leaves F4 out of the targets).

    A second round, --again his2.tsv,tract2.tsv,tube2.tsv: the same three for the render made
    with the shapes fitted to the first targets. The tube's formants are those of a glottis a
    little open; the character's glottis is more open, and how much that lifts F1 differs from
    shape to shape, so a new shape's audio can miss what its tube promised. The audio wanted is
    Tract's first audio moved the share --pull of the way to his; a vowel whose second audio is
    more than 0.3 Bark from that in F1 or F2 (solid pairs) gets new targets: the second tube
    moved by what is left to go, at most half a Bark a formant."""
    res = pairs(his_path, tract_path)
    tube = read_tube(tube_path)
    solid = lambda s, k: s is not None and s['nk'][k] >= min_pairs and s['se'][k] <= max_se
    line = []
    for k in range(4):
        ss = [s for s in res.values() if solid(s, k)]
        W = np.array([s['w'] for s in ss])
        zt = np.array([bark(s['tract'][k]) for s in ss])
        d = np.array([s['d'][k] for s in ss])
        zm = np.sum(W * zt) / W.sum()
        slope = float(np.sum(W * (zt - zm) * d) / np.sum(W * (zt - zm) ** 2))
        line.append((float(np.sum(W * d) / W.sum()), slope, float(zm), float(zt.min()), float(zt.max())))
    # the line is not followed beyond the vowels it was drawn through
    average = lambda k, z: line[k][0] + line[k][1] * (min(max(z, line[k][3]), line[k][4]) - line[k][2])
    q = [pull, pull, pull3, pull4]
    print('# The targets of the Ultron fit (speaker/ultron-all.speaker): made by tools/vowels.py targets from the')
    print('# pairs of sources/ultron-clone-pairs.tsv; SHAPES.md says how. F1-F4 in Hz; F4 0: not a target.')
    print(f'# Each is the tube Tract spoke with (speaker/tract.speaker, 6% longer) moved toward his vowel: by {q[0]:g} of')
    print(f'# his - Tract (Bark) in F1 and F2, {q[2]:g} in F3, {q[3]:g} in F4. "measured": his - Tract is that vowel\'s and')
    print(f'# formant\'s own (at least {min_pairs} pairs, standard error at most {max_se:g} Bark); "ratio": his average there, a')
    print('# line through the measured ones:')
    for k in range(4):
        print(f'#   F{k + 1}: his - Tract = {line[k][0]:+.3f} {line[k][1]:+.3f} x (Tract - {line[k][2]:.2f}) Bark'
              f' (at {hz(line[k][2]):.0f} Hz he is at {hz(line[k][2] + line[k][0]):.0f}; his spread is {100 * (1 + line[k][1]):.0f}% of Tract\'s)')
    res2 = tube2 = None
    if again:
        his2, tract2, tube2_path = again.split(',')
        res2, tube2 = pairs(his2, tract2), read_tube(tube2_path)
        print('# "second round": the audio of the shape fitted to the first target was more than 0.3 Bark (F1 or F2) from')
        print('# the audio wanted; the target is that shape\'s tube moved by what was left to go (at most 0.5 Bark a formant).')
    print('# shape\tF1\tF2\tF3\tF4\tbasis\tnote')
    for c, shape in SHAPE_OF.items():
        s = res.get(c)
        own = [solid(s, k) for k in range(4)]
        # the line is read at Tract's audio where there is one, else at the tube
        at = [bark(s['tract'][k]) if s is not None and s['nk'][k] else bark(tube[shape][k]) for k in range(4)]
        d = [s['d'][k] if own[k] else average(k, at[k]) for k in range(4)]
        used = [k for k in range(4) if q[k] > 0]
        m = [f'F{k + 1}' for k in used if own[k]]
        r = [f'F{k + 1}' for k in used if not own[k]]
        basis = 'measured' if not r else ('ratio' if not m else f"measured {' '.join(m)}, ratio {' '.join(r)}")
        note = 'no pairs' if s is None else (
            f"{s['n']} pairs ({s['nk'][2]} with F3), his - Tract " + ' '.join(f'{x:+.2f}' for x in s['d']) + ' Bark (SE '
            + ' '.join(f'{x:.2f}' for x in s['se']) + ')')
        # from where the shapes started, the share of the way to his vowel
        t = [hz(bark(tube[shape][k]) + q[k] * d[k]) if q[k] > 0 else 0.0 for k in range(4)]
        s2 = res2.get(c) if res2 else None
        if s2 is not None:
            # what is left to go: (his - second audio) - (1 - share) x (his - first audio)
            left = [s2['d'][k] - (1 - q[k]) * d[k] if solid(s2, k) and q[k] > 0 else 0.0 for k in range(4)]
            if max(abs(left[0]), abs(left[1])) > 0.3:
                t = [hz(bark(tube2[shape][k]) + min(max(left[k], -0.5), 0.5)) if q[k] > 0 else 0.0 for k in range(4)]
                basis += ', second round'
                note += '; second round: ' + f"{s2['n']} pairs, left to go " + ' '.join(f'{x:+.2f}' for x in left) + ' Bark'
        print(f"{shape}\t{t[0]:.0f}\t{t[1]:.0f}\t{t[2]:.0f}\t{t[3]:.0f}\t{basis}\t{note}")


MONOPHTHONGS = ['en-IY', 'en-IH', 'en-EH', 'en-AE', 'en-AA', 'en-AO', 'en-UH', 'en-UW', 'en-AH', 'en-AX', 'en-ER']


def cmd_apart(new_path, old_path):
    """How far apart the vowels are: for every pair of the eleven monophthongs the distance in
    Bark over F1-F3, in the new table of shapes and in the old one; each vowel's nearest
    neighbour in both, and the pairs that came closer by more than a fifth."""
    new, old = read_tube(new_path), read_tube(old_path)
    dist = lambda t, a, b: float(np.sqrt(sum((bark(t[a][k]) - bark(t[b][k])) ** 2 for k in range(3))))
    print('vowel\tnearest (old)\tBark\tnearest (new)\tBark')
    near_old, near_new = [], []
    for a in MONOPHTHONGS:
        o = min((dist(old, a, b), b) for b in MONOPHTHONGS if b != a)
        n = min((dist(new, a, b), b) for b in MONOPHTHONGS if b != a)
        near_old.append(o[0])
        near_new.append(n[0])
        print(f'{a}\t{o[1]}\t{o[0]:.2f}\t{n[1]}\t{n[0]:.2f}')
    print(f'# nearest neighbour, mean: {np.mean(near_old):.2f} Bark before, {np.mean(near_new):.2f} after; '
          f'smallest: {min(near_old):.2f} before, {min(near_new):.2f} after')
    allo = [dist(old, a, b) for i, a in enumerate(MONOPHTHONGS) for b in MONOPHTHONGS[i + 1:]]
    alln = [dist(new, a, b) for i, a in enumerate(MONOPHTHONGS) for b in MONOPHTHONGS[i + 1:]]
    print(f'# all 55 pairs, mean: {np.mean(allo):.2f} Bark before, {np.mean(alln):.2f} after ({100 * (np.mean(alln) / np.mean(allo) - 1):+.0f}%)')
    for i, a in enumerate(MONOPHTHONGS):
        for b in MONOPHTHONGS[i + 1:]:
            o, n = dist(old, a, b), dist(new, a, b)
            if n < 0.8 * o and n < 3.0:
                print(f'# closer: {a} {b} {o:.2f} -> {n:.2f} Bark ({100 * (n / o - 1):+.0f}%)')


def cmd_times(asr_path, plan_path):
    """The same render placed by the recogniser and by its plan: how far the middles are apart,
    and how many of the recogniser's middles lie inside the true vowel."""
    a = {(r['line'], r['token'], r['point']): r for r in read_tokens(asr_path)}
    b = {(r['line'], r['token'], r['point']): r for r in read_tokens(plan_path)}
    for how in ('warped', 'unheard', 'off', None):
        err, inside, n = [], 0, 0
        for key, r in a.items():
            q = b.get(key)
            if q is None or (how and r['placed'] != how) or r['point'] not in ('50', '20'):
                continue
            ma, mb = r['start_s'] + r['dur_s'] / 2, q['start_s'] + q['dur_s'] / 2
            err.append(ma - mb)
            inside += q['start_s'] + 0.2 * q['dur_s'] <= ma <= q['start_s'] + 0.8 * q['dur_s']
            n += 1
        if n:
            e = np.array(err) * 1000
            print(f"{how or 'all'}: {n} vowels of {len([1 for q in b.values() if q['point'] in ('50', '20')])}, middle off by "
                  f"median {np.median(e):+.0f} ms, median |error| {np.median(np.abs(e)):.0f} ms, "
                  f"90% within {np.percentile(np.abs(e), 90):.0f} ms; inside the middle 60% of the true vowel: {100 * inside / n:.0f}%")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return
    cmd, args = argv[0], argv[1:]
    opt = {}
    pos = []
    i = 0
    while i < len(args):
        if args[i].startswith('--'):
            opt[args[i][2:]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    if cmd == 'words':
        cmd_words(*pos[:3])
    elif cmd == 'measure':
        cmd_measure(pos[0], pos[1], pos[2], opt.get('say', '/mnt/storage/plint/tract/target-say/release/say'),
                    float(opt.get('rate', 1)), opt.get('like'), float(opt.get('like-rate', 1)), opt.get('words'))
    elif cmd == 'table':
        cmd_table(pos[0], float(opt.get('min-weight', 0)))
    elif cmd == 'pair':
        cmd_pair(pos[0], pos[1])
    elif cmd == 'times':
        cmd_times(pos[0], pos[1])
    elif cmd == 'apart':
        cmd_apart(pos[0], pos[1])
    elif cmd == 'targets':
        cmd_targets(pos[0], pos[1], pos[2], opt.get('again'), int(opt.get('min-pairs', 6)), float(opt.get('max-se', 0.35)),
                    float(opt.get('pull', 1)), float(opt.get('pull3', opt.get('pull', 1))),
                    float(opt.get('pull4', opt.get('pull3', opt.get('pull', 1)))))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
