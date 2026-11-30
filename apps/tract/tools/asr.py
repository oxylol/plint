#!/usr/bin/env python3
"""Which words a speech recogniser hears in WAV files: the check that the voice is understood.
   asr.py [--model small.en] file.wav[=expected words] ...
Prints what was heard per file and, where the expected words are given, the word error rate.
Run with the venv in /mnt/storage/plint/tract/asr (faster-whisper; models cached there)."""
import sys, re, os

def words(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace('-', ' '))

def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] != h[j-1]))
    return d[len(r)][len(h)] / max(1, len(r))

def load16k(path):
    # read the WAV here: the av package that faster-whisper would use does not match it
    import wave, numpy as np
    from math import gcd
    from scipy.signal import resample_poly
    w = wave.open(path)
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float32)
    x = x.reshape(-1, ch).mean(axis=1) / (2 ** (8 * sw - 1))
    g = gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)

def main(argv):
    model = 'small.en'
    if argv[:1] == ['--model']:
        model, argv = argv[1], argv[2:]
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=2,
                     download_root=os.path.join(os.path.dirname(sys.executable), '..', '..', 'models'))
    total, n = 0.0, 0
    for a in argv:
        path, _, ref = a.partition('=')
        segs, _ = m.transcribe(load16k(path), language='en', beam_size=5, condition_on_previous_text=False)
        hyp = ' '.join(s.text.strip() for s in segs)
        if ref:
            e = wer(ref, hyp); total += e; n += 1
            print(f'{os.path.basename(path)}\tWER {e:.2f}\theard: {hyp}')
        else:
            print(f'{os.path.basename(path)}\theard: {hyp}')
    if n > 1:
        print(f'mean WER {total / n:.3f} over {n}')

if __name__ == '__main__':
    main(sys.argv[1:])
