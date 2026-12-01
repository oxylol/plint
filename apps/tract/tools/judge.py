#!/usr/bin/env python3
"""A machine ear for "is it his voice", since nobody at the keyboard can hear it:
   judge.py name=DIR_or_file.wav[,more] ...        (a table, one row per name)
   judge.py --json out.json name=...

 - like: the cosine between the speaker embedding (ECAPA-TDNN, speechbrain's
   spkrec-ecapa-voxceleb; Desplanques et al. 2020: the kind of net that tells voices apart at a
   door) of each file and the mean embedding of the reference voice: the clone's clips in
   /mnt/storage/plint/tract/clone (TRACT_CLONE), and the actor's two film clips
   (data/ultron/voice) as a second column. 1 is the same voice; two different men are near
   0.1-0.3, the same man on two days 0.6-0.8. The film clips against the clone: 0.68.

It was trained on people, not on a simulated throat: it says which of two versions is nearer to
him, not how near; Filip's ear decides. Runs on the CPU from
/mnt/storage/plint/tract/judge/.venv (torch, speechbrain); the model is fetched on first use
into /mnt/storage/plint/tract/judge/models.

There is no ear here for "does it sound human". NISQA (through torchmetrics) was tried and
rates how clean a recording is, not how human: it gave the untouched synthetic voice 4.0 of 5
and the clone 2.2. A predictor of naturalness (UTMOS) was not run: it is code from a third
party's repository, and running that needs Filip's say."""
import sys, os, glob, json, wave
import numpy as np

HOME = '/mnt/storage/plint/tract/judge'
os.environ.setdefault('HF_HOME', HOME + '/models/hf')
import torch
from scipy.signal import resample_poly

torch.set_num_threads(int(os.environ.get('JUDGE_THREADS', '2')))
CLONE = os.environ.get('TRACT_CLONE', '/mnt/storage/plint/tract/clone')
FILM = ['/opt/plint/data/ultron/voice/ultron-ref.wav', '/opt/plint/data/ultron/voice/ultron-ref-b.wav']
SR = 16000

def read(path):
    w = wave.open(path)
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    x = x.reshape(-1, ch)[:, 0] / (2 ** (8 * sw - 1))
    g = np.gcd(int(sr), SR)
    x = resample_poly(x, SR // g, sr // g) if sr != SR else x
    return torch.tensor(x, dtype=torch.float32)

def files_of(spec):
    out = []
    for p in spec.split(','):
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(p + '/*.wav') if not f.endswith('.fx.wav'))
        else:
            out += sorted(glob.glob(p)) or [p]
    return out

_spk = None
def embed(x):
    global _spk
    if _spk is None:
        from speechbrain.inference.speaker import EncoderClassifier
        _spk = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir=HOME + '/models/ecapa', run_opts={'device': 'cpu'})
    with torch.no_grad():
        e = _spk.encode_batch(x.unsqueeze(0)).squeeze()
    return e / e.norm()

def reference(name, files):
    cache = f'{HOME}/ref-{name}.pt'
    key = [(f, os.path.getmtime(f)) for f in files]
    if os.path.exists(cache):
        c = torch.load(cache)
        if c['key'] == key:
            return c['e']
    e = torch.stack([embed(read(f)) for f in files]).mean(0)
    e = e / e.norm()
    torch.save({'key': key, 'e': e}, cache)
    return e

def likeness(files):
    """Per file: (cosine to the clone, cosine to the film clips)."""
    clone = reference('clone', sorted(glob.glob(CLONE + '/*.wav')))
    film = reference('film', FILM)
    out = {}
    for f in files:
        e = embed(read(f))
        out[os.path.basename(f)] = (float(e @ clone), float(e @ film))
    return out

def main():
    args = sys.argv[1:]
    out = None
    if args and args[0] == '--json':
        out, args = args[1], args[2:]
    res = {}
    print(f"{'':16}{'files':>6}{'like clone':>12}{'like film':>11}")
    for a in args:
        name, spec = a.split('=', 1)
        per = likeness(files_of(spec))
        lc = [v[0] for v in per.values()]; lf = [v[1] for v in per.values()]
        res[name] = {'like_clone': float(np.mean(lc)), 'like_film': float(np.mean(lf)),
                     'files': {k: [round(v[0], 3), round(v[1], 3)] for k, v in per.items()}}
        print(f"{name:16}{len(lc):>6}{np.mean(lc):>12.3f}{np.mean(lf):>11.3f}", flush=True)
    if out:
        json.dump(res, open(out, 'w'), indent=1)

if __name__ == '__main__':
    main()
