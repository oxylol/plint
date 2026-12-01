#!/usr/bin/env python3
"""Two machine ears for the voice, since nobody at the keyboard can hear it:
   judge.py name=DIR_or_file.wav[,more] ...        (a table, one row per name)
   judge.py --json out.json name=...

 - natural: UTMOS (the "strong learner" of Saeki et al. 2022, as packed by tarepan/SpeechMOS
   v1.2.0), a net that predicts the mean opinion score listeners give a voice for how natural it
   sounds, 1 to 5; it was trained on the listening tests of many synthetic voices, old buzzy
   ones included. Mean over the files. Its code is a checkout of that tag in
   /mnt/storage/plint/tract/judge/models/SpeechMOS (two short files that only define the net;
   Filip said to use it, 2026-12-01): `git clone --depth 1 --branch v1.2.0
   https://github.com/tarepan/SpeechMOS.git` puts it back.
 - like: the cosine between the speaker embedding (ECAPA-TDNN, speechbrain's
   spkrec-ecapa-voxceleb; Desplanques et al. 2020: the kind of net that tells voices apart at a
   door) of each file and the mean embedding of the reference voice: the clone's clips in
   /mnt/storage/plint/tract/clone (TRACT_CLONE), and the actor's two film clips
   (data/ultron/voice) as a second column. 1 is the same voice; two different men are near
   0.1-0.3, the same man on two days 0.6-0.8. The film clips against the clone: 0.68.

Both were trained on people and on neural voices, not on a simulated throat: they say which of
two versions is nearer to a person and to him, not how near; Filip's ear decides. They run on
the CPU from /mnt/storage/plint/tract/judge/.venv (torch, speechbrain); the weights are fetched
on first use into /mnt/storage/plint/tract/judge/models.

Two other predictors of quality were tried and are no use here: NISQA (through torchmetrics)
and torchaudio's SQUIM rate how clean a recording is, and both put the untouched synthetic
voice above the clone."""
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

_mos = _spk = None
def natural(x):
    global _mos
    if _mos is None:
        sys.path.insert(0, HOME + '/models/SpeechMOS')
        from speechmos.utmos22.strong.model import UTMOS22Strong
        _mos = UTMOS22Strong()
        _mos.load_state_dict(torch.hub.load_state_dict_from_url(
            'https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt',
            model_dir=HOME + '/models', map_location='cpu', progress=False))
        _mos.eval()
    with torch.no_grad():
        return float(_mos(x.unsqueeze(0), SR)[0])

def naturalness(files):
    """Per file: UTMOS's predicted opinion score."""
    return {os.path.basename(f): natural(read(f)) for f in files}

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
    print(f"{'':16}{'files':>6}{'natural':>9}{'like clone':>12}{'like film':>11}")
    for a in args:
        name, spec = a.split('=', 1)
        files = files_of(spec)
        per = likeness(files)
        nat = naturalness(files)
        lc = [v[0] for v in per.values()]; lf = [v[1] for v in per.values()]; nt = list(nat.values())
        res[name] = {'natural': float(np.mean(nt)), 'like_clone': float(np.mean(lc)), 'like_film': float(np.mean(lf)),
                     'files': {k: [round(nat[k], 3), round(v[0], 3), round(v[1], 3)] for k, v in per.items()}}
        print(f"{name:16}{len(lc):>6}{np.mean(nt):>9.2f}{np.mean(lc):>12.3f}{np.mean(lf):>11.3f}", flush=True)
    if out:
        json.dump(res, open(out, 'w'), indent=1)

if __name__ == '__main__':
    main()
