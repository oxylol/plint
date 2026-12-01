#!/usr/bin/env python3
"""How Tract talks against how a recorded voice talks: timing and melody, in numbers that can
be wrong. The reference is Filip's clone of the actor (94 lines in /mnt/storage/plint/tract/clone,
index.tsv = name<TAB>text); Tract's side is its plan for the same text (no synthesis: fast), or
its rendered audio measured exactly as the reference is.

   manner.py                          the table: clone against Tract's plan, tuning and held-back lines
   manner.py --set key=value ...      the same with a speech setting changed (prosody::speech::Params::set)
   manner.py --tract DIR              Tract's side from DIR/<name>.wav (say --list ... --dir DIR)
   manner.py --lines tune|held|all    one split only          --sets h,u,w,m   only these sets
   manner.py --json out.json          the numbers as JSON     --words          every word, for looking
   manner.py --brief                  one line per split: the numbers a change is judged by
   manner.py --align-check DIR        how far the word times found in Tract's own audio are from its plan
                                      (what the alignment is worth)

From a recording:
 - which words: faster-whisper small.en (as tools/asr.py) must hear the known words, or the line is
   dropped;
 - where they are: the letters of the known text aligned to the sound by a wav2vec 2.0 recogniser
   (torchaudio's WAV2VEC2_ASR_BASE_960H, fetched once into $MANNER_HOME/models, 360 MB), a word
   boundary half way between the last letter of one word and the first of the next, or at the edges
   of a silence where one is. On Tract's own audio, where the plan says where the words are, the
   boundaries come out 12 ms late with a spread of 24 ms (--align-check). Whisper's own word times
   (which the recogniser could give) were not checked that way: they come in steps of 20 ms from
   its attention, and each line costs a pass over a 30 s window;
 - pauses: silences of 150 ms and more between words;
 - F0 every 10 ms by pYIN (librosa), level as RMS in dB.
From a plan: the same things as planned (prosody-cli --manner).
Lines are split by their place in the index: every third of each set is held back (never tuned on).

Run with the Python that has torch, torchaudio and librosa (tools/judge.py's):
   /mnt/storage/plint/tract/judge/.venv/bin/python apps/tract/tools/manner.py
It calls the recogniser's Python ($ASR_PYTHON, default /mnt/storage/plint/tract/asr/.venv/bin/python)
for the words heard. Needs prosody-cli: $CARGO_TARGET_DIR/release/prosody-cli
(cargo build --release -p prosody). Analyses of recordings are kept in $MANNER_HOME/cache
(default /mnt/storage/plint/tract/scratch/manner). No part of this is in the voice: the recordings
and the recognisers are only what Tract is measured against.
What the measures mean and what was changed with them: crates/prosody/MANNER.md."""
import sys, os, re, json, wave, subprocess, hashlib, math
import numpy as np

CLONE = os.environ.get('TRACT_CLONE', '/mnt/storage/plint/tract/clone')
HOME = os.environ.get('MANNER_HOME', '/mnt/storage/plint/tract/scratch/manner')
CACHE = os.path.join(HOME, 'cache')
TARGET = os.environ.get('CARGO_TARGET_DIR', '/mnt/storage/plint/tract/target-manner')
ASR_PYTHON = os.environ.get('ASR_PYTHON', '/mnt/storage/plint/tract/asr/.venv/bin/python')
HOP = 0.01            # s between frames of F0 and level
MIN_PAUSE = 0.15      # s of silence between words that counts as a pause
SILENCE_DB = 22.0     # a frame this far below the line's loud frames (95th percentile) is silence
                      # (the clone's pauses hiss and breathe at 25 to 30 dB below its speech)
F0_MIN, F0_MAX = 50.0, 350.0
OCTAVE_UP_ST = 9.5    # F0 this far over a line's median is taken as an octave error and halved
SR = 16000
VERSION = 6           # of the analysis of a recording: a change makes the kept ones stale

# ---------------------------------------------------------------- recordings

def read_wav(path):
    from math import gcd
    from scipy.signal import resample_poly
    w = wave.open(path)
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    x = x.reshape(-1, ch).mean(axis=1) / (2 ** (8 * sw - 1))
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g) if sr != SR else x

def level_db(x):
    """RMS over 25 ms around every HOP, dB."""
    h, w = int(HOP * SR), int(0.025 * SR)
    xp = np.concatenate([np.zeros(w // 2), x, np.zeros(w)])
    cs = np.concatenate([[0.0], np.cumsum(xp ** 2)])
    i = np.arange(0, len(x) // h + 1) * h
    return 10 * np.log10((cs[i + w] - cs[i]) / w + 1e-12)

def pitch(x):
    """F0 every HOP in Hz, 0 where there is no voice: pYIN (Mauch & Dixon 2014, librosa's), set
    to accept a rougher voice than its defaults do (thresholds drawn around 0.2 instead of 0.1,
    and a tenth of the weight on the best period when none passes). The clone is gravelly: plain
    YIN (tools/voice_stats.py) finds a pitch in a fifth of its frames and calls some words an
    octave up, pYIN's defaults in half and leave out the low, rough ends of sentences; with
    these settings it is four fifths, and Tract's own clean voice reads the same either way."""
    import warnings, librosa
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0, _, _ = librosa.pyin(x, fmin=F0_MIN, fmax=F0_MAX, sr=SR, frame_length=1024, hop_length=int(HOP * SR),
                                fill_na=0.0, beta_parameters=(2, 8), no_trough_prob=0.1)
    return np.asarray(f0, float)

def silence_level(db):
    """Below this a frame is silence: SILENCE_DB under the loud frames, or 8 dB over the
    recording's own floor (its quietest tenth of a second) where that is higher."""
    from scipy.ndimage import median_filter
    real = db[db > -80]
    floor = float(np.min(median_filter(db, 11)[db > -80])) if len(real) > 11 else -80.0
    return max(float(np.percentile(db, 95)) - SILENCE_DB, floor + 8.0)

def silences(db, min_s):
    """Runs of frames below the silence level, as (start_s, end_s), at least min_s long."""
    quiet = db < silence_level(db)
    runs, i, n = [], 0, len(db)
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * HOP >= min_s:
                runs.append((i * HOP, j * HOP))
            i = j
        else:
            i += 1
    return runs

def norm_words(t):
    t = t.lower().replace('-', ' ').replace('’', "'")
    w = re.findall(r"[a-z0-9']+", t)
    same = {'saviour': 'savior', 'ok': 'okay', 'smokey': 'smoky'}
    return [same.get(x, x).strip("'") for x in w]

_w2v = None
def align(x, text):
    """Where each word of a known text is in a recording: [[word, start_s, end_s]], by forced
    alignment of the letters with a wav2vec 2.0 recogniser (torchaudio's WAV2VEC2_ASR_BASE_960H,
    Baevski et al. 2020; frames of 20 ms). The spans are those of the letters' peaks, a little
    inside the words: analyse_audio() sets the boundaries."""
    global _w2v
    import torch, torchaudio
    if _w2v is None:
        os.environ.setdefault('TORCH_HOME', os.path.join(HOME, 'models', 'torch'))
        torch.set_num_threads(2)
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        _w2v = (bundle.get_model().eval(), {c: i for i, c in enumerate(bundle.get_labels())})
    model, idx = _w2v
    words = [re.sub(r"[^A-Z']", '', w.upper().replace('’', "'")) for w in text.replace('-', ' ').split()]
    words = [w for w in words if w]
    pad = int(0.1 * SR)
    xx = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    with torch.no_grad():
        em, _ = model(torch.tensor(xx, dtype=torch.float32).unsqueeze(0))
        em = torch.log_softmax(em, dim=-1)
    tokens, spans = [idx['|']], []
    for w in words:
        a = len(tokens)
        tokens += [idx[c] for c in w]
        spans.append((a, len(tokens)))
        tokens.append(idx['|'])
    path, _ = torchaudio.functional.forced_align(em, torch.tensor([tokens]), blank=0)
    path = path[0].numpy()
    # the frames of each token of the list: a new token starts where the label changes from
    # blank or from another label
    frames, pos, prev = {}, -1, 0
    for t, a in enumerate(path):
        if a != 0:
            if a != prev:
                pos += 1
            frames.setdefault(pos, []).append(t)
        prev = a
    per = len(xx) / em.shape[1] / SR
    return [[w, max(frames[a][0] * per - 0.1, 0.0), max((frames[b - 1][-1] + 1) * per - 0.1, 0.0)] for w, (a, b) in zip(words, spans)]

def analyse_audio(x, text, hyp):
    """One recorded line: its words in time, its pauses, F0 and level every HOP."""
    db = level_db(x)
    f0 = pitch(x)
    n = min(len(db), len(f0))
    db, f0 = db[:n], f0[:n]
    thr = silence_level(db)
    f0[db < thr] = 0
    words = align(x, text)
    ref = norm_words(text)
    ok = norm_words(hyp) == ref and len(words) == len(ref)
    loud = np.where(db >= thr)[0]
    t0, t1 = (loud[0] * HOP, (loud[-1] + 1) * HOP) if len(loud) else (0.0, n * HOP)
    pauses = []
    if words:
        # the line starts and ends where the sound does, unless that is far from the first and
        # last letters found (a breath, a click)
        words[0][1] = t0 if abs(t0 - words[0][1]) < 0.25 else max(words[0][1] - 0.06, 0.0)
        words[-1][2] = t1 if abs(t1 - words[-1][2]) < 0.35 else words[-1][2] + 0.04
        t0, t1 = words[0][1], words[-1][2]
        # each silence inside the line goes to the word boundary nearest its middle
        for (a, b) in silences(db, MIN_PAUSE):
            if a <= t0 + 1e-6 or b >= t1 - 1e-6 or len(words) < 2:
                continue
            mid = 0.5 * (a + b)
            k = min(range(len(words) - 1), key=lambda k: abs(0.5 * (words[k][2] + words[k + 1][1]) - mid))
            if abs(0.5 * (words[k][2] + words[k + 1][1]) - mid) > 0.35 or any(p[0] == k for p in pauses):
                continue
            pauses.append([k, a, b])
        for k, a, b in pauses:
            words[k][2] = a
            words[k + 1][1] = b
        # words touch where no pause is: half way between the last letter of one and the first
        # of the next
        for k in range(len(words) - 1):
            if not any(p[0] == k for p in pauses):
                m_ = 0.5 * (words[k][2] + words[k + 1][1])
                words[k][2] = words[k + 1][1] = m_
        for k in range(len(words)):
            if k > 0:
                words[k][1] = max(words[k][1], words[k - 1][2])
            words[k][2] = max(words[k][2], words[k][1] + 0.02)
    return {'ok': bool(ok), 'heard': hyp, 'words': words, 'pauses': pauses,
            'f0': [round(float(v), 2) for v in f0], 'db': [round(float(v), 2) for v in db]}

GAP = 0.7        # s of silence between the lines of one window of the recogniser
WINDOW = 26.0    # s of audio it takes at once (30 at most)

def heard_worker():
    """Run by the recogniser's Python: [[name, path]] as JSON on stdin, {name: what was heard} out.
    The lines go through the recogniser end to end in windows (it works on 30 s at a time whatever
    the length, so line by line is several times slower)."""
    from faster_whisper import WhisperModel
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=2,
                     download_root=os.path.join(os.path.dirname(sys.executable), '..', '..', 'models'))
    todo = [(name, read_wav(path)) for name, path in json.load(sys.stdin)]
    out = {}
    while todo:
        batch, t = [], 0.0
        while todo and (not batch or t + len(todo[0][1]) / SR + GAP <= WINDOW):
            t += len(todo[0][1]) / SR + GAP
            batch.append(todo.pop(0))
        offs, parts, t = [], [], 0.0
        for _, x in batch:
            offs.append(t)
            parts += [x, np.zeros(int(GAP * SR))]
            t += len(x) / SR + GAP
        segs, _ = m.transcribe(np.concatenate(parts).astype(np.float32), language='en', beam_size=5,
                               condition_on_previous_text=False, word_timestamps=True)
        hw = [(w.word.strip(), 0.5 * (w.start + w.end)) for s in segs for w in (s.words or [])]
        for i, (name, x) in enumerate(batch):
            a, b = offs[i] - GAP / 2, offs[i] + len(x) / SR + GAP / 2
            out[name] = ' '.join(w for w, mid in hw if a <= mid < b)
        print(f'  heard {batch[0][0]} to {batch[-1][0]}', file=sys.stderr, flush=True)
    json.dump(out, sys.stdout)

def recordings(directory, index, listen=True):
    """Analyses of DIR/<name>.wav for the index's lines, kept by the file's time and size."""
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(os.path.abspath(directory).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f'{key}.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    def save():
        json.dump(cache, open(path + '.tmp', 'w'))
        os.replace(path + '.tmp', path)
    todo, sigs = [], {}
    for name, text in index:
        f = os.path.join(directory, name + '.wav')
        if not os.path.exists(f):
            continue
        st = os.stat(f)
        sigs[name] = [st.st_mtime, st.st_size, text, VERSION]
        if name not in cache or cache[name]['sig'] != sigs[name]:
            todo.append((name, text, f))
    if todo:
        # what the recogniser hears (kept apart: the slow part, and it does not change with VERSION)
        hpath = os.path.join(CACHE, f'{key}.heard.json')
        heard = json.load(open(hpath)) if os.path.exists(hpath) else {}
        ask = [(n, f) for n, _, f in todo if heard.get(n, {}).get('sig') != sigs[n][:2]]
        if not listen:
            # Tract's own audio: its words are known, and the recogniser is the slow part
            heard.update({n: {'sig': sigs[n][:2], 'heard': ''} for n, _ in ask})
            ask = []
        if ask:
            print(f'  the recogniser listens to {len(ask)} lines of {directory}', file=sys.stderr, flush=True)
            r = subprocess.run([ASR_PYTHON, os.path.abspath(__file__), '--heard-worker'], input=json.dumps(ask),
                               capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f'the recogniser failed: {r.stderr[-800:]}')
            for n, h in json.loads(r.stdout).items():
                heard[n] = {'sig': sigs[n][:2], 'heard': h}
            json.dump(heard, open(hpath, 'w'))
        for i, (name, text, f) in enumerate(todo):
            cache[name] = {'sig': sigs[name], 'a': analyse_audio(read_wav(f), text, heard[name]['heard'])}
            if i % 10 == 9:
                save()
                print(f'  analysed {i + 1} of {len(todo)}', file=sys.stderr, flush=True)
        save()
    return {name: cache[name]['a'] for name, _ in index if name in sigs}

# ---------------------------------------------------------------- plans

def plans(index, settings):
    tsv = os.path.join(CACHE, f'lines-{os.getpid()}.tsv')
    os.makedirs(CACHE, exist_ok=True)
    with open(tsv, 'w') as f:
        for name, text in index:
            f.write(f'{name}\t{text}\n')
    cmd = [os.path.join(TARGET, 'release', 'prosody-cli'), '--manner', tsv]
    for s in settings:
        cmd += ['--set', s]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        os.remove(tsv)
    if r.returncode != 0:
        sys.exit(f'prosody-cli: {r.stderr.strip()}')
    return {p['name']: p for p in map(json.loads, r.stdout.splitlines())}


def side_from_plan(p):
    """A plan in the shape of a recording's analysis (times in s)."""
    words = [[w['text'], w['start'] / 1000, w['end'] / 1000] for w in p['words']]
    pauses = []
    for ph in p['phrases'][:-1]:
        k = ph['last']
        if k + 1 < len(words) and words[k + 1][1] - words[k][2] >= 0.001:
            pauses.append([k, words[k][2], words[k + 1][1]])
    f0 = np.array(p['f0']) * (np.array(p['voiced']) > 0)
    return {'ok': True, 'words': words, 'pauses': pauses, 'f0': f0, 'db': np.array(p['level']), 'plan': True}

def side_from_audio(a, text):
    f0 = np.array(a['f0'])
    f0[f0 < F0_MIN * 1.06] = 0           # the tracker stuck at its floor: creak without a pitch
    v = f0[f0 > 0]
    up = 0
    if len(v):
        # a word an octave up (4 in the clone's 94 lines, 176-182 Hz against a median of 88, and
        # nothing between 9 and 11 semitones up): a doubling of a rough voice, not melody. Folded.
        high = f0 > np.median(v) * 2 ** (OCTAVE_UP_ST / 12)
        up = int(high.sum())
        f0[high] /= 2
    ok = norm_words(a['heard']) == norm_words(text) and len(a['words']) == len(norm_words(text))
    return {'ok': ok, 'words': a['words'], 'pauses': a['pauses'], 'f0': f0, 'db': np.array(a['db']),
            'plan': False, 'heard': a['heard'], 'octave_up': up}

# ---------------------------------------------------------------- measures

def st(hz, ref):
    return 12 * np.log2(hz / ref)

def frames_in(side, a, b):
    """Voiced F0 frames (Hz) between a and b seconds, with their times."""
    i0, i1 = max(0, int(round(a / HOP))), min(len(side['f0']), int(round(b / HOP)))
    f = side['f0'][i0:i1]
    t = (np.arange(i0, i1) * HOP)
    return t[f > 0], f[f > 0]

def word_level(side, a, b):
    """A word's level: the mean of its loudest half (dB; for a plan, its effort)."""
    i0, i1 = max(0, int(round(a / HOP))), min(len(side['db']), max(int(round(b / HOP)), int(round(a / HOP)) + 1))
    v = np.sort(side['db'][i0:i1])
    return float(np.mean(v[len(v) // 2:])) if len(v) else float('nan')

def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.std(a[ok]) < 1e-9 or np.std(b[ok]) < 1e-9:
        return float('nan')
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def rms(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float('nan')

def mean(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.mean(v)) if len(v) else float('nan')

def kind_of(ph):
    return {'Statement': 'statement', 'YesNoQuestion': 'yes/no question', 'WhQuestion': 'wh-question',
            'Exclamation': 'exclamation', 'Continuation': 'continuation'}[ph['kind']]

def measure(names, plan, ref, tr):
    """All measures over the lines `names`: plan[name] (the text's analysis), ref[name] and
    tr[name] (the two voices). Returns (rows, words): rows = [(section, label, clone, tract)]."""
    names = [n for n in names if n in ref and n in tr and ref[n]['ok'] and len(ref[n]['words']) == len(plan[n]['words'])
             and len(tr[n]['words']) == len(plan[n]['words'])]
    R = []
    add = lambda sec, label, a, b=None, n='': R.append((sec, label, a, b, n))
    # the two voices' medians; levels are in semitones from the clone's, for both
    def median_hz(S):
        v = np.concatenate([S[n]['f0'][S[n]['f0'] > 0] for n in names]) if names else np.zeros(0)
        return float(np.median(v)) if len(v) else 100.0, v
    (rm, rv), (tm, tv) = median_hz(ref), median_hz(tr)

    W = []   # one record per word
    for n in names:
        p, a, b = plan[n], ref[n], tr[n]
        nw = len(p['words'])
        la = [word_level(a, w[1], w[2]) for w in a['words']]
        lb = [word_level(b, w[1], w[2]) for w in b['words']]
        la, lb = np.array(la) - np.nanmedian(la), np.array(lb) - np.nanmedian(lb)
        for k, w in enumerate(p['words']):
            ph = p['phrases'][w['phrase']]
            pos = 'final' if k == ph['last'] else 'initial' if k == ph['first'] else 'medial'
            if ph['first'] == ph['last']:
                pos = 'final'
            cls = 'function' if (w['function'] and not w['accent']) else 'nuclear' if w['nuclear'] else 'accented' if w['accent'] else 'content, no accent'
            rec = {'line': n, 'k': k, 'text': w['text'], 'pos': pos, 'cls': cls, 'syl': w['syl'], 'nw': nw,
                   'kind': kind_of(ph), 'sentence_final': pos == 'final' and ph['kind'] != 'Continuation',
                   'last_of_line': k == nw - 1}
            for tag, S, med, lv in (('c', a, rm, la), ('t', b, rm, lb)):
                s, e = S['words'][k][1], S['words'][k][2]
                t, f = frames_in(S, s, e)
                z = st(f, med) if len(f) else np.zeros(0)
                rec[tag + '_dur'] = e - s
                rec[tag + '_z'] = float(np.mean(z)) if len(z) >= 3 else float('nan')
                rec[tag + '_top'] = float(np.percentile(z, 90)) if len(z) >= 3 else float('nan')
                # three points through the word: the medians of its thirds
                if len(z) >= 6:
                    th = np.array_split(z, 3)
                    rec[tag + '_pts'] = [float(np.median(x)) for x in th]
                else:
                    rec[tag + '_pts'] = [float('nan')] * 3
                rec[tag + '_mid'] = 0.5 * (s + e)
                rec[tag + '_lev'] = float(lv[k])
            W.append(rec)

    # ---- timing
    lr = np.array([math.log(w['t_dur'] / w['c_dur']) for w in W])
    add('lines', 'lines, words', f'{len(names)}', f'{len(W)}')
    add('timing', 'word length, Tract over clone (mean of log ratio)', None, f'{100 * (math.exp(mean(lr)) - 1):+.0f}%')
    add('timing', 'word length error (RMS of log ratio)', None, f'{rms(lr):.3f}')
    add('timing', '   the same with the mean taken out', None, f'{float(np.std(lr)):.3f}')
    add('timing', 'correlation of word lengths (log)', None, f"{corr([math.log(w['c_dur']) for w in W], [math.log(w['t_dur']) for w in W]):.2f}")
    add('timing', '   per syllable of the word', None,
        f"{corr([math.log(w['c_dur'] / w['syl']) for w in W], [math.log(w['t_dur'] / w['syl']) for w in W]):.2f}")
    for label, f in (('first word of a phrase', lambda w: w['pos'] == 'initial'), ('inside a phrase', lambda w: w['pos'] == 'medial'),
                     ('last word before a comma', lambda w: w['pos'] == 'final' and not w['sentence_final']),
                     ('last word of a sentence', lambda w: w['sentence_final']),
                     ('function words', lambda w: w['cls'] == 'function'), ('content words without accent', lambda w: w['cls'] == 'content, no accent'),
                     ('accented words', lambda w: w['cls'] == 'accented'), ('nuclear words', lambda w: w['cls'] == 'nuclear')):
        sel = [w for w in W if f(w)]
        if sel:
            c = 1000 * mean([w['c_dur'] / w['syl'] for w in sel]); t = 1000 * mean([w['t_dur'] / w['syl'] for w in sel])
            add('timing', f'ms per syllable: {label}', f'{c:.0f}', f'{t:.0f}', len(sel))
    syl = {n: plan[n]['syllables'] for n in names}
    def rates(S):
        tot = sum(S[n]['words'][-1][2] - S[n]['words'][0][1] for n in names)
        pz = sum(b - a for n in names for _, a, b in S[n]['pauses'])
        s = sum(syl.values())
        return s / tot if tot else float('nan'), s / (tot - pz) if tot - pz else float('nan'), pz / tot if tot else float('nan')
    (r1, r2, r3), (t1, t2, t3) = rates(ref), rates(tr)
    add('timing', 'syllables a second, pauses in', f'{r1:.2f}', f'{t1:.2f}')
    add('timing', 'syllables a second, pauses out', f'{r2:.2f}', f'{t2:.2f}')
    add('timing', 'share of the time in pauses', f'{100 * r3:.0f}%', f'{100 * t3:.0f}%')

    # ---- pauses
    P = []   # (line, after word, punctuation, clone s or None, tract s or None)
    for n in names:
        p = plan[n]
        punct = {ph['last']: (ph['end'] or 'None') for ph in p['phrases'][:-1]}
        pc = {k: b - a for k, a, b in ref[n]['pauses']}
        pt = {k: b - a for k, a, b in tr[n]['pauses']}
        for k in range(len(p['words']) - 1):
            if k in punct or k in pc or k in pt:
                P.append((n, k, punct.get(k, 'no mark'), pc.get(k), pt.get(k)))
    nc, nt = sum(1 for x in P if x[3]), sum(1 for x in P if x[4])
    both = [x for x in P if x[3] and x[4]]
    add('pauses', 'pauses', str(nc), str(nt))
    add('pauses', 'at the same place / only the clone / only Tract', None,
        f'{len(both)} / {nc - len(both)} / {nt - len(both)}')
    if both:
        d = np.array([x[4] - x[3] for x in both])
        add('pauses', 'length where both pause, ms', f'{1000 * mean([x[3] for x in both]):.0f}', f'{1000 * mean([x[4] for x in both]):.0f}')
        add('pauses', 'pause length error, ms (RMS)', None, f'{1000 * rms(d):.0f}')
        add('pauses', 'correlation of pause lengths', None, f'{corr([x[3] for x in both], [x[4] for x in both]):.2f}')
    groups = (('comma', ('Comma',)), ('full stop', ('Period',)), ('question mark', ('Question',)),
              ('other marks', ('Dash', 'Colon', 'Semicolon', 'Ellipsis', 'Paren', 'Exclamation')), ('no mark', ('no mark',)))
    for label, marks in groups:
        sel = [x for x in P if x[2] in marks]
        if sel:
            c = [x[3] for x in sel if x[3]]; t = [x[4] for x in sel if x[4]]
            add('pauses', f'after a {label}: pauses, their mean ms' if label != 'no mark' else 'with no mark: pauses, their mean ms',
                f"{len(c)}, {1000 * mean(c):.0f}" if c else '0', f"{len(t)}, {1000 * mean(t):.0f}" if t else '0',
                len(sel) if label != 'no mark' else '')

    # ---- melody
    def spread(v, med):
        z = st(v, med)
        return np.percentile(z, 5), np.percentile(z, 95), float(np.std(z))
    if len(rv) and len(tv):
        (r5, r95, rsd), (t5, t95, tsd) = spread(rv, rm), spread(tv, tm)
        add('melody', 'F0 median, Hz', f'{rm:.1f}', f'{tm:.1f}')
        add('melody', 'F0 5th to 95th percentile, Hz', f'{np.percentile(rv, 5):.0f}-{np.percentile(rv, 95):.0f}', f'{np.percentile(tv, 5):.0f}-{np.percentile(tv, 95):.0f}')
        add('melody', '   in semitones from the median', f'{r5:+.1f} to {r95:+.1f}', f'{t5:+.1f} to {t95:+.1f}')
        add('melody', 'range, 5th to 95th, st', f'{r95 - r5:.1f}', f'{t95 - t5:.1f}')
        add('melody', 'standard deviation, st', f'{rsd:.2f}', f'{tsd:.2f}')
    def per_line(S, med):
        rg = []
        for n in names:
            f = S[n]['f0']; i = np.where(f > 0)[0]
            if len(i) < 20:
                continue
            z = st(f[i], med)
            rg.append(np.percentile(z, 95) - np.percentile(z, 5))
        return mean(rg)
    add('melody', 'range inside a line, mean, st', f'{per_line(ref, rm):.1f}', f'{per_line(tr, tm):.1f}')
    # per phrase: declination (slope through the words' levels), the peak and its place
    PH = []
    for n in names:
        p = plan[n]
        for ph in p['phrases']:
            ws = [w for w in W if w['line'] == n and ph['first'] <= w['k'] <= ph['last']]
            rec = {'line': n, 'kind': kind_of(ph), 'n': len(ws)}
            for tag in 'ct':
                pts = [(w[tag + '_mid'], w[tag + '_z'], w[tag + '_top'], w['k']) for w in ws if not math.isnan(w[tag + '_z'])]
                if len(pts) >= 3:
                    x = np.array([q[0] for q in pts]); y = np.array([q[1] for q in pts])
                    rec[tag + '_slope'] = float(np.polyfit(x, y, 1)[0]) if x[-1] - x[0] > 0.5 else float('nan')
                else:
                    rec[tag + '_slope'] = float('nan')
                if pts:
                    j = int(np.argmax([q[2] for q in pts]))
                    rec[tag + '_peak'] = pts[j][2]; rec[tag + '_peak_k'] = pts[j][3]
                    span = max(ws[-1][tag + '_mid'] - ws[0][tag + '_mid'], 1e-6)
                    rec[tag + '_place'] = (pts[j][0] - ws[0][tag + '_mid']) / span if len(ws) > 1 else float('nan')
                    rec[tag + '_start'] = pts[0][1]
                    rec[tag + '_mean'] = float(np.mean([q[1] for q in pts]))
                else:
                    rec[tag + '_peak'] = rec[tag + '_place'] = rec[tag + '_start'] = rec[tag + '_mean'] = float('nan'); rec[tag + '_peak_k'] = -1
            PH.append(rec)
    add('melody', 'declination through a phrase, st/s', f"{mean([x['c_slope'] for x in PH]):+.2f}", f"{mean([x['t_slope'] for x in PH]):+.2f}")
    add('melody', "a phrase's first word, st from the clone's median", f"{mean([x['c_start'] for x in PH]):+.1f}", f"{mean([x['t_start'] for x in PH]):+.1f}")
    add('melody', "a phrase's peak (a word's top tenth), st", f"{mean([x['c_peak'] for x in PH]):+.1f}", f"{mean([x['t_peak'] for x in PH]):+.1f}")
    add('melody', '   peak height error, st (RMS)', None, f"{rms([x['t_peak'] - x['c_peak'] for x in PH]):.1f}")
    add('melody', "   the peak's place in the phrase (0 start, 1 end)", f"{mean([x['c_place'] for x in PH]):.2f}", f"{mean([x['t_place'] for x in PH]):.2f}")
    multi = [x for x in PH if x['n'] >= 3 and x['c_peak_k'] >= 0 and x['t_peak_k'] >= 0]
    if multi:
        add('melody', '   on the same word (phrases of 3 words and more)', None,
            f"{sum(1 for x in multi if x['c_peak_k'] == x['t_peak_k'])} of {len(multi)}", len(multi))
    # the end of each phrase by kind: where the pitch ends (last 100 ms of voice), and the move over the last word
    for kind in ('statement', 'wh-question', 'yes/no question', 'exclamation', 'continuation'):
        E = {'c': [], 't': [], 'cm': [], 'tm': []}
        for n in names:
            p = plan[n]
            for ph in p['phrases']:
                if kind_of(ph) != kind:
                    continue
                for tag, S, med in (('c', ref[n], rm), ('t', tr[n], rm)):
                    s, e = S['words'][ph['last']][1], S['words'][ph['last']][2]
                    t, f = frames_in(S, s, e)
                    if len(f) < 6:
                        E[tag].append(float('nan')); E[tag + 'm'].append(float('nan')); continue
                    z = st(f, med)
                    end = float(np.median(z[-10:]))
                    E[tag].append(end)
                    E[tag + 'm'].append(end - float(np.max(z[:max(3, len(z) - 10)])) if kind in ('statement', 'wh-question', 'exclamation')
                                        else end - float(np.min(z[:max(3, len(z) - 10)])))
        if E['c']:
            what = 'fall from the last word\'s top' if kind in ('statement', 'wh-question', 'exclamation') else 'rise from the last word\'s bottom'
            add('melody', f'{kind}: ends at, st from the clone\'s median', f"{mean(E['c']):+.1f}", f"{mean(E['t']):+.1f}", len(E['c']))
            add('melody', f'{kind}: {what}, st', f"{mean(E['cm']):+.1f}", f"{mean(E['tm']):+.1f}")
            d = np.array(E['t']) - np.array(E['c'])
            add('melody', f'{kind}: end level error, st (RMS)', None, f'{rms(d):.1f}')
    # the contour, word by word
    def contour(sel, label):
        if not sel:
            return
        zc = np.array([w['c_z'] for w in sel]); zt = np.array([w['t_z'] for w in sel])
        pc = np.array([w['c_pts'] for w in sel]).ravel(); pt = np.array([w['t_pts'] for w in sel]).ravel()
        add('contour', f'{label}: distance of word levels, st (RMS)', None, f'{rms(zt - zc):.2f}', len(sel))
        add('contour', f'{label}: three points a word, st (RMS) / correlation', None, f'{rms(pt - pc):.2f} / {corr(pc, pt):.2f}')
    contour(W, 'all words')
    # with each line's own mean taken out: the shape only
    if W:
        d, pc_, pt_ = [], [], []
        for n in names:
            ws = [w for w in W if w['line'] == n]
            c = np.array([w['c_pts'] for w in ws]).ravel(); t = np.array([w['t_pts'] for w in ws]).ravel()
            ok = ~(np.isnan(c) | np.isnan(t))
            if ok.sum() >= 3:
                c = c - np.mean(c[ok]); t = t - np.mean(t[ok])
                d += list((t - c)[ok]); pc_ += list(c[ok]); pt_ += list(t[ok])
        add('contour', "   each line's mean taken out: st (RMS) / correlation", None, f'{rms(d):.2f} / {corr(pc_, pt_):.2f}')
    for label, f in (('first word of a phrase', lambda w: w['pos'] == 'initial'), ('inside a phrase', lambda w: w['pos'] == 'medial'),
                     ('last word of a phrase', lambda w: w['pos'] == 'final'), ('function words', lambda w: w['cls'] == 'function'),
                     ('content words without accent', lambda w: w['cls'] == 'content, no accent'),
                     ('accented words', lambda w: w['cls'] == 'accented'), ('nuclear words', lambda w: w['cls'] == 'nuclear')):
        sel = [w for w in W if f(w)]
        if sel:
            add('contour', f'{label}: level, st from the clone\'s median', f"{mean([w['c_z'] for w in sel]):+.1f}", f"{mean([w['t_z'] for w in sel]):+.1f}", len(sel))
            zc = np.array([w['c_z'] for w in sel]); zt = np.array([w['t_z'] for w in sel])
            add('contour', f'{label}: distance, st (RMS)', None, f'{rms(zt - zc):.2f}')

    # ---- loudness
    lc = np.array([w['c_lev'] for w in W]); lt = np.array([w['t_lev'] for w in W])
    add('loudness', "correlation of word levels (each line's median out)", None, f'{corr(lc, lt):.2f}')
    for label, f in (('function words', lambda w: w['cls'] == 'function'), ('accented and nuclear words', lambda w: w['cls'] in ('accented', 'nuclear')),
                     ('last word of a sentence', lambda w: w['sentence_final']), ('last word before a comma', lambda w: w['pos'] == 'final' and not w['sentence_final'])):
        sel = [w for w in W if f(w)]
        if sel:
            add('loudness', f"{label}: dB from the line's median word", f"{mean([w['c_lev'] for w in sel]):+.1f}", f"{mean([w['t_lev'] for w in sel]):+.1f}")
    return R, W, names

# ---------------------------------------------------------------- the table

def brief(rows):
    """The numbers a change is judged by, on one line."""
    r = {label: (c, t) for _, label, c, t, _ in rows}
    g = lambda label, i=1: (r.get(label, ('-', '-'))[i] or '-').strip()
    return (f"word length err {g('   the same with the mean taken out')} r {g('   per syllable of the word')}"
            f" | pauses same/clone/Tract {g('at the same place / only the clone / only Tract').replace(' ', '')} err {g('pause length error, ms (RMS)')} ms"
            f" | median {g('F0 median, Hz')} Hz, 5-95% {g('F0 5th to 95th percentile, Hz')}"
            f" | peak err {g('   peak height error, st (RMS)')} place {g("   the peak's place in the phrase (0 start, 1 end)")} same {g('   on the same word (phrases of 3 words and more)').replace(' of ', '/')}"
            f" | statement end err {g('statement: end level error, st (RMS)')}"
            f" | words {g('all words: distance of word levels, st (RMS)')} st, 3 points {g('all words: three points a word, st (RMS) / correlation').replace(' ', '')}, shape {g("   each line's mean taken out: st (RMS) / correlation").replace(' ', '')}")

def split(index):
    """Every third line of each set is held back (the second, fifth, ...: that way both parts have questions)."""
    count, tune, held = {}, [], []
    for name, _ in index:
        s = name[0]
        i = count.get(s, 0)
        count[s] = i + 1
        (held if i % 3 == 1 else tune).append(name)
    return tune, held

def read_index():
    out = []
    for l in open(os.path.join(CLONE, 'index.tsv')):
        l = l.rstrip('\n')
        if l and not l.startswith('#'):
            a, b = l.split('\t')[:2]
            out.append((a, b))
    return out

def main(argv):
    settings, tract, lines, sets, out_json, show_words, check, short = [], 'plan', 'both', None, None, False, None, False
    if argv[:1] == ['--heard-worker']:
        return heard_worker()
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--set': settings.append(argv[i + 1]); i += 1
        elif a == '--tract': tract = argv[i + 1]; i += 1
        elif a == '--lines': lines = argv[i + 1]; i += 1
        elif a == '--sets': sets = argv[i + 1].split(','); i += 1
        elif a == '--json': out_json = argv[i + 1]; i += 1
        elif a == '--words': show_words = True
        elif a == '--brief': short = True
        elif a == '--align-check': check = argv[i + 1]; i += 1
        elif a in ('-h', '--help'): print(__doc__); return
        else: sys.exit(f'manner.py: {a}?')
        i += 1
    index = read_index()
    if sets:
        index = [(n, t) for n, t in index if n[0] in sets]
    plan = plans(index, settings)
    if check:
        return align_check(check, index, plan)
    texts = dict(index)
    ref = {n: side_from_audio(a, texts[n]) for n, a in recordings(CLONE, index).items()}
    dropped = [n for n, _ in index if n in ref and not (ref[n]['ok'] and len(ref[n]['words']) == len(plan[n]['words']))]
    if tract == 'plan':
        tr = {n: side_from_plan(p) for n, p in plan.items()}
    else:
        tr = {n: side_from_audio(a, texts[n]) for n, a in recordings(tract, index, listen=False).items()}
    tune, held = split(index)
    cols = {'tune': tune, 'held': held, 'all': [n for n, _ in index]}
    which = ['tune', 'held'] if lines == 'both' else [lines]
    res = {w: measure(cols[w], plan, ref, tr) for w in which}
    if short:
        for w in which:
            print(f'{w}: {brief(res[w][0])}')
        return
    print(f"clone against Tract ({'its plan' if tract == 'plan' else tract}){' with ' + ' '.join(settings) if settings else ''}")
    if dropped:
        print('dropped (the recogniser did not hear the words): ' + ', '.join(dropped))
    W0 = 54
    print(f"{'':{W0}}" + ''.join(f"{'n':>6}{w + ': clone':>16}{'Tract':>16}" for w in which))
    rows = [r[0] for r in res.values()]
    # the splits have the same rows unless a kind of phrase is missing in one: walk by label
    order = []
    for r in rows:
        for k, x in enumerate(r):
            key = (x[0], x[1], sum(1 for y in r[:k] if y[:2] == x[:2]))
            if key not in order:
                order.append(key)
    sec0 = None
    for key in order:
        if key[0] != sec0:
            sec0 = key[0]
            print(f'-- {sec0}')
        line = f'{key[1]:{W0}}'
        for r in rows:
            m = [x for x in r if x[:2] == key[:2]]
            if key[2] < len(m):
                _, _, c, t, n = m[key[2]]
                line += f"{n:>6}{'' if c is None else c:>16}{'' if t is None else t:>16}"
            else:
                line += f"{'':>6}{'-':>16}{'-':>16}"
        print(line)
    if show_words:
        for w in which:
            print(f'\n{w}: line, word, place, class, clone ms, Tract ms, clone st, Tract st')
            for x in res[w][1]:
                print(f"{x['line']}\t{x['text']:12}\t{x['pos']:8}\t{x['cls']:18}\t{1000 * x['c_dur']:.0f}\t{1000 * x['t_dur']:.0f}\t{x['c_z']:+.1f}\t{x['t_z']:+.1f}")
    if out_json:
        json.dump({w: {'lines': res[w][2], 'rows': [list(r) for r in res[w][0]]} for w in which}, open(out_json, 'w'), indent=1)

def align_check(directory, index, plan):
    """Tract's own audio, its words found as in a recording, against where its plan put them
    (the audio starts 0.1 s before the plan's first phone)."""
    rec = recordings(directory, index, listen=False)
    ds, de, dd, n_ok, pz = [], [], [], 0, []
    for n, _ in index:
        if n not in rec or len(rec[n]['words']) != len(plan[n]['words']):
            continue
        for w, pw in zip(rec[n]['words'], plan[n]['words']):
            ds.append(w[1] - (pw['start'] / 1000 + 0.1)); de.append(w[2] - (pw['end'] / 1000 + 0.1))
            dd.append(math.log(max(w[2] - w[1], 0.02) / max((pw['end'] - pw['start']) / 1000, 0.02)))
        planned = {ph['last']: ph['pause'] / 1000 for ph in plan[n]['phrases'][:-1]}
        found = {k: b - a for k, a, b in rec[n]['pauses']}
        for k in set(planned) | set(found):
            pz.append((n, k, planned.get(k), found.get(k)))
    print(f'{len(ds)} words in {len(rec)} lines')
    print(f'word starts: found - planned, ms: mean {1000 * mean(ds):+.0f}, sd {1000 * float(np.std(ds)):.0f}')
    print(f'word ends:   mean {1000 * mean(de):+.0f}, sd {1000 * float(np.std(de)):.0f}')
    print(f'word length, log ratio found/planned: mean {mean(dd):+.3f}, sd {float(np.std(dd)):.3f}')
    both = [(a, b) for _, _, a, b in pz if a and b]
    print(f'pauses: planned {sum(1 for x in pz if x[2])}, found {sum(1 for x in pz if x[3])}, both {len(both)}')
    if both:
        d = np.array([b - a for a, b in both])
        print(f'pause length found - planned, ms: mean {1000 * mean(d):+.0f}, sd {1000 * float(np.std(d)):.0f}')

if __name__ == '__main__':
    main(sys.argv[1:])
