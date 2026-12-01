#!/usr/bin/env python3
"""Word error rate of rendered test sets, per set, and which words fail.
   wer_sets.py [--model medium.en] DIR set.tsv [set.tsv ...]
   wer_sets.py --rescore [--model medium.en] DIR set.tsv [...]   (again from DIR/asr.tsv, without the recogniser)
Each set is the list `say --list` rendered (name<TAB>text lines, # comments); DIR/name.wav is
heard by the recogniser of asr.py (faster-whisper small.en). Prints each file (WER, heard), each
set's WER (errors over all its words) and mean sentence WER, the reference words that were
missed or misheard, and for a carrier set ("Say ___ again.", "I said ___ again.") how many
target words were heard; where a set's third column names what a line tests (its first word is
the group), the target words heard per group and what was heard for the others. Numbers the
recogniser writes as digits count as their words ("5" is "five"). Writes DIR/asr.tsv (another
model: DIR/asr-<model>.tsv). A file that is already there is not heard again unless it is older
than its WAV. Run with the venv in /mnt/storage/plint/tract/asr."""
import sys, os, re

ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()


def number_words(n):
    if n < 20: return [ONES[n]]
    if n < 100: return [TENS[n // 10 - 2]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        rest = number_words(n % 100) if n % 100 else []
        return [ONES[n // 100], 'hundred'] + rest
    return [str(n)]


def words(t):
    out = []
    for w in re.findall(r"[a-z0-9']+", t.lower().replace('-', ' ')):
        out += number_words(int(w)) if w.isdigit() and int(w) < 1000 else [w]
    return out


def align(r, h):
    """Levenshtein alignment: the reference words that were deleted or substituted (with what
    was heard), and the number of errors."""
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] != h[j-1]))
    i, j, bad = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1]):
            if r[i-1] != h[j-1]: bad.append((r[i-1], h[j-1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i-1][j] + 1:
            bad.append((r[i-1], '-')); i -= 1
        else:
            j -= 1
    return d[n][m], list(reversed(bad))


def read_set(path):
    out = []
    for line in open(path, encoding='utf-8'):
        if not line.strip() or line.startswith('#'): continue
        c = line.rstrip('\n').split('\t')
        if len(c) >= 2: out.append((c[0], c[1], c[2] if len(c) > 2 else ''))
    return out


def target(r):
    """The words tested in a carrier line ("Say ___ again.", "I said ___ again.", "The word is
    ___."), or None."""
    for head, tail in ((['say'], ['again']), (['i', 'said'], ['again']), (['the', 'word', 'is'], [])):
        n = len(r) - len(tail)
        if r[:len(head)] == head and r[n:] == tail and n > len(head):
            return r[len(head):n]
    return None


def main(argv):
    rescore, model = False, 'small.en'
    while argv[:1] and argv[0].startswith('--'):
        if argv[0] == '--rescore': rescore, argv = True, argv[1:]
        elif argv[0] == '--model' and len(argv) > 1: model, argv = argv[1], argv[2:]
        else:
            print(__doc__); return
    if len(argv) < 2:
        print(__doc__); return
    d, sets = argv[0], argv[1:]
    asr_tsv = os.path.join(d, 'asr.tsv' if model == 'small.en' else f'asr-{model}.tsv')
    heard, kept = {}, {}
    if os.path.exists(asr_tsv):
        for line in open(asr_tsv, encoding='utf-8'):
            c = line.rstrip('\n').split('\t')
            if len(c) < 2: continue
            wav = os.path.join(d, c[1] + '.wav')
            if rescore or (os.path.exists(wav) and os.path.getmtime(wav) <= os.path.getmtime(asr_tsv)):
                heard[c[1]] = (c[3] if len(c) > 3 else '', c[4] if len(c) > 4 else '')
                kept[c[1]] = line
        if not rescore:
            # Only what is still true stays in the file: each new line is added to it as it is
            # heard, so a run that is stopped goes on from there.
            with open(asr_tsv, 'w', encoding='utf-8') as f:
                f.writelines(kept.values())
    m = None
    rows, summary = [], []
    for s in sets:
        name = os.path.basename(s).rsplit('.', 1)[0]
        errs = refs = 0; per = []; bad_words = []; carrier_ok = carrier_n = 0
        groups = {}; missed = []
        for key, text, note in read_set(s):
            if key in heard and (rescore or heard[key][0] == text):
                hyp = heard[key][1]
            elif rescore:
                hyp = ''
            else:
                if m is None:
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    from asr import load16k
                    from faster_whisper import WhisperModel
                    m = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=2,
                                     download_root=os.path.join(os.path.dirname(sys.executable), '..', '..', 'models'))
                segs, _ = m.transcribe(load16k(os.path.join(d, key + '.wav')), language='en', beam_size=5,
                                       condition_on_previous_text=False)
                hyp = ' '.join(x.text.strip() for x in segs)
                with open(asr_tsv, 'a', encoding='utf-8') as f:
                    f.write('\t'.join([name, key, '', text, hyp]) + '\n')
            r, h = words(text), words(hyp)
            e, bad = align(r, h)
            errs += e; refs += len(r); per.append(e / max(1, len(r)))
            bad_words += [f'{a}->{b}' for a, b in bad]
            t = target(r)
            if t:
                ok = all(w in h for w in t)
                carrier_n += 1; carrier_ok += ok
                g = note.split()[0] if note.split() else ''
                a = groups.setdefault(g, [0, 0]); a[0] += ok; a[1] += 1
                if not ok:
                    missed.append(f"{' '.join(t)}->{hyp.strip() or '-'}")
            rows.append((name, key, e / max(1, len(r)), text, hyp))
            print(f'{key}\tWER {e / max(1, len(r)):.2f}\t{text}\theard: {hyp}', flush=True)
        line = f'{name}: WER {errs / max(1, refs):.3f} ({errs}/{refs} words), mean sentence WER {sum(per) / max(1, len(per)):.3f} over {len(per)}'
        if carrier_n:
            line += f', target words heard {carrier_ok}/{carrier_n}'
        summary.append(line)
        if 1 < len(groups) < carrier_n:
            summary.append('  by group: ' + ', '.join(f'{g or "-"} {a[0]}/{a[1]}' for g, a in groups.items()))
            summary.append('  targets missed: ' + ('; '.join(missed) if missed else 'none'))
        summary.append('  failed: ' + (', '.join(bad_words) if bad_words else 'none'))
    if not rescore:
        old = dict(kept)
        for r in rows:
            old[r[1]] = '\t'.join([r[0], r[1], f'{r[2]:.3f}', r[3], r[4]]) + '\n'
        with open(asr_tsv, 'w', encoding='utf-8') as f:
            f.writelines(old.values())
    print()
    for l in summary: print(l)


if __name__ == '__main__':
    main(sys.argv[1:])
