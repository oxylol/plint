#!/usr/bin/env python3
"""Word error rate of rendered test sets, per set, and which words fail.
   wer_sets.py DIR set.tsv [set.tsv ...]
   wer_sets.py --rescore DIR set.tsv [...]     (again from DIR/asr.tsv, without the recogniser)
Each set is the list `say --list` rendered (name<TAB>text lines, # comments); DIR/name.wav is
heard by the recogniser of asr.py (faster-whisper small.en). Prints each file (WER, heard), each
set's WER (errors over all its words) and mean sentence WER, the reference words that were
missed or misheard, and for a carrier set ("Say ___ again.") how many target words were heard.
Numbers the recogniser writes as digits count as their words ("5" is "five"). Writes
DIR/asr.tsv. Run with the venv in /mnt/storage/plint/tract/asr."""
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
        if len(c) >= 2: out.append((c[0], c[1]))
    return out


def main(argv):
    rescore = argv[:1] == ['--rescore']
    if rescore: argv = argv[1:]
    if len(argv) < 2:
        print(__doc__); return
    d, sets = argv[0], argv[1:]
    heard = {}
    if rescore:
        for line in open(os.path.join(d, 'asr.tsv'), encoding='utf-8'):
            c = line.rstrip('\n').split('\t')
            heard[c[1]] = c[4] if len(c) > 4 else ''
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from asr import load16k
        from faster_whisper import WhisperModel
        m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=2,
                         download_root=os.path.join(os.path.dirname(sys.executable), '..', '..', 'models'))
    rows, summary = [], []
    for s in sets:
        name = os.path.basename(s).rsplit('.', 1)[0]
        errs = refs = 0; per = []; bad_words = []; carrier_ok = carrier_n = 0
        for key, text in read_set(s):
            if rescore:
                hyp = heard.get(key, '')
            else:
                segs, _ = m.transcribe(load16k(os.path.join(d, key + '.wav')), language='en', beam_size=5,
                                       condition_on_previous_text=False)
                hyp = ' '.join(x.text.strip() for x in segs)
            r, h = words(text), words(hyp)
            e, bad = align(r, h)
            errs += e; refs += len(r); per.append(e / max(1, len(r)))
            bad_words += [f'{a}->{b}' for a, b in bad]
            if r[:1] == ['say'] and r[-1:] == ['again'] and len(r) >= 3:
                carrier_n += 1
                carrier_ok += all(t in h for t in r[1:-1])
            rows.append((name, key, e / max(1, len(r)), text, hyp))
            print(f'{key}\tWER {e / max(1, len(r)):.2f}\t{text}\theard: {hyp}', flush=True)
        line = f'{name}: WER {errs / max(1, refs):.3f} ({errs}/{refs} words), mean sentence WER {sum(per) / max(1, len(per)):.3f} over {len(per)}'
        if carrier_n:
            line += f', target words heard {carrier_ok}/{carrier_n}'
        summary.append(line)
        summary.append('  failed: ' + (', '.join(bad_words) if bad_words else 'none'))
    if not rescore:
        with open(os.path.join(d, 'asr.tsv'), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write('\t'.join([r[0], r[1], f'{r[2]:.3f}', r[3], r[4]]) + '\n')
    print()
    for l in summary: print(l)


if __name__ == '__main__':
    main(sys.argv[1:])
