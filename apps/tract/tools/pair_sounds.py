#!/usr/bin/env python3
"""The consonant each line of a pairs set tests: was it heard, whatever became of the rest of
the word?
   pair_sounds.py DIR [DIR ...] -- pairs.tsv [more.tsv]
For every DIR (rendered and scored: DIR/asr.tsv) and every group of the set (the third column's
first word) the number of lines where the tested consonant is in what was heard: the first
consonant of the word in a group named ...-onset, ...-cluster, ...-medial, r, l or w, the last
one in a ...-coda group, a final s or z in a plural group (and none in a singular one). By
spelling, so roughly: "dupe" for "dip" has its /d/, "pair" for "pear" its /p/, "bad" for "bet"
has lost its /t/. The word error rate counts the whole word and is moved by vowels and by the
frame; this counts only what the consonant round was about. `--model medium.en` reads
DIR/asr-medium.en.tsv."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wer_sets import words, read_set, target

VOWELS = 'aeiouy'


def onset(w):
    """The first consonant sound of a word, by its spelling ('' for a vowel)."""
    w = re.sub(r"[^a-z]", '', w.lower())
    for a, b in (('wh', 'w'), ('wr', 'r'), ('kn', 'n'), ('ph', 'f'), ('th', 'T'), ('sh', 'S'), ('ch', 'C'), ('qu', 'k')):
        if w.startswith(a): return b
    if not w or w[0] in 'aeiou': return ''
    if w[0] == 'c': return 's' if w[1:2] in ('e', 'i', 'y') else 'k'
    if w[0] == 'q': return 'k'
    return w[0]


def coda(w):
    """The last consonant sound of a word, by its spelling ('' when it ends in a vowel)."""
    w = re.sub(r"[^a-z]", '', w.lower())
    if len(w) > 2 and w.endswith('e') and w[-2] not in VOWELS: w = w[:-1]      # a silent e
    for a, b in (('ght', 't'), ('ck', 'k'), ('gue', 'g'), ('th', 'T'), ('sh', 'S'), ('ch', 'C'), ('ll', 'l'), ('ed', 'd')):
        if w.endswith(a): return b
    if not w or w[-1] in VOWELS or w[-1] == 'w': return ''
    if w[-1] in 'cq': return 'k'
    if w[-1] in 'sz' or w[-1] == 'x': return 's'
    return w[-1]


def heard_target(text, hyp):
    """The words heard in the place of the target (the frame's own words taken off)."""
    r, h = words(text), words(hyp)
    t = target(r)
    if not t: return None, []
    frame = [w for w in r if w not in t]
    return t, [w for w in h if w not in frame] or []


def tested(group, t, h):
    """True if the consonant the group tests is in what was heard."""
    want = t[0] if not group.endswith('coda') and not group.startswith(('plural', 'singular')) else t[-1]
    if not h: return False
    g = group.replace('-vowel', '')
    if g.startswith('plural'): return coda(h[-1]) == 's' or any(coda(w) == 's' for w in h)
    if g.startswith('singular'): return coda(h[-1]) != 's'
    if g.endswith('coda'): return coda(h[-1]) == coda(want)
    return onset(h[0]) == onset(want)


def main(argv):
    model = 'small.en'
    if argv[:1] == ['--model']:
        model, argv = argv[1], argv[2:]
    if '--' not in argv:
        print(__doc__); return
    k = argv.index('--')
    dirs, sets = argv[:k], argv[k + 1:]
    lines = [l for s in sets for l in read_set(s)]
    groups = []
    for _, _, note in lines:
        g = note.split()[0] if note.split() else ''
        if g and g not in groups: groups.append(g)
    table = {}
    for d in dirs:
        heard = {}
        for line in open(os.path.join(d, 'asr.tsv' if model == 'small.en' else f'asr-{model}.tsv'), encoding='utf-8'):
            c = line.rstrip('\n').split('\t')
            if len(c) > 4: heard[c[1]] = (c[3], c[4])
        for key, text, note in lines:
            g = note.split()[0] if note.split() else ''
            if not g or key not in heard or heard[key][0] != text: continue
            t, h = heard_target(text, heard[key][1])
            if t is None: continue
            a = table.setdefault((d, g), [0, 0])
            a[0] += tested(g, t, h); a[1] += 1
    names = [os.path.basename(os.path.normpath(d)) for d in dirs]
    print(f"{'group':<22}" + ''.join(f'{n:>10}' for n in names))
    total = {d: [0, 0] for d in dirs}
    for g in groups:
        row = f'{g:<22}'
        for d in dirs:
            a = table.get((d, g))
            row += f"{(str(a[0]) + '/' + str(a[1])) if a else '-':>10}"
            if a: total[d][0] += a[0]; total[d][1] += a[1]
        print(row)
    print(f"{'all':<22}" + ''.join(f"{str(total[d][0]) + '/' + str(total[d][1]):>10}" for d in dirs))


if __name__ == '__main__':
    main(sys.argv[1:])
