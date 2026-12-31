# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Count the published outputs of other systems again, with the standard scorer and without its time limit.

Three public things are downloaded from CAMeL Lab's repositories, at fixed commits and checked by SHA-256: the answer keys
of the QALB-2014 development set, the output of every system, and the M2 scorer (GPL-3.0: it runs from the download and is
not kept here). QALB is free for research and evaluation and may not be passed on, so its text stays in the cache folder,
which git ignores, and this program prints numbers only. The test sets are not touched. Needs Python 3.10 and numpy.

  python benchmark/field/recount.py                     every system, compared with field.json; exit code 1 if one differs
  python benchmark/field/recount.py sweet-nopnx vote-4  only these; --without or --with for one of the two keys
  python benchmark/field/recount.py --comments IN.txt   the comments of the development set, one on a line, for a system of your own
  python benchmark/field/recount.py --file OUT.txt      any output with its punctuation, one line for every comment, counted the same way
  python benchmark/field/recount.py --makers            is this the makers' scorer? Their files must give their figures; a few minutes
  python benchmark/field/recount.py --key               what the two answer keys ask for
  python benchmark/field/recount.py --write             put new counts into field.json
"""
import argparse, collections, hashlib, json, os, re, sys, time, unicodedata, urllib.parse, urllib.request
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELD = json.loads((HERE / 'field.json').read_text('utf-8'))
RE = FIELD['recount']
DRAWS, CHUNK, SEED = 10000, 500, 20261229


def fetch(cache, name):
    """a file of one of the two repositories, as 'repository/path', from the cache or from GitHub"""
    path = cache / name; repo, _, inside = name.partition('/')
    if not path.exists():
        url = f"https://raw.githubusercontent.com/CAMeL-Lab/{repo}/{FIELD['repos'][repo]['commit']}/{urllib.parse.quote(inside)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != RE['sha256'][name]: sys.exit(f'{name} is not the file that we counted')
    return path


# ---------------------------------------------------------------- text
is_mark = lambda c: unicodedata.category(c)[0] in 'PS' or c in 'amp'      # the makers' program takes these three letters off too, by a slip in its '&amp;'
bare = lambda s: ' '.join(filter(None, (''.join(c for c in t if not is_mark(c)) for t in s.split())))   # as the makers take punctuation off


def lines(path):
    t = path.read_text('utf-8').split('\n')
    return [' '.join(l.split()) for l in (t[:-1] if t[-1] == '' else t)]


# ---------------------------------------------------------------- the scorer
def start(folder):
    global scorer
    sys.path.insert(0, folder)
    from m2scorer import levenshtein as scorer


def one(job):
    name, i, out, source, gold = job
    return name, i, scorer.batch_multi_pre_rec_f1_row(out, source, gold, 2, 0.5, False, False, False, i, 0, 0, 0)


def count(cache, outputs, key):
    """for every system, as soon as it is ready: the right, proposed and wanted edits of every comment"""
    import numpy as np
    for f in RE['scorer']: folder = fetch(cache, f).parent
    (folder / '__init__.py').touch(); sys.path.insert(0, str(folder.parent))
    from m2scorer.m2scorer import load_annotation
    source, gold = load_annotation(str(fetch(cache, key))); jobs = []
    for name, out in outputs.items():
        if len(out) != len(source): sys.exit(f'{name}: {len(out)} lines instead of {len(source)}')
        jobs += [(name, i, *x) for i, x in enumerate(zip(out, source, gold))]
    jobs.sort(key=lambda j: -len(j[3]))      # long comments first: one of them can take minutes
    a = {n: np.zeros((len(source), 3), np.int64) for n in outputs}; left = dict.fromkeys(outputs, len(source))
    with Pool(int(os.environ.get('JOBS', 0)) or os.cpu_count(), start, (str(folder.parent),)) as pool:
        for name, i, r in pool.imap_unordered(one, jobs):
            a[name][i] = r; left[name] -= 1
            if not left[name]: yield name, a[name]


def scores(a):
    """precision, recall and F0.5 in per cent, and the 95% range of F0.5 when the comments are drawn again 10,000 times"""
    import numpy as np
    def f05(c, p, g): return 100 * 1.25 * c / (0.25 * g + p)
    c, p, g = a.sum(0); rng = np.random.default_rng(SEED)
    draws = np.concatenate([f05(*a[rng.integers(0, len(a), (CHUNK, len(a)))].sum(1).T) for _ in range(DRAWS // CHUNK)])
    return {'edits': [int(c), int(p), int(g)], 'P': round(100 * c / p, 2), 'R': round(100 * c / g, 2), 'F0.5': round(f05(c, p, g), 2),
            'range': [round(float(x), 2) for x in np.percentile(draws, [2.5, 97.5])]}


def makers(cache, which):
    """The makers' program gives a comment 30 seconds and then takes it as if nothing had been corrected. They saved their
    outputs in that state too (.pp). Counted here, without any limit, those files must give the makers' own figures."""
    said = {f['system']: f for f in FIELD['figures'] if f['test'] == 'qalb14-dev' and f.get('punctuation') == (which == 'with')}
    outs = {n: lines(fetch(cache, s['file'] + ('.pp' if which == 'with' else '.nopnx.pp'))) for n, s in RE['systems'].items() if n in said}
    for name, a in count(cache, outs, RE['keys'][which]):
        r, m = ([x[k] for k in ('P', 'R', 'F0.5')] for x in (scores(a), said[name]))
        print(f"{which:<7} {name:<16} P {r[0]:5.2f}  R {r[1]:5.2f}  F0.5 {r[2]:5.2f}  {'the same as the makers say' if r == m else f'DIFFERENT: the makers say {m}'}", flush=True)
        yield r == m


# ---------------------------------------------------------------- what the key asks for
FOLD = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ؤ': 'و', 'ئ': 'ي', 'ء': None})
last = lambda s: re.sub(r'ى(?= |$)', 'ي', re.sub(r'ة(?= |$)', 'ه', s))
CASE = re.compile(r'(.+)(ون|ين|ان)$')


def steps(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1): new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def kind(a, b):
    """what one edit of the key changes; the first that fits"""
    if bare(a) == bare(b): return 'only punctuation'
    a, b = bare(a), bare(b); x, y = last(a).translate(FOLD), last(b).translate(FOLD)
    if a.count(' ') != b.count(' ') and x.replace(' ', '') == y.replace(' ', ''): return 'a space, put in or taken out'
    if a.translate(FOLD) == b.translate(FOLD): return 'hamza'
    if x == y: return 'ta marbuta or alif maqsura at the end of a word'
    if (m := CASE.match(x)) and (n := CASE.match(y)) and m[1] == n[1]: return 'ending of the plural or dual (-ūn, -īn, -ān)'
    short, long = sorted((x, y), key=len)
    if ' ' not in long and long == short + 'ا' and short[-1:] not in ('', 'و'): return "the accusative's alif at the end (-an)"
    if ' ' not in x + y and x and y: return {1: 'one other letter', 2: 'two other letters'}.get(steps(x, y), 'more of the word')
    return 'more than one word, or a whole word added or dropped'


def key(cache):
    out = {}
    for which, name in RE['keys'].items():
        n = collections.Counter(); src = []
        for l in fetch(cache, name).read_text('utf-8').splitlines():
            if l.startswith('S '): src = l[2:].split()
            if l.startswith('A '):
                f = l[2:].split('|||'); s, e = map(int, f[0].split())
                if f[1] != 'noop': n[kind(' '.join(src[s:e]), '' if f[2] == '-NONE-' else f[2].split('||')[0].strip())] += 1
        out[which] = dict(n.most_common())
    return out


# ---------------------------------------------------------------- main
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(); p.add_argument('names', nargs='*'); p.add_argument('--file'); p.add_argument('--comments'); p.add_argument('--key', action='store_true'); p.add_argument('--makers', action='store_true')
    p.add_argument('--with', dest='w', action='store_true'); p.add_argument('--without', dest='wo', action='store_true')
    p.add_argument('--write', action='store_true'); p.add_argument('--cache', default=str(HERE / '.cache')); o = p.parse_args()
    cache = Path(o.cache); bad = 0; ways = ['with'] * (o.w or not o.wo) + ['without'] * (o.wo or not o.w)
    if o.comments:
        text = [l[2:] for l in fetch(cache, RE['keys']['with']).read_text('utf-8').split('\n') if l.startswith('S ')]
        Path(o.comments).write_text('\n'.join(text) + '\n', 'utf-8', newline='\n'); print(f"{len(text):,} comments in {o.comments}. They are QALB's: free for research and evaluation, not to be passed on."); sys.exit()
    if o.makers:
        same = [x for which in ways for x in makers(cache, which)]
        print(f"{sum(same)} of {len(same)} the same"); sys.exit(not same or not all(same))
    if o.key:
        got = key(cache)
        for which, n in got.items():
            total = sum(n.values()); print(f'{which} punctuation: {total} edits')
            for k, v in n.items(): print(f'  {v:6} {100 * v / total:5.1f}%  {k}')
        bad = got != RE['key'] and not o.write; RE['key'] = got
        print('the same as field.json' if not bad else 'DIFFERENT from field.json')
    for which in [] if o.key else ways:
        t = time.time(); systems = {o.file: {}} if o.file else {n: RE['systems'][n] for n in o.names or RE['systems']}
        got = {n: lines(Path(n) if o.file else fetch(cache, s['bare'] if which == 'without' and 'bare' in s else s['file'])) for n, s in systems.items()}
        if which == 'without': got = {n: [bare(l) for l in out] for n, out in got.items()}
        for name, a in count(cache, got, RE['keys'][which]):
            s = systems[name]; r = scores(a); old = s.get(which)
            said = '' if o.file else 'new' if not old else 'the same as field.json' if r == old else f'DIFFERENT from field.json: {old}'
            bad |= said[:3] in ('new', 'DIF') and not o.write; s[which] = r
            print(f"{which:<7} {name:<16} P {r['P']:5.2f}  R {r['R']:5.2f}  F0.5 {r['F0.5']:5.2f} ({r['range'][0]:.2f} to {r['range'][1]:.2f})  {r['edits']}  after {time.time() - t:.0f} s  {said}", flush=True)
    if o.write: (HERE / 'field.json').write_text(json.dumps(FIELD, ensure_ascii=False, indent=1) + '\n', 'utf-8')
    sys.exit(int(bad))
