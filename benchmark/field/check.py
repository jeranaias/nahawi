# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Write the tables of SCOREBOARD.md and README.md and the chart, and check them against their sources.

  python benchmark/field/check.py             ends with an error if a table or the chart is not what field.json gives
  python benchmark/field/check.py --sources   also fetches the makers' own score files (numbers only, at fixed commits) and
                                              the pages of the models, and compares figures, sizes and licences with them;
                                              lists the figures that stand only in a paper, for a reader to look up
  python benchmark/field/check.py --write     writes the tables and the chart

field.json holds every figure with the file or the table of the paper that it comes from, and our own counts, which
recount.py makes. The tables stand between <!-- table: NAME --> and <!-- end -->; the chart is docs/readme/field-dark.svg
and field-light.svg.
Needs Python 3.10; --sources needs the network.
"""
import json, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
PAGES = {'SCOREBOARD.md': ['beat', 'test', 'dev', 'facts', 'key', 'models'], 'README.md': ['chart', 'short', 'wrong']}
D = json.loads((HERE / 'field.json').read_text('utf-8')); S, T, F, RE = D['systems'], D['tests'], D['figures'], D['recount']['systems']
KEY = D['recount']['key']; N = {w: sum(k.values()) for w, k in KEY.items()}

raw = lambda name: '{}/{}/{}'.format(D['repos'][name.split('/')[0]]['url'].replace('github.com', 'raw.githubusercontent.com'), D['repos'][name.split('/')[0]]['commit'], urllib.parse.quote(name.split('/', 1)[1]))
page = lambda name: '{}/blob/{}/{}'.format(D['repos'][name.split('/')[0]]['url'], D['repos'][name.split('/')[0]]['commit'], urllib.parse.quote(name.split('/', 1)[1]))
source = lambda f: page(f['file']) if 'file' in f else D['papers'][f['paper']]['url']
show = lambda x: str(Decimal(str(x)).quantize(Decimal('0.1'), ROUND_HALF_UP))      # 65.55 is 65.6, as on paper
link = lambda f: f"[{show(f['F0.5'])}]({source(f)})"
paper = lambda s: f"[{S[s]['name']}]({D['papers'][S[s]['paper']]['url']})"
f05 = lambda p, r: 125 * p * r / (25 * p + 100 * r)
own = lambda r: (100 * r['edits'][0] / r['edits'][1], 100 * r['edits'][0] / r['edits'][2], 125 * r['edits'][0] / (r['edits'][1] + r['edits'][2] / 4))      # our counts, rounded once


def find(system, test, punctuation):
    return next((f for f in F if (f['system'], f['test'], f.get('punctuation')) == (system, test, punctuation)), None)


def table(head, rows):
    return '\n'.join('| ' + ' | '.join(r) + ' |' for r in [head, ['---' if h[0] != '>' else '--:' for h in head], *rows]).replace('| >', '| ')


def beat():
    def best(t, p):
        f = max((f for f in F if f['test'] == t and f.get('punctuation') == p), key=lambda f: f['F0.5'], default=None)
        return f"**{link(f)}** {S[f['system']]['name']}" if f else 'not published'
    rows = [[f"**{T[t]['name']}**", T[t]['what'], best(t, 1), best(t, 0)] for t in T if t != 'nahw']
    f = next(f for f in F if f['test'] == 'nahw')
    odd = [f for f in F if f.get('as printed')]; both = lambda n: ' and '.join(map(show, n))
    return table(['Test', 'What it is', 'With punctuation (official)', 'Without punctuation'], rows + [[f"**{T['nahw']['name']}**", T['nahw']['what'], f"**[{show(f['accuracy'])}%]({source(f)})** of the mistakes corrected, {S[f['system']]['name']}", '']]) + f"""

- The two columns can hold different systems, since few makers publish both.
- ArbESC+'s {both(f['F0.5'] for f in odd)} are as its paper prints them. Its precision and recall in the same rows give {both(f05(f['P'], f['R']) for f in odd)}. On QALB-2014 dev, the best figure that can be counted again is the 4-Ensemble's {link(find('vote-4', 'qalb14-dev', 1))}.
- The ZAEBUC tests are small. A few sentences more or less move their scores a lot."""


def test():
    out = []
    for s in S:
        a, b = find(s, 'qalb14-test', 1), find(s, 'qalb14-test', 0)
        if a: out.append((-a['F0.5'], [paper(s), S[s]['what'], S[s]['weights'] or 'not stated', show(a['P']), show(a['R']), f'**{link(a)}**', link(b) if b else '']))
    f1 = max(2 * f['P'] * f['R'] / (f['P'] + f['R']) for f in F if f['test'] == 'qalb14-test' and f['punctuation']); e = D['elsewhere']
    return table(['System', 'How it works', 'Weights', '>Precision', '>Recall', '>**F0.5**', '>F0.5 without punctuation'], [r for _, r in sorted(out, key=lambda x: x[0])]) + f"""

- ArbESC+ also learned from the training sets of QALB-2015 and ZAEBUC. CAMeL Lab trained its systems for this test on QALB-2014 alone.
- Weights are the makers' numbers. For Seq2Seq++ on this test they are its two parts, AraBART (139M) and a tagger on CAMeLBERT (109M).
- Not in the table: a thesis at the American University of Beirut (2026) gives 80.9 for one AraT5, 81.6 for an ensemble and 82.4 with GPT-4o "on QALB-test" ([abstract]({e['thesis']['url']})). It does not say which QALB test, and its text is closed until May 2028.
- Not in the table: a paper of 2025 gives an F1 of 92.1% on QALB-2014 ([abstract]({e['f1']['url']})). The abstract does not name the scorer. The best F1 in this table is {show(f1)}."""


def dev():
    out = []
    for s, r in RE.items():
        p, q, f = own(r['without']); m, n = find(s, 'qalb14-dev', 0), find(s, 'qalb14-dev', 1)
        out.append((-f, [S[s]['name'], r.get('weights') or S[s]['weights'] or 'not stated', show(p), show(q), f'**{show(f)}**', ' to '.join(map(show, r['without']['range'])),
                         link(m) if m else '', show(own(r['with'])[2]), link(n) if n else '']))
    return table(['System', 'Weights', '>Precision', '>Recall', '>**F0.5**', '95% range', '>The makers say', '>F0.5 with punctuation', '>The makers say'], [r for _, r in sorted(out, key=lambda x: x[0])]) + f"""

- SWEET² NoPnx was trained without the punctuation edits, so its score with punctuation is low by design.
- Seq2Seq++ is here AraBART with a morphological analyser and 13 kinds of mistakes. The makers' best version for this set, with AraT5 ({S['seq2seq-t5']['weights']}), is missing: one comment kept the scorer busy for more than 15 minutes, and we stopped it. The makers give it {link(find('seq2seq-t5', 'qalb14-dev', 1))} with punctuation.
- Every trained system, the word list too, learned from QALB's own training set: the same website, corrected in the same project as the tests. A system that learned elsewhere has the harder task."""


def key():
    share = lambda w, k: f"{KEY[w].get(k, 0):,} ({100 * KEY[w].get(k, 0) / N[w]:.1f}%)" if KEY[w].get(k) else ''
    return table(['What is wrong', '>With punctuation', '>Without'], [[k, share('with', k), share('without', k)] for k in KEY['with']] + [['**all**', *(f'**{N[w]:,}**' for w in ('with', 'without'))]])


def models():
    who = {m: [S[s]['name'] for s in S if m in S[s].get('models', [])] for m in D['models']}
    return table(['Model', 'What it is', '>MB', 'Licence'], [[f'[{m}](https://huggingface.co/{m})', x.get('what') or ' and '.join(who[m]), f"{x['MB']:,}", x['licence']] for m, x in D['models'].items()])


def facts():
    c = KEY['without']; pc = lambda k: f'{100 * c[k] / N["without"]:.0f}%'; ceiling = f05(100, 100 * (N['with'] - KEY['with']['only punctuation']) / N['with'])
    gap = [abs(own(r[w])[2] - find(s, 'qalb14-dev', p)['F0.5']) for s, r in RE.items() for w, p in (('with', 1), ('without', 0)) if find(s, 'qalb14-dev', p)]
    v, one = own(RE['vote-4']['without']), own(RE['sweet-nopnx']['without']); case = sum(v for k, v in c.items() if k.startswith(('the accusative', 'ending of')))
    return '\n'.join([
        f"- **Punctuation is {100 * KEY['with']['only punctuation'] / N['with']:.0f}% of the official key.** A system that corrects everything else and leaves commas and full stops alone cannot pass {ceiling:.1f}.",
        f"- **The rest is mostly spelling.** Hamza alone is {pc('hamza')} of it, one other letter {pc('one other letter')}, a space {pc('a space, put in or taken out')}, ta marbuta or alif maqsura {pc('ta marbuta or alif maqsura at the end of a word')}. The endings of case and number are {100 * case / N['without']:.0f}%. A high score here says little about grammar.",
        f"- **Precision counts more than recall.** The 4-Ensemble finds {v[1]:.0f}% of the mistakes and the best single tagger {one[1]:.0f}%, but {v[0]:.0f}% of the 4-Ensemble's changes are right, against {one[0]:.0f}%, and so it leads by {v[2] - one[2]:.1f}.",
        f"- **Our counts and the makers' differ by up to {max(gap):.1f}.** Their program gives a comment 30 seconds and then counts it as if nothing had been corrected. Ours waits. They also saved their outputs in that state: counted from these files, our program gives all {len(gap)} of their figures exactly.",
    ])


# what the front page shows
WRONG = [('commas, full stops and the like', 'وصل الوفد أمس', 'وصل الوفد أمس.', 'only punctuation'), ('hamza', 'اعلنت', 'أعلنت', 'hamza'), ('one other letter', 'هاذا', 'هذا', 'one other letter'),
         ('a space', 'عبدالرحمن', 'عبد الرحمن', 'a space, put in or taken out'), ('ta marbuta or alif maqsura', 'الحكومه', 'الحكومة', 'ta marbuta or alif maqsura at the end of a word'),
         ('the alif of the ending -an', 'كان الجو جميل', 'كان الجو جميلا', "the accusative's alif at the end (-an)"), ('the ending of a plural or dual', 'وصل المهندسين', 'وصل المهندسون', 'ending of the plural or dual (-ūn, -īn, -ān)')]


def official():
    return sorted((f for f in F if f['test'] == 'qalb14-test' and f['punctuation']), key=lambda f: -f['F0.5'])


def svg(mode):
    """every system on the official test, best first; no row for Nahawi before it has been counted"""
    paper_, edge, ink, soft, dot = {'dark': ('#0f172a', '#334155', '#f1f5f9', '#94a3b8', '#38bdf8'), 'light': ('#ffffff', '#e2e8f0', '#0f172a', '#475569', '#0284c7')}[mode]
    rows = official(); lo, hi, left, right, top, step = 76, 84, 306, 600, 92, 34; x = lambda v: left + (v - lo) / (hi - lo) * (right - left); end = top + step * (len(rows) + 1); H = end + 40
    size = lambda s: S[s]['weights'] or 'size not stated'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{H}" viewBox="0 0 640 {H}" role="img" aria-label="F0.5 of {len(rows)} systems on the official test of QALB-2014, best first" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="15">',
           '<title>The official test today</title>', '<desc>' + '; '.join(f"{S[f['system']]['name']}: {show(f['F0.5'])}, {size(f['system'])}" for f in rows) + '</desc>',
           f'<rect x="0.5" y="0.5" width="639" height="{H - 1}" rx="12" fill="{paper_}" stroke="{edge}"/>', f'<text x="24" y="36" fill="{ink}" font-size="17" font-weight="600">The official test today: QALB-2014, F0.5 with punctuation</text>',
           f'<text x="24" y="57" fill="{soft}">Higher is better. Beside the names: the number of weights, by the makers.</text>']
    for v in range(lo, hi + 1, 2): out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 8}" y2="{end + 6}" stroke="{edge}"/><text x="{x(v):.1f}" y="{end + 24}" fill="{soft}" text-anchor="middle">{v}</text>')
    for i, f in enumerate(rows):
        y = top + step * i + step / 2
        out.append(f'<text x="24" y="{y + 5:.0f}" fill="{ink}" font-weight="600">{S[f["system"]]["name"]}</text><text x="176" y="{y + 5:.0f}" fill="{soft}">{size(f["system"])}</text>'
                   f'<circle cx="{x(f["F0.5"]):.1f}" cy="{y:.0f}" r="6" fill="{dot}"/><text x="{x(f["F0.5"]) + 14:.1f}" y="{y + 5:.0f}" fill="{ink}" font-weight="600" stroke="{paper_}" stroke-width="4" paint-order="stroke">{show(f["F0.5"])}</text>')
    y = top + step * len(rows) + step / 2
    out.append(f'<line x1="24" x2="{right}" y1="{y - step / 2:.0f}" y2="{y - step / 2:.0f}" stroke="{edge}"/><text x="24" y="{y + 6:.0f}" fill="{dot}" font-weight="700">Nahawi 2</text><text x="176" y="{y + 6:.0f}" fill="{soft}" stroke="{paper_}" stroke-width="6" paint-order="stroke">being built; gets its dot after one run on this test</text>')
    return '\n'.join(out + ['</svg>']) + '\n'


def chart():
    rows = official()
    return f"""<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/field-dark.svg">
    <img alt="Chart: {len(rows)} systems on the official test of QALB-2014, from {S[rows[0]['system']]['name']}, {show(rows[0]['F0.5'])}, to {S[rows[-1]['system']]['name']}, {show(rows[-1]['F0.5'])}. Nahawi 2 is being built and has no place yet. The numbers are in SCOREBOARD.md." src="docs/readme/field-light.svg" width="640">
  </picture>
</p>"""


def short():
    rows = official(); public = next(f for f in rows if 'file' in f); alone = max((f for f in rows if f['system'] in ('sweet-2', 'stageet-mh', 'seq2seq')), key=lambda f: f['F0.5'])
    small, m = min(((D['models'][m]['MB'], m) for s in S for m in S[s].get('models', []) if len(S[s]['models']) == 1), key=lambda x: x[0]); c = KEY['with']
    assert rows[0]['system'] == 'arbesc' and public['system'] == 'vote-4' and alone['system'] == 'sweet-2', 'the front page says who they are'
    return '\n'.join([
        f"- **To beat: {show(rows[0]['F0.5'])}.** ArbESC+ joins nine models, and its outputs are not public. The best that anyone can count again is {show(public['F0.5'])}: four systems that vote, GPT-4o among them.",
        f"- **One model alone** reaches {show(alone['F0.5'])} (SWEET², {S['sweet-2']['weights']} weights).",
        f"- **We found no small one.** The smallest single model with a score on these tests is a [download of {small} MB](https://huggingface.co/{m}). Version 2 is meant to run in a web page.",
        f"- **Most mistakes are small.** Punctuation is {100 * c['only punctuation'] / N['with']:.0f}% of the corrections that the development set asks for, and hamza {100 * c['hamza'] / N['with']:.0f}%. The endings of case and number are {100 * sum(v for k, v in c.items() if k.startswith(('the accusative', 'ending of'))) / N['with']:.0f}%, so a high score says little about grammar."])


def wrong():
    ar = lambda s: f'<span dir="rtl" lang="ar">{s}</span>'      # or a full stop would stand at the wrong end
    c = KEY['with']; share = lambda n: f"{100 * n / N['with']:.1f}%"; rest = N['with'] - sum(c[k] for *_, k in WRONG)
    return table(['What is wrong', '>As typed', '>Corrected', '>Share'], [[w, ar(a), ar(b), share(c[k])] for w, a, b, k in WRONG] + [['the rest', '', '', share(rest)]]) + f"""

The shares are of all corrections in the official answer key: {N['with']:,} in the {T['qalb14-dev']['what'].split()[0]} readers' comments of QALB-2014's development set. The examples are ours."""


def tables():
    return {'beat': beat(), 'test': test(), 'dev': dev(), 'key': key(), 'models': models(), 'facts': facts(), 'chart': chart(), 'short': short(), 'wrong': wrong()}


def sources():
    """every figure, size and licence, compared with where it comes from; returns what is different"""
    def get(url):
        for wait in (3, 10, None):
            try: return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python', 'Accept': '*/*'}), timeout=60).read().decode('utf-8')
            except Exception as e:
                if wait is None: raise RuntimeError(f'{url}: {e}')
                time.sleep(wait)
    def figure(f):
        v = {k: round(100 * float(x), 2) for k, x in re.findall(r'(\S+)\s*:\s*([\d.]+)', get(raw(f['file'])))}
        return None if [v.get(k) for k in ('Precision', 'Recall', 'F_0.5')] == [f['P'], f['R'], f['F0.5']] else f"{f['file']}: {v}, not {f['P']}, {f['R']}, {f['F0.5']}"
    def abstract(x):
        t = get(x['look']); gone = [h for h in x['holds'] if h not in t]
        return f"{x['look']} does not say {gone}" if gone else None
    def model(m):
        x = json.loads(get(f'https://huggingface.co/api/models/{m}?blobs=true')); want = D['models'][m]
        got = {'MB': round(next(b['size'] for b in x['siblings'] if b['rfilename'] == want['file']) / 1e6), 'licence': next((t[8:] for t in x['tags'] if t.startswith('license:')), 'none stated')}
        return None if got['MB'] == want['MB'] and got['licence'].lower() == want['licence'].lower() else f'{m}: {got}'
    def link_(p): return None if get(p['url']) else p['url']
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(figure, f) for f in F if 'file' in f] + [pool.submit(model, m) for m in D['models']] + [pool.submit(link_, p) for p in D['papers'].values()] + [pool.submit(abstract, x) for x in D['elsewhere'].values()]
        out = [j.exception() or j.result() for j in jobs]
    print(f"{sum('file' in f for f in F)} figures compared with the makers' files, {len(D['models'])} models and {len(D['elsewhere'])} abstracts with their pages, {len(D['papers'])} papers opened.")
    print('These stand only in a paper. Please look them up:')
    for f in F:
        if 'paper' in f: print(f"  {S[f['system']]['name']:12} {T[f['test']]['name']:32} {f.get('F0.5') or f['accuracy']:6}  {f['where']} of {D['papers'][f['paper']]['url']}")
    return [str(x) for x in out if x]


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    bad = []; want = tables(); files = {f'docs/readme/field-{mode}.svg': svg(mode) for mode in ('dark', 'light')}
    for page_, names in PAGES.items():
        new = (ROOT / page_).read_text('utf-8'); have = re.findall(r'<!-- table: (\w+) -->', new)
        if sorted(have) != sorted(names): bad.append(f'{page_} has the tables {sorted(have)}, not {sorted(names)}')
        for name in names: new = re.sub(rf'(<!-- table: {name} -->\n)(?:(?!<!-- ).)*(<!-- end -->)', lambda m: m[1] + want[name] + '\n' + m[2], new, flags=re.S)
        files[page_] = new
    for name, new in files.items():
        path = ROOT / name
        if path.exists() and path.read_text('utf-8') == new: continue
        if '--write' in sys.argv and not bad: path.write_text(new, 'utf-8', newline='\n'); print(name, 'written')
        else: bad.append(f'{name} is not what field.json gives; run check.py --write')
    for f in F:      # F0.5 must follow from precision and recall, or the page must say that it does not
        if 'P' in f and (abs(f05(f['P'], f['R']) - f['F0.5']) > (.02 if 'file' in f or f['paper'] == 'arbesc' else .11)) != f.get('as printed', False):
            bad.append(f"{f['system']}, {f['test']}: {f['P']} and {f['R']} give {f05(f['P'], f['R']):.2f}, the figure is {f['F0.5']}")
    if '--sources' in sys.argv: bad += sources()
    print('\n'.join(bad) or 'All good.'); sys.exit(bool(bad))
