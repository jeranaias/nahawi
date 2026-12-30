# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Write the tables of SCOREBOARD.md, and check them against their sources.

  python benchmark/field/check.py             ends with an error if a table is not what field.json gives
  python benchmark/field/check.py --sources   also fetches the makers' own score files (numbers only, at fixed commits) and
                                              the pages of the models, and compares every figure, size and licence with them
  python benchmark/field/check.py --write     writes the tables

field.json holds every figure with the file or the table of the paper that it comes from, and our own counts, which
recount.py makes. The tables stand between <!-- table: NAME --> and <!-- end --> in SCOREBOARD.md.
Needs Python 3.10; --sources needs the network.
"""
import json, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent; PAGE = HERE.parent.parent / 'SCOREBOARD.md'
D = json.loads((HERE / 'field.json').read_text('utf-8')); S, T, F, RE = D['systems'], D['tests'], D['figures'], D['recount']['systems']
KEY = D['recount']['key']; N = {w: sum(k.values()) for w, k in KEY.items()}

raw = lambda name: '{}/{}/{}'.format(D['repos'][name.split('/')[0]]['url'].replace('github.com', 'raw.githubusercontent.com'), D['repos'][name.split('/')[0]]['commit'], urllib.parse.quote(name.split('/', 1)[1]))
page = lambda name: '{}/blob/{}/{}'.format(D['repos'][name.split('/')[0]]['url'], D['repos'][name.split('/')[0]]['commit'], urllib.parse.quote(name.split('/', 1)[1]))
source = lambda f: page(f['file']) if 'file' in f else D['papers'][f['paper']]['url']
show = lambda x: str(Decimal(str(x)).quantize(Decimal('0.1'), ROUND_HALF_UP))      # 65.55 is 65.6, as on paper
link = lambda f: f"[{show(f['F0.5'])}]({source(f)})"
paper = lambda s: f"[{S[s]['name']}]({D['papers'][S[s]['paper']]['url']})"
f05 = lambda p, r: 125 * p * r / (25 * p + 100 * r)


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
    return table(['Test', 'What it is', 'With punctuation (official)', 'Without punctuation'], rows + [[f"**{T['nahw']['name']}**", T['nahw']['what'], f"**[{show(f['accuracy'])}%]({source(f)})** of the mistakes corrected, {S[f['system']]['name']}", '']])


def test():
    out = []
    for s in S:
        a, b = find(s, 'qalb14-test', 1), find(s, 'qalb14-test', 0)
        if a: out.append((-a['F0.5'], [paper(s), S[s]['what'], S[s]['weights'] or 'not stated', show(a['P']), show(a['R']), f'**{link(a)}**', link(b) if b else '']))
    return table(['System', 'How it works', 'Weights', '>Precision', '>Recall', '>**F0.5**', '>F0.5 without punctuation'], [r for _, r in sorted(out, key=lambda x: x[0])])


def dev():
    out = []
    for s, r in RE.items():
        a, b = r['with'], r['without']; m = find(s, 'qalb14-dev', 0)
        out.append((-b['F0.5'], [S[s]['name'], S[s]['weights'] or 'not stated', show(b['P']), show(b['R']), f"**{show(b['F0.5'])}**", ' to '.join(map(show, b['range'])),
                                link(m) if m else '', show(a['F0.5']), link(find(s, 'qalb14-dev', 1)) if find(s, 'qalb14-dev', 1) else '']))
    return table(['System', 'Weights', '>Precision', '>Recall', '>**F0.5**', '95% range', '>The makers say', '>F0.5 with punctuation', '>The makers say'], [r for _, r in sorted(out, key=lambda x: x[0])])


def key():
    share = lambda w, k: f"{KEY[w].get(k, 0):,} ({100 * KEY[w].get(k, 0) / N[w]:.1f}%)" if KEY[w].get(k) else ''
    return table(['What is wrong', '>With punctuation', '>Without'], [[k, share('with', k), share('without', k)] for k in KEY['with']] + [['**all**', *(f'**{N[w]:,}**' for w in ('with', 'without'))]])


def models():
    who = {m: [S[s]['name'] for s in S if m in S[s].get('models', [])] for m in D['models']}
    return table(['Model', 'What it is', '>MB', 'Licence'], [[f'[{m}](https://huggingface.co/{m})', x.get('what') or ' and '.join(who[m]), f"{x['MB']:,}", x['licence']] for m, x in D['models'].items()])


def facts():
    c = KEY['without']; pc = lambda k: f'{100 * c[k] / N["without"]:.0f}%'; ceiling = f05(100, 100 * (N['with'] - KEY['with']['only punctuation']) / N['with'])
    gap = [abs(r[w]['F0.5'] - find(s, 'qalb14-dev', p)['F0.5']) for s, r in RE.items() for w, p in (('with', 1), ('without', 0)) if find(s, 'qalb14-dev', p)]
    v, one = RE['vote-4']['without'], RE['sweet-nopnx']['without']
    return '\n'.join([
        f"- **Punctuation is {100 * KEY['with']['only punctuation'] / N['with']:.0f}% of the official key.** A system that corrects everything else and leaves commas and full stops alone cannot pass {ceiling:.1f}.",
        f"- **The rest is mostly spelling.** Hamza alone is {pc('hamza')} of it, one other letter {pc('one other letter')}, a space {pc('a space, put in or taken out')}, ta marbuta or alif maqsura {pc('ta marbuta or alif maqsura at the end of a word')}. The endings of case and number are {100 * c['case or number ending (-un, -in, -an)'] / N['without']:.1f}%. A high score here does not show that a system knows grammar.",
        f"- **Precision counts more than recall.** The 4-Ensemble finds {v['R']:.0f}% of the mistakes and the best single tagger {one['R']:.0f}%, but {v['P']:.0f}% of the 4-Ensemble's changes are right, against {one['P']:.0f}%, and so it leads by {v['F0.5'] - one['F0.5']:.1f}.",
        f"- **Our counts and the makers' differ by up to {max(gap):.1f}.** Their program gives a comment 30 seconds and then counts it as if nothing had been corrected. Ours waits. With their limit, ours gives all {len(gap)} of their figures exactly.",
    ])


def tables():
    return {'beat': beat(), 'test': test(), 'dev': dev(), 'key': key(), 'models': models(), 'facts': facts()}


def sources():
    """every figure, size and licence, compared with where it comes from; returns what is different"""
    def get(url): return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python'}), timeout=60).read().decode('utf-8')
    def figure(f):
        v = [round(100 * float(x), 2) for x in re.findall(r':\s*([\d.]+)', get(raw(f['file'])))]
        return None if [v[0], v[1], v[3]] == [f['P'], f['R'], f['F0.5']] else f"{f['file']}: {v}, not {f['P']}, {f['R']}, {f['F0.5']}"
    def model(m):
        x = json.loads(get(f'https://huggingface.co/api/models/{m}?blobs=true')); want = D['models'][m]
        got = {'MB': round(next(b['size'] for b in x['siblings'] if b['rfilename'] == want['file']) / 1e6), 'licence': next((t[8:] for t in x['tags'] if t.startswith('license:')), 'none stated')}
        return None if got['MB'] == want['MB'] and got['licence'].lower() == want['licence'].lower() else f'{m}: {got}'
    def link_(p): return None if get(p['url']) else p['url']
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(figure, f) for f in F if 'file' in f] + [pool.submit(model, m) for m in D['models']] + [pool.submit(link_, p) for p in D['papers'].values()]
        out = [j.exception() or j.result() for j in jobs]
    print(f"{sum('file' in f for f in F)} figures compared with the makers' files, {len(D['models'])} models with their pages, {len(D['papers'])} papers opened; "
          f"{sum('paper' in f for f in F)} figures come from the papers' tables and are for a reader to check")
    return [str(x) for x in out if x]


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    old = new = PAGE.read_text('utf-8'); bad = []; want = tables(); have = re.findall(r'<!-- table: (\w+) -->', old)
    if sorted(have) != sorted(want): bad.append(f'SCOREBOARD.md has the tables {sorted(have)}, not {sorted(want)}')
    for name, t in want.items(): new = re.sub(rf'(<!-- table: {name} -->\n)(?:(?!<!-- ).)*(<!-- end -->)', lambda m: m[1] + t + '\n' + m[2], new, flags=re.S)
    if new != old:
        if '--write' in sys.argv and not bad: PAGE.write_text(new, 'utf-8', newline='\n'); print('SCOREBOARD.md written')
        else: bad.append('SCOREBOARD.md is not what field.json gives; run check.py --write')
    if '--sources' in sys.argv: bad += sources()
    print('\n'.join(bad) or 'All good.'); sys.exit(bool(bad))
