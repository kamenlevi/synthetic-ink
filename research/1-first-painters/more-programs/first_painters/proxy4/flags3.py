"""

Score: per-letter AUC minus measured chance, bins mixed .45 / .35 / .20, 4,000 paired bootstraps over surface components and seeds, one-sided 95 % (analyze.py efe72f1f with read3a.py's component tables). MDE = 2.49 x standard error.
3c: network S only if its level is above the 3D-stem reader's by MORE than max(.05, MDE of that difference) AND its R - R25 is not lower (point values); everything else, ties included: the 3D stem. 3d: level lower bound > .05 AND R - R25 lower bound > 0. Per fold: trained on that fold's half, scored on that fold's own windows; both halves and all 33 windows pooled."""
import io, json, os, sys, zipfile; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, real3; cg5, px, a2, run = A.frozen(); import analyze as an, read3a
ALL = (0, 1, 2); USE = .05
def load(d, step, nets, J, dry):
    cells, seeds = real3.STEPS3[step]; want = {(n, a, c, s) for n in nets for a in ('R', 'R25') for c in cells for s in seeds}; R = {}; M = []; assert not [f for f in os.listdir(d) if f.endswith('.tmp')], 'REFUSED: unfinished files'
    for f in sorted(x for x in os.listdir(d) if x.startswith(f'{step}__') and x.endswith('.zip')):
        with zipfile.ZipFile(f'{d}/{f}') as z: r = np.load(io.BytesIO(z.read(f[:-4] + '.npz')))
        m = json.loads(str(r['meta'])); k = (m['net'], m['arm'], m['cell'], m['seed']); assert f == f"{step}__{k[0]}__{k[1]}__{k[2]}__s{k[3]}.zip" and m['step'] == step, 'REFUSED: name'; R[k] = {q: r[q] for q in r.files if q != 'meta'}; M.append(m)
    assert set(R) == want, f'REFUSED: missing {len(want - set(R))}, extra {len(set(R) - want)} runs'
    for q in ('code', 'steps', 'sel', 'split'): assert len({json.dumps(m[q], sort_keys=True) for m in M}) == 1, f'REFUSED: runs differ in {q}'
    assert M[0]['sel'] == real3.SEL_MD5 and (dry or not any(m['dry'] for m in M)) and M[0]['code'] == real3.code(), 'REFUSED: smoke runs, or not the filed code'; assert dry or len({tuple(map(str, r['wins'])) for r in R.values()}) == 1, 'REFUSED: other windows'; return R, M
def reader(R, J, cells, fold=None):
    Q = {}
    for (n, a, c, s), r in R.items():
        if c not in cells: continue
        if fold is not None: ok = np.array([J['windows'][str(w)]['fold'] == fold for w in r['wins']])[r['u_win']]; r = {k: (v[ok] if k.startswith('u_') else v) for k, v in r.items()}
        Q[f'{n}_{a}', c, 0, s] = r
    read3a.patch({w: q['comp'] for w, q in J['windows'].items()}); [an.tab(Q, *k[:1], k[2], k[3], [k[1]], 'u_auc') for k in Q]; return an.Read(dict(cells=dict.fromkeys(cells)), Q)
def bake(E, w):
    g = lambda n, a: E.gain(f'{n}_{a}', 0, ALL); h = 'H' + w; d = E.ci(g(w, 'R') - g(h, 'R')); se = E.ci((g(w, 'R') - g(w, 'R25')) - (g(h, 'R') - g(h, 'R25'))); m = max(USE, 2.49 * d['se']); a, b = d['v'] > m, se['v'] >= 0; return dict(pick=w if a and b else h, margin=round(m, 3), margin_is='MDE of the difference' if m > USE else '.05', decided_by='network S is above the margin and not less sensitive' if a and b else 'network S is above the margin but less sensitive' if a else 'network S is not above the margin')
# the judge the test rulesa64e7: thresholds on the POINT ESTIMATE, set by made-up broken (0) and ideal (.05) readers at 3d's own size (oc3d.py, data/night/OC3D.json) before any 3d read
OC_MD5, C_LEVEL, C_MORE = '604b957c509fbe38c82ffcd326d7ab0a', .025, .020; RO = 'REPORT-ONLY: uninformative (underpowered)'
def check(E, n, gate=True):
    """gate: the pooled bars decide. Per fold both bars are report-only: only their resolution is printed, never a pass or a fail"""
    g = lambda a: E.gain(f'{n}_{a}', 0, ALL); l, s = E.ci(g('R')), E.ci(g('R') - g('R25')); res = dict(se_level=round(l['se'], 3), mde_level=round(2.49 * l['se'], 3), se_more=round(s['se'], 3), mde_more=round(2.49 * s['se'], 3))
    if not gate: return dict(reads_real_ink=RO, uses_more_ink=RO) | res | dict(flag=RO)
    o = dict(reads_real_ink='PASS' if l['v'] > C_LEVEL else 'FAIL', uses_more_ink='PASS' if s['v'] > C_MORE else 'FAIL'); return o | res | dict(flag='PASS' if o['reads_real_ink'] == o['uses_more_ink'] == 'PASS' else 'FAIL')
def main(step, d, slf, net, dry=False):
    J = real3.sel(slf) if not dry else json.load(open(slf)); cells = real3.STEPS3[step][0]
    if step == 'c': R, M = load(d, 'c', (net, 'H' + net), J, dry); o = bake(reader(R, J, cells), net); print('3c BAKE-OFF:', o)
    else:
        R, M = load(d, step, (net,), J, dry); o = dict(pooled=check(reader(R, J, cells), net), fold0=check(reader(R, J, cells[:1], 0), net, False), fold1=check(reader(R, J, cells[1:], 1), net, False)); print('3d INSTRUMENT CHECK', net); [print(f'  {k}:', v) for k, v in o.items()]
    json.dump(dict(step=step, result=o, bars=None if step == 'c' else dict(level=C_LEVEL, more=C_MORE, statistic='point estimate', oc=OC_MD5), runs=len(R), steps=M[0]['steps'], devices=sorted({m['device'] for m in M}), code=dict(flags3=A.md5f(os.path.abspath(__file__)), **M[0]['code']), sealed={f: A.md5f(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.startswith(f'{step}__')}), open(f'{d}/FLAGS_{step}.json', 'w'), indent=1); return o
if __name__ == '__main__': main(*sys.argv[1:5])
