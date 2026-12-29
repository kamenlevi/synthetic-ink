"""
step1 = R, R25, S, N at 5,120 (48 runs): conditions 1 and 2, and whether step 2 may run. full = plus S, N at 320 and 1,280 (96 runs): conditions 1-3.
One main test: the three bins mixed .45 / .35 / .20; single bins are report-only. Score = the scorer's per-letter AUC minus measured chance. Bounds one-sided 95 %, 4,000 bootstraps over surface components (all cells together) and over the 3 seeds: analyze.py efe72f1f's Read / level / ci, unchanged;
tab and counts are replaced by component versions exactly as in proxy_clean.py a07e8b4a. The bootstrap is PAIRED: every draw takes the same components and the same seeds in all arms and doses (analyze.py draws seeds per dose; here one draw serves all). All three conditions must hold; no multiplicity correction.
S - R means: replacing half of the real batch with synthetic ink, at equal steps. Nothing is read unless the gates of gate3.py hold (START_DIR = the kit: go file, verdict, family, recipe); records of any other recipe are refused.
Refused: a missing or extra record, a leftover .tmp file, records of different code, split, filing, items or painter, a dry record."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate3 as G, a3data as A; cg5, px, a2, run = A.frozen(); import analyze as an
SEEDS = (1, 2, 3); TOP = A.DOSES[-1]; ALL = (0, 1, 2); VERDICTS = {}
def load(d, SPf, doses, V, dry=False):
    f = sorted(os.listdir(d)); assert not [x for x in f if '.tmp' in x], 'REFUSED: leftover temporary files'; SP = json.load(open(SPf)); m5 = A.md5f(SPf); want = {(a, c, 0, s) for a in ('R', 'R25') for c in A.CELLS for s in SEEDS} | {(a, c, n, s) for a in 'SN' for c in A.CELLS for n in doses for s in SEEDS}; R = {}; M = []
    for x in f:
        if not x.endswith('.npz'): continue
        z = np.load(f'{d}/{x}'); m = json.loads(str(z['meta'])); k = m['arm'], m['cell'], m['amount'], m['seed']; assert x == f'{k[0]}__{k[1]}__n{k[2]}__s{k[3]}.npz', x
        if k[2] in set(A.DOSES) - set(doses): continue
        assert k not in R; R[k] = {q: z[q] for q in z.files if q != 'meta'}; M.append(m)
    assert set(R) == want, f'REFUSED: incomplete or extra records: missing {sorted(want - set(R))[:4]}, extra {sorted(set(R) - want)[:4]}'; one = lambda q, w: len({json.dumps(v, sort_keys=True) for v in q}) == 1 or sys.exit(f'REFUSED: records differ in {w}')
    assert m5 == V['split_md5'], 'REFUSED: not the split named in A3_START.json'; assert all(m['recipe'] == V['recipe'] for m in M), 'REFUSED: records made under another recipe'; assert all(m['start'] == V['md5'] and m['family'] == V['family'] and m['tags'] == V['tags'] for m in M), 'REFUSED: records made under another start file, family or tags'; assert all(m['painter'] == V['ckpt'][1 - int(m['cell'][0])] for m in M if m['arm'] in 'SN'), 'REFUSED: painter is not the model named in the verdict file'
    one([m['code'] for m in M], 'code'); one([m['steps'] for m in M], 'steps'); assert all(m['split'] == m5 for m in M), 'REFUSED: another split'; assert dry or not any(m['dry'] for m in M), 'REFUSED: smoke records'; here = {n: A.md5f(f'{os.path.dirname(os.path.abspath(__file__))}/{n}') for n in ('a3data.py', 'gate3.py', 'items3.py', 'paint3.py', 'train3.py')}; assert dry or all(M[0]['code'][n] == h for n, h in here.items()), 'REFUSED: the code here is not the code that ran'
    for c in A.CELLS: one([m['items'] for m in M if m['cell'] == c and m['arm'] in 'SN'], f'items of cell {c}'); W = {tuple(map(str, R[k]['wins'])) for k in R if k[1] == c}; assert len(W) == 1 and set(next(iter(W))) <= set(SP['cells'][c]['test']), f'REFUSED: cell {c}: other test windows'
    for c in A.CELLS:
        for n in doses: one([m['paint']['files'] and m['paint']['files']['LAB'] for m in M if m['cell'] == c and m['arm'] in 'SN' and m['amount'] == n], f'labels of S and N, {c}')
    for f_ in '01': one([m['painter'] for m in M if m['cell'][0] == f_ and m['arm'] in 'SN'], f'painter of fold {f_}')
    return SP, R, M
def patch(comp):
    """component tables, as proxy_clean.patch (nothing is dropped: the cells are clean)"""
    ids = {g: i for i, g in enumerate(sorted(set(comp.values())))}; K = len(ids); used = set()
    def tab(R, arm, n, s, cells, what):
        M = np.zeros((K, 3)); N = np.zeros((K, 3))
        for c in cells: r = R[arm, c, n, s]; gw = np.array([ids[comp[str(x)]] for x in r['wins']]); gi = gw[r['u_win']]; b = (r['u_tmed'] >= px.CUTS[0]).astype(int) + (r['u_tmed'] >= px.CUTS[1]); np.add.at(M, (gi, b), r[what]); np.add.at(N, (gi, b), 1)
        used.update(np.flatnonzero(N.sum(1)).tolist()); return M / np.maximum(N, 1), N
    def counts(P_, cells, B=an.NB): g = np.array(sorted(used)); rng = np.random.default_rng(5); C = np.zeros((B + 1, K)); C[0, g] = 1; np.add.at(C, (np.arange(1, B + 1)[:, None], g[rng.integers(0, len(g), (B, len(g)))]), 1); return C
    an.tab, an.counts = tab, counts; return used, tab
def read(step, d, SPf, vf, dry=False, out=print):
    doses = A.DOSES if step == 'full' else (TOP,); V = G.start(vf, dry); SP, R, M = load(d, SPf, doses, V, dry); used, tab = patch(SP['comp']); [tab(R, *k[:1], k[2], k[3], [k[1]], 'u_auc') for k in R]; E = an.Read(dict(cells=dict.fromkeys(A.CELLS)), R); E.ix = dict.fromkeys(E.A, E.ix[E.A[0]]); g = lambda a, n, b=ALL: E.gain(a, n, b); ci = E.ci; fm = an.fm
    x = np.log2(A.DOSES) - np.mean(np.log2(A.DOSES)); slope = lambda b=ALL: sum(w * g('S', n, b) for w, n in zip(x, A.DOSES)) / (x ** 2).sum(); nl = {px.BINS[b]: int(sum(((r['u_tmed'] >= px.CUTS[0]).astype(int) + (r['u_tmed'] >= px.CUTS[1]) == b).sum() for k, r in R.items() if k[0] == 'R' and k[3] == 1)) for b in ALL}
    out(f"A3 {step}, family {V['family']}, recipe {V['recipe']}, filed {V['test rules']}, go: {V['go']}: {len(R)} runs, {len(used)} surface components, letters {nl}; GPUs {sorted({m['device'] for m in M})}; painter w { {f: next(m['w'] for m in M if m['cell'][0] == f and m['arm'] == 'S') for f in '01'} }."); tags = lambda: [out(f'   TAG: {t}') for t in (*V['tags'], *(f'verdict: {x}' for x in V['lines']))]; tags()
    def arms(b):
        for a, n in [('R', 0), ('R25', 0)] + [(a, n) for a in 'SN' for n in doses]: out(f"   {a}{f' {n}' if n else ''}: AUC {E(a, 'u_auc', n, b)[E.k]:.3f}, measured chance {E(a, 'u_auc0', n, b)[E.k]:.3f}, over chance {fm(ci(g(a, n, b)))}")
    T = {}
    for nm, b in [('MAIN TEST, bins mixed .45 / .35 / .20', ALL)] + [(f'report only: {px.BINS[b]}', (b,)) for b in ALL]:
        out(f'== {nm}'); arms(b); q = dict(SN=ci(g('S', TOP, b) - g('N', TOP, b)), SR=ci(g('S', TOP, b) - g('R', 0, b)), NR=ci(g('N', TOP, b) - g('R', 0, b)), RR=ci(g('R', 0, b) - g('R25', 0, b)), **(dict(SL=ci(slope(b))) if step == 'full' else {}))
        for k, t in (('SN', '1. S - N at 5,120'), ('SR', f'2. S - R at 5,120 ({G.SR})'), ('SL', '3. S per doubling of the dose'), ('RR', 'R - R25 (does more REAL ink help this reader?)'), ('NR', 'N - R (does the null harm it?)')):
            if k in q: out(f"   {t}: {fm(q[k])}, lower bound {q[k]['lb']:+.3f}" + (f" {'> 0: MET' if q[k]['lb'] > 0 else '> 0: NOT MET'} | a true gain of {an.need(q[k]):.3f} would be seen with 80 % power" if k in ('SN', 'SR', 'SL') and b == ALL else ''))
        if b == ALL: T = q
    c1, c2 = bool(T['SN']['lb'] > 0), bool(T['SR']['lb'] > 0); c3 = bool(T['SL']['lb'] > 0) if step == 'full' else None; sens = bool(T['RR']['lb'] > 0)
    if c1 and c2 and c3: v = f'SYNTHETIC INK HELPS: it beats the null, {G.SR}, beats the all-real batch, and a larger dose helps more'
    elif c1 and c2: v = f'conditions 1 and 2 hold ({G.SR}, helps at this dose): step 2 (doses 320 and 1,280) may run' if step == 'step1' else f'helps at this dose; growth not shown ({G.SR})'
    elif c1: v = 'the null harms; no benefit shown' + ('' if T['NR']['ub'] < 0 else ' (the harm itself is not proven: N - R upper bound >= 0)')
    else: v = 'no benefit shown: the ink does not beat the null' + (f'; {G.SR}, does beat the all-real batch, but the null does as well or nearly, so repainting or variety may help, not the ink' if c2 else '')
    out(f'VERDICT: {v}.')
    if not (c1 and c2): out('   ' + ('This reader gains from more real ink (R - R25 lower bound > 0), so it could have shown a gain: the synthetic ink did not deliver.' if sens else 'This reader does not measurably gain from more REAL ink either (R - R25 lower bound <= 0): the instrument is insensitive and the result says nothing about the ink.') + " A fail means 'no gain of the size named above', not 'no gain'.")
    tags(); return dict(c1=c1, c2=c2, c3=c3, sensitive=sens, verdict=v, T=T)
if __name__ == '__main__':
    a = sys.argv; assert len(a) == 5 and a[1] in ('step1', 'full'), __doc__; read(*a[1:5])
