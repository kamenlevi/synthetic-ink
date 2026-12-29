""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P, near3d as Z, test_word91 as T
pf, nf, d, sl, tmp = sys.argv[1:6]; nr = int(sys.argv[6]) if len(sys.argv) > 6 else 2000; Q, B = np.load(pf), np.load(nf); st = Q['set'].tolist(); g = np.random.default_rng(95); C = dict(XS=('0B', '1A', '1B'), RP=('0B', '1B')); pl = sorted(set(Q['comp'].tolist())); gi = np.array([pl.index(c) for c in Q['comp']])
def files(case, arm, a_ink, a_near):
    o, n = f'{tmp}/{case}_{arm}_old', f'{tmp}/{case}_{arm}_new'; os.makedirs(o, exist_ok=True); os.makedirs(n, exist_ok=True); e = g.normal(0, .03, len(pl))
    for c in C[arm]:
        mine = np.array([i for i, s in enumerate(st) if c in P.READS[s]]); nm = np.array([k for k, i in enumerate(B['base']) if c in P.READS[st[i]]])
        for s in range(1, 5):
            m = f'T3__{arm}__{c}__s{s}'; me = lambda p: json.dumps(dict(run=m, weights=m, pairs=p, scorer=P.A.md5f(P.__file__), dry=True)); X = g.normal(0, .05, (5, len(mine))); X[Z.ink] += a_ink + e[gi[mine]]; np.savez(f'{o}/PROOF__{m}.npz', X=X, letter=mine, b=Q['rows'][mine, 1], comp=Q['comp'][mine], set=Q['set'][mine], same=np.ones(len(mine), bool), meta=me(str(B['pairs']))); Y = g.normal(0, .05, (1, len(nm))) + a_near + (e[gi[B['base'][nm]]] if a_near else 0); np.savez(f'{n}/PROOF__{m}.npz', X=Y, letter=nm, b=B['rows'][nm, 1], comp=B['comp'][nm], set=B['set'][nm], same=np.ones(len(nm), bool), meta=me(P.A.md5f(nf)))
    return o, n
W = {}
for case, i, q in (('ink', .05, 0), ('papyrus', .05, .05), ('blind', 0, 0)): print(f'\n=== made-up case: {case}'); Z.read(nf, *files(case, 'XS', i, q), *files(case, 'RP', i, q), f'{tmp}/{case}.json'); W[case] = json.load(open(f'{tmp}/{case}.json'))['word']
assert W['ink'].startswith('THE LETTER') and W['papyrus'].startswith('PAPYRUS') and W['blind'].startswith("CAN'T"); S = T.measured(d, sl); sn = B['set'].tolist(); g2 = np.array([pl.index(c) for c in B['comp']]); n = {c: np.bincount(g2[[c in P.READS[s] for s in sn]], minlength=len(pl)).astype(float) for c in C['XS']}; N = np.max(list(n.values()), 0); k = N > 0; N = N[k][:, None]; n = {c: v[k] for c, v in n.items()}; K = int(k.sum()); print()
for mu in (0., .024, .048):
    h = 0
    for _ in range(nr): a = g.normal(0, S['place'], K) + g.normal(0, S['letter'], K) / np.sqrt(N[:, 0]); D = {c: np.where(m > 0, mu + a + g.normal(0, S['rest'], (4, K)) / np.sqrt(np.maximum(m, 1)) + g.normal(0, max(S['seed'], .005), (4, 1)), np.nan)[:, :, None] for c, m in n.items()}; z = P.est(N, D, nb=1000); h += z[0] - z[1] > 0
    print(f'true INK BEYOND ITS PAPYRUS {mu:+.3f}: shown in {h / nr:.1%} of {nr}', flush=True)
print('ALL OK')
