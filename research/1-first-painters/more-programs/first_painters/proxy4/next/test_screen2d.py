""""""
import sys, os, json, subprocess, io, zipfile, re, shutil; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); D = sys.argv[1]; PK = f'{D}/pack'; k_ = [0]; c = '0A'
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
SP = json.load(open(f'{D}/SPLIT3.json')); J = json.load(open(f'{PK}/MANIFEST_V5.json')); st = json.load(open(f'{PK}/STORES.json'))
if not os.path.exists(f'{PK}/sv_i0.npy'):                                        # three made-up scoring windows: turned copies of made-up windows, as 'inner'
    W = [q for q in J['windows'] if q['part'] == 'train'][4:7]; g = lambda n, f: np.stack([f(np.load(f'{PK}/{n}_0.npy')[st['stores'][q['win']][1]]) for q in W]); np.save(f'{PK}/sv_i0.npy', g('sv', lambda a: a[:, ::-1].copy())); np.save(f'{PK}/t_i0.npy', g('t', lambda a: a[::-1].copy())); np.save(f'{PK}/pap_i0.npy', g('pap', lambda a: a.copy()))
    for i, q in enumerate(W): J['windows'].append(q | dict(win=f'inner{i}', part='inner', comp=f'i{i}', mask=[])); st['stores'][f'inner{i}'] = ['i0', i]
    json.dump(J, open(f'{PK}/MANIFEST_V5.json', 'w')); json.dump(st, open(f'{PK}/STORES.json', 'w'))
json.dump(dict(windows={f'inner{i}': dict(fold=0, comp=f'i{i}', sample='FAKE') for i in range(3)}), open(f'{D}/SEL.json', 'w')); ID = f'{D}/inkroot/ink_{c}'
if not os.path.exists(ID): shutil.copytree(f'{D}/ink', ID)
Da = A.Data(PK, 0); ok("training windows unchanged by the scoring windows", len(Da.names) == 8 and not any(n.startswith('inner') for n in Da.names)); TU = A.units(px, Da, Da.names); tr = SP['cells'][c]['train']; W = list(tr); src = S.sources(Da, ID, c, tr); K = M.Ink(ID, c, PK, Da, A.md5f(f'{D}/SPLIT3.json'), True)
ok('sources = exactly the windows the outlines came from', set(src) == {Da.names[i] for i in K.I[:, 3]} and set(src) <= set(tr))
class V(a2.Pool):                                                                # records which window every crop comes from
    pass
def bt(arm, n=3):
    if S.ARMS[arm] is None: p = M.pool_of(a2, px, Da, TU, W, arm, 77, K)
    else: p = S.restrict(a2.Pool(Da, TU, W), W, src[:max(1, round(len(src) * S.ARMS[arm] / 100))])
    g = np.random.default_rng([77, 4242]); return p, [p.batch(g) for _ in range(n)]
B = {a: bt(a) for a in S.ARMS}; eq = lambda a, b, sl: all(np.array_equal(x[q][sl], y[q][sl]) for x, y in zip(B[a][1], B[b][1]) for q in (0, 1)); ok('blank crops equal in all five arms', all(eq(a, 'RP', slice(8, 16)) for a in S.ARMS)); ok('ink crops differ between RP, SO and NO', not eq('RP', 'SO', slice(0, 8)) and not eq('SO', 'NO', slice(0, 8))); ok('16 crops a step in every arm', all(x[0].shape[0] == 16 for a in B for x in B[a][1]))
for a, pct in (('RP', 100), ('RP25', 25), ('RP6', 6.25)): keep = set(src[:max(1, round(len(src) * pct / 100))]); ok(f'{a}: real ink only from its {len(keep)} windows', {W[q[0]] for L in B[a][0].ink for q in L} <= keep)
one = src[:1]; p = S.restrict(a2.Pool(Da, TU, W), W, one); ok('restrict keeps nothing else', {W[q[0]] for L in p.ink for q in L} == set(one))
try: S.restrict(a2.Pool(Da, TU, W), W, []); x = False
except AssertionError as e: x = 'strength class' in str(e)
ok('refused: an arm with an empty strength class', x)
def sh(*x): q = subprocess.run([sys.executable, '-B', f'{H}/screen2d.py', 'run', PK, f'{D}/SPLIT3.json', f'{D}/SEL.json', f'{D}/inkroot', *map(str, x)], capture_output=True, text=True); return q.returncode, q.stdout + q.stderr
o = f'{D}/o_{os.getpid()}'; rc, t = sh(o, ','.join(f'{a}:{c}:1' for a in S.ARMS), '--steps', 2, '--dry'); print(t[-1500:] if rc else ''); ok('all five arms train and score on made-up data', rc == 0 and t.count('sealed, md5') == 5); ok('nothing printed but names, times, md5s', not [l for l in t.splitlines() if l and not re.match(r'RUN T2D__\w+: train \d+ s, scoring \d+ s, sealed, md5 [0-9a-f]{32}$|\s|.*[Ww]arn', l)])
R = {a: np.load(io.BytesIO(zipfile.ZipFile(f'{o}/T2D__{a}__{c}__s1.zip').read(f'T2D__{a}__{c}__s1.npz')), allow_pickle=False) for a in S.ARMS}; m = {a: json.loads(str(r['meta'])) for a, r in R.items()}
ok('every arm scored on the three scoring windows and nothing else', all(set(map(str, r['wins'])) <= {'inner0', 'inner1', 'inner2'} for r in R.values())); ok('records: real letters for real arms, painted components for painted arms', all((m[a]['real_letters'] is None) == (S.ARMS[a] is None) and (m[a]['painted_components'] is None) == (S.ARMS[a] is not None) for a in m) and m['RP']['real_windows'] == m['RP']['source_windows'] == len(src))
ok('no seed number in two cells; 5 seeds a cell', len({s for q in S.SEEDS.values() for s in q}) == sum(map(len, S.SEEDS.values())) == 10); ok("refused: the other cell's seed in a real run", sh(o, 'RP:0B:41', '--steps', 19200)[0] != 0); ok('every random start differs between runs of different cells or seeds', len({M.ts(c_, s) for c_, q in S.SEEDS.items() for s in q}) == 10); ok('refused: unknown arm', sh(o, 'R:0A:1', '--steps', 2, '--dry')[0] != 0); ok('refused: a real run on another list, length or seed', sh(o, 'RP:0B:31', '--steps', 19200)[0] != 0 and sh(o, 'RP:0B:31', '--steps', 100)[0] != 0); ok('refused: the GPU without a grant', sh(o, 'RP:0A:2', '--steps', 2, '--dry', '--device', 'mps')[0] != 0); rc, t = sh(o, f'SO:{c}:1', '--steps', 2, '--dry'); ok('a finished run is not repeated', rc == 0 and 'done already' in t and 'RUN' not in t); print('ALL', k_[0], 'TESTS PASSED | screen2d', A.md5f(f'{H}/screen2d.py'))
