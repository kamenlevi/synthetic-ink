"""(b2), the judge the test rules: fine-tune set for model 1 and its held-out shape check, with the overlap asserts. GEOMETRY and letter counts only: opens no CT, label or map. Trains nothing.
Fine-tune set = model 1's own 0139 training windows + fold 0's inner 0139 windows that aren't held out. Held-out: fold 0's inner 0139 windows, by components of surface (chained at any pair share >= 1 %, either direction, over the 15 + model 1's own windows); seeded order (20261231); the shortest prefix with >= 6 windows and >= MIN components holding mid + strong letters.
Assert < 1 % of surface, dense, against the UNION and for each target window against the whole set, both directions: fold 0's A3 cells (both halves), the held-out windows, V2's 136 windows + 60 blank windows, the 34 reserve windows, TEST A + B, 55 common TEST, 17 extra TEST, the 47 listed DEV windows (the test rules's definition, as in split3.py). Report-only: every grid window of the 10 DEV segments, listed or not. A window that breaks one is dropped and named.
"""
import sys, os, re, ast, json, hashlib, collections; S = 'LABS/first_painters/'; FG = 'LABS/TUNERS'; A8 = 'LABS/READERWORK/ds'; sys.path.insert(0, f'{FG}/code'); import numpy as np; from winleak import Leak
OUT, MIN = sys.argv[1], int(sys.argv[2]); m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); SC = 'PHerc0139'; L = Leak(SC); R2 = 'LABS/checks/work/out/reserve_1215/LIST_92d.txt'
pin = {f'{FG}/data/WINHITS_0139.npz': '8d119b5d', f'{FG}/code/winleak.py': '22296bac', f'{A8}/LIST_b0c.json': '1da6cdbc', R2: 'fed8f5a6', f'{A8}/armd/OPTIONB.json': 'acf12f4f', f'{S}/data/cgen5/pack/MANIFEST_V5.json': 'd5f67027', f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json': '58cb8e63', f'{S}/data/proxy4/grounds/full255/SPLIT3.json': '9a50c243', f'{S}/data/cgen51/FRESH51_V2.json': '668bbd9c'}; got = {p: m5(p) for p in pin}; assert all(got[p].startswith(v) for p, v in pin.items()), got
F = json.load(open(f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json')); I = F['window_info']; K = lambda w: (I[w]['seg'], I[w]['y0'], I[w]['x0']); ms = lambda w: I[w]['letters']['mid'] + I[w]['letters']['strong']; W = [w for w in json.load(open(f'{S}/data/cgen5/pack/MANIFEST_V5.json'))['windows'] if w['sample'] == SC]
own = sorted(w['win'] for w in W if w['fold'] == 1 and w['part'] == 'train'); inn = sorted(w['win'] for w in W if w['fold'] == 0 and w['part'] == 'inner'); assert len(inn) == 15, len(inn)
A3 = json.load(open(f'{S}/data/proxy4/grounds/full255/SPLIT3.json'))['cells']; assert len({w for c in A3.values() for k in ('train', 'test') for w in c[k]}) == 255; a3 = {k: sorted({w for c in A3.values() if c['fold'] == 0 for w in c[k] if I[w]['sample'] == SC}) for k in ('train', 'test')}; a3all = sorted(set(a3['train']) | set(a3['test'])); assert a3all and not set(a3all) & set(inn)
RES = {s for v in json.load(open(f'{A8}/LIST_b0c.json'))['reserved'].values() for s in v}; DEV = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{A8}/d1_fetch.py').read(), re.S).group(1))); assert len(RES) == 15 and len(DEV) == 10; V = json.load(open(f'{S}/data/cgen51/FRESH51_V2.json')); k3 = lambda w: (w['seg'], int(w['y0']), int(w['x0']))
TE = [(n[3:].rsplit('_W', 1)[0].split('_')[-1][:14], int(y), int(x)) for f in 'AB' for n, y, x in (q.split() for q in open(f'{A8}/TEST_WINDOWS_{f}.txt'))]; R34 = [(s, int(y), int(x)) for _, s, y, x in (q.split() for q in open(R2) if q.strip())]; assert len(R34) == 34; OB = [k3(w) for w in json.load(open(f'{A8}/armd/OPTIONB.json'))['rows']]
FJ = f'{FG}/data/proxy_win/MANIFEST.json'; FR = next((p for p in (a for a in sys.argv[3:])), None); FT = [k3(w) for w in json.load(open(FR))['windows'] if w['part'] == 'TEST']; assert m5(FR) == '04d3afa8790fbd696d191a317fb468b3'
T = {"A3 fold 0, both halves": [K(w) for w in a3all], "V2 (136 + 60 blank)": [k3(w) for k in ('windows', 'blank') for w in V[k] if w['sample'] == SC], '34 reserve windows': R34, 'TEST A + B': TE, '55 common TEST': FT, '17 extra TEST': OB, 'listed DEV windows': [(r['seg'], int(y), int(x)) for r in json.load(open('DISK/prizes_renders/READERWORK8/devdata/FETCH_DEV.json')) for y, x in r['wins']]}; DS = [t for t in L.id if t[0] in DEV]
sh = lambda w, t: float(np.nan_to_num(L.share(w, t))) if t else 0.
def near(w, t): t = [q for q in t if q in L.id]; return max([sh(w, t)] + [sh(q, [w]) for q in t]) if t else 0.
al = own + inn; assert all(K(w) in L.id and L.npt[L.id[K(w)]] > 0 for w in al); par = {w: w for w in al}
def root(w):
    while par[w] != w: w = par[w]
    return w
for i, u in enumerate(al):
    for v in al[i + 1:]:
        if max(sh(K(u), [K(v)]), sh(K(v), [K(u)])) >= .01: par[root(u)] = root(v)
comp = collections.defaultdict(list); [comp[root(w)].append(w) for w in al]; own_s = set(own); cand = sorted((sorted(v) for v in comp.values() if not set(v) & own_s)); tied = [w for v in comp.values() if set(v) & own_s for w in v if w not in own_s]
bad = {}
for w in al:
    v = {k: round(near(K(w), t), 5) for k, t in T.items()}
    if max(v.values()) >= .01 or K(w)[0] in RES | DEV: bad[w] = v
print('own windows', len(own), 'ms', sum(map(ms, own)), '| inner', len(inn), 'ms', sum(map(ms, inn)), '| inner components free of own windows', [(len(v), sum(map(ms, v))) for v in cand], '| inner tied to own windows', tied); print('windows >= 1 % against a target (dropped):', bad or 'none', '| REPORT-ONLY, >= 1 % against any window of a DEV segment, listed or not:', {w: round(v, 4) for w in al if (v := near(K(w), DS)) >= .01})
cand = [[w for w in v if w not in bad] for v in cand]; cand = [v for v in cand if v]; o = np.random.default_rng(20261231).permutation(len(cand)); held = []; nc = 0; used = []
for j in o:
    if len(held) >= 6 and nc >= MIN: break
    held += cand[j]; nc += sum(map(ms, cand[j])) > 0; used.append(int(j))
ok = len(held) >= 6 and nc >= MIN; ft = [w for w in al if w not in held and w not in bad]
while True:   # union rule between the two sides
    x = [w for w in ft if near(K(w), [K(h) for h in held]) >= .01]
    if not x: break
    print('dropped from the fine-tune set, touches a held-out window:', x); ft = [w for w in ft if w not in x]
A = {k: dict(set_window_in_union=max(sh(K(w), [q for q in t if q in L.id]) for w in ft), target_window_in_set=max([sh(q, [K(w) for w in ft]) for q in t if q in L.id] or [0.])) for k, t in {**T, 'held-out windows': [K(w) for w in held]}.items()}; H = {k: dict(held_in_union=max(sh(K(w), [q for q in t if q in L.id]) for w in held), target_in_held=max([sh(q, [K(w) for w in held]) for q in t if q in L.id] or [0.])) for k, t in T.items()}
for k, v in A.items(): print(f'fine-tune set vs {k}: largest share', {a: round(b, 4) for a, b in v.items()}, 'OK' if max(v.values()) < .01 else 'BREAKS 1 %')
for k, v in H.items(): print(f'held-out vs {k}: largest share', {a: round(b, 4) for a, b in v.items()}, 'OK' if max(v.values()) < .01 else 'BREAKS 1 %')
tst = [K(w) for w in a3['test']]; D = {w: min(((max(abs(K(w)[1] - t[1]), abs(K(w)[2] - t[2])), t) for t in tst if t[0] == K(w)[0]), default=None) for w in ft}; print('nearest A3 test-half window on the same segment (voxels between corners; report-only):', {w: (v[0] if v else 'no window on this segment') for w, v in D.items() if w in inn}, '| own windows with one:', sum(v is not None for w, v in D.items() if w in own_s))
n_in = [w for w in ft if w in inn]; print(f"HELD OUT: {len(held)} windows, {nc} components with mid + strong, {sum(map(ms, held))} letters | FINE-TUNE: {len(ft)} windows ({len(n_in)} inner), {sum(map(ms, ft))} mid + strong letters, of them new to model 1 {sum(map(ms, n_in))}"); good = ok and len(n_in) > 0 and all(max(v.values()) < .01 for v in A.values()) and all(max(v.values()) < .01 for k, v in H.items())
json.dump(dict(what='(b2) split, the judge the test rules; nothing trained', code_md5=m5(__file__), pins=got, seed=20261231, min_components=MIN, finetune=ft, held_out=held, dropped=bad, asserts=A, held_asserts=H, nearest_A3_test=D, ok=bool(good)), open(OUT, 'w'), indent=1); print('ASSERTS', 'ALL HOLD' if good else 'FAIL', '|', OUT, m5(OUT))
