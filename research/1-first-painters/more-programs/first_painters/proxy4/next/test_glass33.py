""""""
import sys, os, json, subprocess, shutil; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(1, os.path.dirname(H)); import numpy as np, cv2, glass33 as Q, twin33 as TW, fake3, a3data as A, stem3, torch; D = sys.argv[1]; os.makedirs(D); k_ = [0]; cg5, px, a2, run = A.frozen()
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
# 1. the part swaps
r = np.random.default_rng(0); a, b = (r.normal(100, 10, (17, 160, 160)).astype(np.float32) for _ in range(2)); t = np.zeros((160, 160), np.uint8); cv2.line(t, (70, 45), (80, 115), 1, 13); K = t > 0; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); M = sd <= 20; b = np.where(M, b, a); q = np.exp(-.5 * ((np.arange(17) - 7) / 2.) ** 2); S = {p: Q.swap(a, b, p, M, sd, q) - a for p in Q.PARTS}; P = Q.PARTS
ok('three pattern sizes together = the whole difference', np.abs(sum(S[p] for p in P[:3]) - (b - a)).max() < 1e-3); ok('three zones together = the whole difference', np.abs(sum(S[p] for p in P[3:6]) - (b - a)).max() < 1e-4); ok('two groups of layers together = the whole difference', np.abs(S[P[6]] + S[P[7]] - (b - a)).max() < 1e-4); ok('nothing changes outside the halo', all(not v[:, ~M].any() for v in S.values())); ok('7 ink layers are the 7 around the peak', set(np.flatnonzero(np.abs(S[P[6]]).sum((1, 2)))) == set(range(4, 11)))
# 2. the reading, known truth
def world(q=1., part=None, ctl=0., n=160, G=26, nr=12, seed=0, weak=False):
    r = np.random.default_rng([4, seed]); b, g = np.arange(n) % 3, r.integers(0, G, n); pl, rd, ls = r.normal(0, .03, G)[g], r.normal(0, .01, (nr, 1)), r.normal(0, .06, n); f = lambda m, z=.02: .5 + m + pl + rd + ls * (m > .05) + r.normal(0, z, (nr, n)); S1 = dict(REAL=f(.2), PAINTED=f(.2 * q), SCRAMBLED=f(0.), BARE=f(0.)); S6 = {k: f(m)[:4] for k, m in dict(REAL=.2, PAINTED=.2 * q, NOINK=0., BARE=0., BLANKPAINT=0.).items()}
    S6['MATCHED'] = f(.2 * max(q, .9))[:4]
    for p in P:
        S6[f'B<{p}'] = S6['BARE'] + r.normal(0, .01, (4, n)) + ctl
        for v, pn in (('base', 'PAINTED'), ('matched', 'MATCHED')): S6[f'R<{p} {v}'] = S6['REAL'] + r.normal(0, .01, (4, n)) - (.08 if p == part and not (weak and v == 'matched') else 0) + ctl; S6[f'P<{p} {v}'] = S6[pn] + r.normal(0, .01, (4, n))
    return Q.read(S1, S6, b.tolist(), g.tolist())
O = world(1.); ok(f"painted = real: q near 1, 'seen well' ({O['D1']['ALL']['q'][0]:.2f})", .85 < O['D1']['ALL']['q'][0] < 1.15 and O['D1']['ALL']['word'] == 'seen well'); O = world(.3, seed=1); ok("painted at 30 %: 'seen badly'", O['D1']['ALL']['word'] == 'seen badly' and .15 < O['D1']['ALL']['q'][0] < .45); O = world(.75, seed=2); ok("painted at the cut-off: 'open'", O['D1']['ALL']['word'] == 'open')
O = world(.5, P[1], seed=3); ok('the one part that matters is named, and only that', [p for p in P if O['D6'][p]['named']] == [P[1]]); O = world(.5, None, -.05, seed=4); ok('a swap that hurts bare papyrus just as much names nothing', not any(O['D6'][p]['named'] for p in P))
O = world(.5, P[1], seed=5, weak=True); ok('a part that hurts only because the paint is weak is NOT named', not any(O['D6'][p]['named'] for p in P))
# 3. the twins and the glass end to end
W = fake3.pack(f'{D}/a', 0, 12); PK = f'{D}/a/pack'; J = json.load(open(f'{PK}/MANIFEST_V5.json')); s = json.load(open(f'{PK}/STORES.json'))
for i, w in enumerate(J['windows']): w.update(part='inner', sample=('PHerc0139', 'PHerc0814')[i % 2], mask=[])
json.dump(J, open(f'{PK}/MANIFEST_V5.json', 'w')); PY = [sys.executable, '-B']
def sh(*x): q = subprocess.run([*PY, *map(str, x)], capture_output=True, text=True); return q.returncode, q.stdout + q.stderr
rc, t = sh(f'{H}/twin33.py', 'items', PK, f'{D}/tw', '--cap', 3, '--folds', 0); print(t[-400:]); z = np.load(f'{D}/tw/TWINS.npz')['items']; ok('items: letters of every class with a spot on blank papyrus of the same segment', rc == 0 and len(z) == 9 and set(z[:, 1]) == {0, 1, 2}); PP = cg5.Pack(PK, 0, 'inner'); ok('every host spot is blank papyrus', all(not PP.bad[h[2][0]][h[2][1]][h[0]].any() for h in ((lambda c: (c[1], None, c[4]))(TW.crop(PP, x)) for x in z)))
fake3.painter(f'{D}/p1.pt', 1); rc, t = sh(f'{H}/twin33.py', 'paint', PK, f'{D}/tw', f'{D}/none.pt', f'{D}/p1.pt', '--folds', 0, '--steps', 1, '--dry'); print(t[-500:]); w = np.load(f'{D}/tw/TWIN_f0.npz'); ok('twins painted: four sets of values, one per halo px', rc == 0 and all(w[k].shape == (17, z[:, -1].sum()) for k in ('own_ink', 'own_none', 'host_ink', 'host_none')) and w['off'][-1] == z[:, -1].sum()); ok('refused: a real painting with a made-up painter', sh(f'{H}/twin33.py', 'paint', PK, f'{D}/tw2', f'{D}/none.pt', f'{D}/p1.pt', '--folds', 0)[0] != 0)
un = f'DISK/prizes_renders/PAINTERS/a3main/ink_0B/UNIT.npz'; U = np.load(un); v = {k: w[k].copy() for k in w.files}                  # put a clear, made-up ink into the pairs, so that the strength law can place it
for j, x in enumerate(z): Kx, Mx = TW.crop(PP, x)[:2]; o = slice(w['off'][j], w['off'][j + 1]); add = np.outer(U['ink'], np.where(Kx[Mx], 1., .2)); v['own_ink'][:, o] = v['own_none'][:, o] + add; v['host_ink'][:, o] = v['host_none'][:, o] + add
np.savez(f'{D}/tw/TWIN_f0.npz', **v); stem3.add(px, a2)
for c in ('0A', '1B'):
    os.makedirs(f'{D}/wt/a3-main-{c.lower()}/out/weights')
    for sd_ in (1, 2): torch.manual_seed(sd_); torch.save(px.build_net(a2.NETS['HS']).state_dict(), f'{D}/wt/a3-main-{c.lower()}/out/weights/A3__R__{c}__s{sd_}.pt')
LW = f'{A.S}/data/night/LAWS_V2d.json'; rc, t = sh(f'{H}/glass33.py', PK, f'{D}/tw', LW, un, f'{D}/wt', f'{D}/G.json', '--dry', '--readers', '0A:1,0A:2,1B:1,1B:2', '--limit', 9); print(t[-1800:]); ok('the glass runs from windows to print', rc == 0 and os.path.exists(f'{D}/G.json')); L = np.load(f'{D}/G_letters.npz'); ok('every score is a number between 0 and 1', all(np.isfinite(L[k]).all() and (L[k] >= 0).all() and (L[k] <= 1).all() for k in L.files if k[0] == 'D')); ok('matched paint: made-up ink of unit strength gives a factor, printed', 'strength factor for MATCHED paint' in t and 'PHerc0139' in t); ok('4 readers for D1, the 2 of seed 1 for D6', L['D1 REAL'].shape[0] == 4 and L['D6 REAL'].shape[0] == 2 and np.allclose(L['D6 REAL'], L['D1 REAL'][[0, 2]]))
# 4. a crop scored in its place = the same px of the whole window's map
net = px.build_net(a2.NETS['HS']).eval(); x = np.array(PP.sv[0]); st = np.array([110., 16.], np.float32); full = px.smooth(px.infer(net, x, st)); g = []
for y0, x0 in ((0, 0), (300, 411), (864, 500)): a, b, c, d = Q.box(y0, x0); m = px.smooth(px.infer(net, x[:, a:b, c:d], st)); g.append(np.abs(m[y0 - a:y0 - a + 160, x0 - c:x0 - c + 160] - full[y0:y0 + 160, x0:x0 + 160])[10:-10, 10:-10].max())
ok(f'crop map = window map (largest difference {max(g):.1e})', max(g) < 1e-3); print('ALL', k_[0], 'TESTS PASSED | twin33', A.md5f(f'{H}/twin33.py'), '| glass33', A.md5f(f'{H}/glass33.py'))
