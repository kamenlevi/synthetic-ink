"""GATES OF the test rules FOR ARMS 2 TO 4, on rendered training pairs, before any training. No reader, no score, no real letter is judged. The same draws for MX, MS, MH, MF (pair k of batch k).
 1 FOLLOWS (ink px not also under the other letter's halo, which carries MF's common field): does the delivered paint (view A, rounded to 8 bit as trained) follow the host's surface px by px? paint_surface.py's measure, with its own smoothing (2 px, not the warp's 3): CENTRE and EDGE heights; ink px split at the median height; slope = (paint's centroid depth, high - low) / (height, high - low), pooled, places redrawn, 95 %. Gate: MS and MF lower end above .5 on EDGE, the writing interface (the warp follows it). CENTRE beside, and INTERFACE (the warp's own height; an upper bound, since that is what it follows). MX beside (about 0). A profile locked exactly to the gate's own EDGE height read +.87 in paint_surface.py: that is the ceiling of this measure.
 2 SHAM (MH): its shift map against the true one over the halo, pooled: correlation within +-.1; RMS and mean |gradient| within 10 % of the true map's.
 3 STRENGTH: delivered change over the ink px (those not also under the other letter's halo), mean over layers (brightness) and rms; ratio to MX within +-10 %.
 4 NO BRIGHTNESS CUE (MF): share of pairs with the common brightness field (filed .40); in them, how often the inked view is brighter over the inked letter than the other view (a brightness-only judge; a tie counts .5; about .5 wanted); other pairs beside.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, train3arms as Q; pk, sp, ik, c, s, n, out = sys.argv[1:8]; s, n = int(s), int(n)
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); a = argparse.Namespace(pack=pk, split=sp, ink=ik); S = json.load(open(sp)); D, TU, W, src, ink = Q.T3.world(a, px, a2, c, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{pk}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(c, s); ZZ = np.arange(17.)
def z0s(B):
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), 2.) for x in B]); w = np.clip(hs - np.percentile(hs, 25), 0, None); Z = dict(CENTRE=(w * ZZ[:, None, None]).sum(0) / w.sum(0).clip(1e-6)); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); Z['EDGE'] = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); Z['INTERFACE'] = Q.height(B); return Z
cen = lambda q: (lambda b: (np.clip(b, 0, None) * ZZ).sum() / max(np.clip(b, 0, None).sum(), 1e-9))(q.mean(1))
L = {}
for arm in ('MX', 'MS', 'MH', 'MF'):
    Q.MODE = 'X' if arm == 'MX' else arm; Q.LOG = []; p = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, seed)
    for k in range(n): p.duo(np.random.default_rng([seed, 8686, k, 0]))
    L[arm] = list(Q.LOG); assert len(L[arm]) == n
same = all(x['w'] == y['w'] and (x['B'] == y['B']).all() and (x['K'] == y['K']).all() for q in ('MS', 'MH', 'MF') for x, y in zip(L['MX'], L[q])); print(f'{n} pairs an arm; the same hosts and letters in all four arms: {same}')
def boot(rows, f):
    pl = np.array([r[0] for r in rows]); ids = np.unique(pl); v = f(rows); B = [f([rows[i] for i in np.concatenate([np.flatnonzero(pl == u) for u in np.random.default_rng([7, b]).choice(ids, len(ids))])]) for b in range(1000)]; return [float(v), *np.percentile(B, [2.5, 97.5]).tolist()], len(ids)
O = {}; F = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
for arm in L:
    for kind in ('CENTRE', 'EDGE', 'INTERFACE'):
        rows = []
        for e in L[arm]:
            d = np.clip(np.rint(e['B'] + e['Ea']), 0, 255) - e['B']; m = e['K'] & e['ma']
            m = m & ~e['mb']
            if m.sum() < 150: continue
            x = z0s(e['B'])[kind][m]; hi = x > np.median(x); q = d[:, m]; rows.append((comp[e['w']], cen(q[:, hi]) - cen(q[:, ~hi]), x[hi].mean() - x[~hi].mean()))
        O[f'follows {arm} {kind}'], npl = boot(rows, lambda R: sum(r[1] * r[2] for r in R) / sum(r[2] ** 2 for r in R))
    print(f"1 FOLLOWS {arm}: CENTRE {F(O[f'follows {arm} CENTRE'])} | EDGE {F(O[f'follows {arm} EDGE'])} | INTERFACE as the warp defines it {F(O[f'follows {arm} INTERFACE'])} ({len(rows)} pairs, {npl} places)")
G1 = all(O[f'follows {a_} EDGE'][1] > .5 for a_ in ('MS', 'MF')); c_, r_, g_ = [], [], []
for e in L['MH']:
    m = e['ma']; dt, ds = (np.clip(q[m] - q[m].mean(), -Q.MAXD, Q.MAXD) for q in (e['h'], e['hs'])); c_.append(np.stack([dt, ds])); g_.append([np.abs(np.gradient(q)).mean() for q in (e['h'], e['hs'])])
cc = np.concatenate(c_, 1); cor = float(np.corrcoef(cc)[0, 1]); rms = float(np.sqrt((cc[1] ** 2).mean()) / np.sqrt((cc[0] ** 2).mean())); gr = float(np.mean([g[1] for g in g_]) / np.mean([g[0] for g in g_])); G2 = abs(cor) <= .1 and abs(rms - 1) <= .1 and abs(gr - 1) <= .1
print(f'2 SHAM: correlation with the true shift {cor:+.3f} (within +-.1) | RMS ratio {rms:.3f}, |gradient| ratio {gr:.3f} (within .9 to 1.1) | true shift RMS {np.sqrt((cc[0] ** 2).mean()):.2f} layers')
st = {arm: np.array([(np.clip(np.rint(e['B'] + e['Ea']), 0, 255) - e['B'])[:, e['K'] & e['ma'] & ~e['mb']].mean(0).mean() for e in L[arm]]) for arm in L}; sr = {arm: np.array([np.sqrt(((np.clip(np.rint(e['B'] + e['Ea']), 0, 255) - e['B'])[:, e['K'] & e['ma'] & ~e['mb']] ** 2).mean()) for e in L[arm]]) for arm in L}
rat = {arm: (float(st[arm].mean() / st['MX'].mean()), float(sr[arm].mean() / sr['MX'].mean())) for arm in L}; G3 = all(abs(q - 1) <= .1 for arm in ('MS', 'MH', 'MF') for q in rat[arm]); print('3 STRENGTH, ratio to MX (brightness, rms):', {k: tuple(round(x, 3) for x in v) for k, v in rat.items()}, '| MX brightness', round(float(st['MX'].mean()), 3), 'grey levels')
bf = np.array([e['b'] for e in L['MF']]); dlt = lambda e: float((np.clip(np.rint(e['B'] + e['Ea']), 0, 255).astype(float) - np.clip(np.rint(e['B'] + e['Eb']), 0, 255))[:, e['K'] & e['ma'] & ~e['mb']].mean()); win = lambda E: [1. if dlt(e) > 1e-9 else .5 if dlt(e) > -1e-9 else 0. for e in E]
wb, wn = np.array(win([e for e in L['MF'] if e['b']])), np.array(win([e for e in L['MF'] if not e['b']])); wx = np.array(win(L['MX'])); G4 = abs(bf.mean() - .4) < .1 and abs(wb.mean() - .5) <= .1
print(f'4 NO BRIGHTNESS CUE: share with the common field {bf.mean():.3f} (filed .40) | brightness judge picks the inked view: common-field pairs {wb.mean():.3f} ({len(wb)}), other MF pairs {wn.mean():.3f}, MX {wx.mean():.3f}')
print('GATES:', dict(FOLLOWS=G1, SHAM=G2, STRENGTH=G3, NO_CUE=G4)); json.dump(dict(lines=O, sham=dict(cor=cor, rms=rms, grad=gr), strength=rat, share=float(bf.mean()), judge=dict(common=float(wb.mean()), other=float(wn.mean()), MX=float(wx.mean())), gates=dict(FOLLOWS=G1, SHAM=G2, STRENGTH=G3, NO_CUE=G4), n=n, code=Q.A.md5f(os.path.abspath(__file__)), arms=Q.A.md5f(Q.__file__)), open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
