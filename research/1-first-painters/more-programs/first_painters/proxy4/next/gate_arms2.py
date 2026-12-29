"""GATES FOR ARMS VERSION 2 (PF0_ARMS2.md; (117) 2 as the checker reads it, 01:13; the lead 01:55). Rendered pairs of train3arms2.py, the same hosts and letters in every arm (the pool's own draws, rng [seed, 8686, k, 0]).
1 FOLLOWS (decides for MS, MF): the checker's fit of 22:51 (ext2/checks/mygate_arms_1218.py, re-written here): slope of a first-order depth-shift fit of the painted change on the host's WRITING FACE (train3arms2.height, SIG 2 = the checker's face of gate1_face.py); per place the median, the mean over places, 2.5 / 97.5 % of 2000 redraws of places (rng 3). Lower end above .5. The centre of mass (s = 2) is printed beside.
2 SHAM (decides for MH): the same fit on the face, mean within +-.1; and its shift map against the true one (v1's gate 2): correlation within +-.1, mean |shift|, RMS and mean |gradient| within 10 %.
0 YARDSTICK ((120) 3): MX's own change locked to the face (each px moved by face - its mean, linear) must itself read a lower end above .5, or gate 1 says nothing.
3 STRENGTH: summed change in the letter's core, each arm over MX: within .9 to 1.1.
4 NO BRIGHTNESS CUE (MF, MN): share of common-field pairs within .1 of .40; a judge picking the view with more brightness in the letter's core (whole depth, and papyrus layers only, the checker's stricter judge), ties .5: within .1 of .5 on common-field pairs.
"""
import sys, json, argparse, numpy as np, cv2, os; from scipy.ndimage import map_coordinates; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms2 as Q
pk, sp, ik, c, s, n, out = sys.argv[1:8]; s, n = int(s), int(n); cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); a = argparse.Namespace(pack=pk, split=sp, ink=ik); S = json.load(open(sp))
D, TU, W, src, ink = Q.T3.world(a, px, a2, c, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{pk}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(c, s); z = np.arange(17.)
sm = lambda x, g: np.stack([cv2.GaussianBlur(np.asarray(y, np.float32), (0, 0), g) for y in x]).astype(float)
def com(h, g): q = sm((h - np.percentile(h, 5)).clip(0), g); return (z[:, None, None] * q).sum(0) / (q.sum(0) + 1e-6)
def slope(d, hh, m):
    D_ = d[:, m]; A_ = D_.mean(1); dA = np.gradient(A_); e = hh[m] - hh[m].mean(); X = -dA[:, None] * e[None]; Y = D_ - np.outer(A_, D_.sum(0) / A_.sum()); X = X - np.outer(A_, X.sum(0) / A_.sum()); return (X * Y).sum() / (X * X).sum()
def boot(v):
    pl = np.array([q[0] for q in v]); x = np.array([q[1] for q in v]); u = np.unique(pl); m = np.array([np.median(x[pl == i]) for i in u]); r = np.random.default_rng(3); b = [m[r.integers(0, len(u), len(u))].mean() for _ in range(2000)]; return float(m.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x), len(u)
L, key = {}, {}
for arm in ('MX', 'MS', 'MH', 'MF', 'MN'):
    Q.MODE = 'X' if arm == 'MX' else arm; Q.LOG = []; p = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, seed)
    for k in range(n): p.duo(np.random.default_rng([seed, 8686, k, 0]))
    L[arm] = list(Q.LOG); key[arm] = [(e['w'], int(e['K'].sum()), int(e['ma'].sum())) for e in L[arm]]
same = all(key[x] == key['MX'] for x in key); R, J, ST = {}, {}, {}
for arm in L:
    for e in L[arm]:
        B = np.asarray(e['B'], float); da = np.clip(np.rint(B + e['Ea']), 0, 255) - B; db = np.clip(np.rint(B + e['Eb']), 0, 255) - B; m = e['K'] & e['ma'] & ~e['mb']; core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.sum() < 80: continue
        ST.setdefault(arm, []).append(da[:, core].sum())
        if abs(da[:, core].mean(1).sum()) < 1e-6: continue
        pl = comp[e['w']]; hf = Q.height(B); R.setdefault((arm, 'face'), []).append((pl, slope(da, hf, core)))
        if arm == 'MX': Z_, Y_, X_ = np.meshgrid(z, np.arange(160), np.arange(160), indexing='ij'); dl = map_coordinates(da, [Z_ - (hf - hf[core].mean())[None], Y_, X_], order=1, mode='nearest'); R.setdefault(('MX locked to it', 'face'), []).append((pl, slope(dl, hf, core)))
        R.setdefault((arm, 'centre s=2'), []).append((pl, slope(da, com(B, 2.), core)))
        if arm in ('MF', 'MN', 'MX'):
            hs = sm(B, 2.); mid = (hs.min(0) + hs.max(0)) / 2; pap = hs > mid[None]; sa = (da * pap)[:, m].sum() / max(pap[:, m].sum(), 1); sb = (db * pap)[:, m].sum() / max(pap[:, m].sum(), 1); wa = da[:, m].mean() - db[:, m].mean()
            J.setdefault((arm, bool(e['b'])), []).append((1. if sa > sb + 1e-9 else .5 if abs(sa - sb) <= 1e-9 else 0., 1. if wa > 1e-9 else .5 if wa > -1e-9 else 0.))
o = {'same hosts and letters in all arms': same}; print(n, 'pairs an arm; the same hosts and letters in all arms:', same)
for k, v in sorted(R.items()): o[f'{k[0]} {k[1]}'] = boot(v); r = o[f'{k[0]} {k[1]}']; print(f'1/2 FOLLOWS {k[0]:3s} {k[1]:11s} {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]  ({r[3]} pairs, {r[4]} places)')
c_, g_ = [], []
for e in L['MH']:
    m = e['ma']; dt, ds = (np.clip(q[m] - q[m].mean(), -Q.MAXD, Q.MAXD) for q in (e['h'], e['hs'])); c_.append(np.stack([dt, ds])); g_.append([np.abs(np.gradient(q)).mean() for q in (e['h'], e['hs'])])
cc = np.concatenate(c_, 1); sham = dict(cor=float(np.corrcoef(cc)[0, 1]), mean_abs=float(np.abs(cc[1]).mean() / np.abs(cc[0]).mean()), rms=float(np.sqrt((cc[1] ** 2).mean()) / np.sqrt((cc[0] ** 2).mean())), grad=float(np.mean([g[1] for g in g_]) / np.mean([g[0] for g in g_]))); print('2 SHAM map:', {k: round(v, 3) for k, v in sham.items()})
sx = np.mean(ST['MX']); stg = {x: float(np.mean(ST[x]) / sx) for x in ST}; print('3 STRENGTH, summed core change over MX:', {x: round(v, 3) for x, v in stg.items()})
cue = {}
for x in ('MF', 'MN'):
    nb = len(J.get((x, True), [])); tot = nb + len(J.get((x, False), [])); jb = np.array(J.get((x, True), [[np.nan, np.nan]])); jo = np.array(J.get((x, False), [[np.nan, np.nan]])); cue[x] = dict(share=nb / max(tot, 1), papyrus_layers=float(jb[:, 0].mean()), whole=float(jb[:, 1].mean()), n=nb); print(f'4 NO CUE {x}: share {cue[x]["share"]:.3f} | common-field pairs ({nb}): papyrus-layer judge {cue[x]["papyrus_layers"]:.3f}, whole-depth {cue[x]["whole"]:.3f} | other pairs {jo[:, 0].mean():.3f} / {jo[:, 1].mean():.3f}')
jx = np.array(J[('MX', False)]); print(f'  MX: {jx[:, 0].mean():.3f} / {jx[:, 1].mean():.3f}')
G = dict(YARDSTICK=o['MX locked to it face'][1] > .5, FOLLOWS_MS=o['MS face'][1] > .5, FOLLOWS_MF=o['MF face'][1] > .5, SHAM=abs(o['MH face'][0]) <= .1 and abs(sham['cor']) <= .1 and all(abs(sham[k] - 1) <= .1 for k in ('mean_abs', 'rms', 'grad')), STRENGTH=all(.9 <= v <= 1.1 for v in stg.values()), NO_CUE_MF=abs(cue['MF']['share'] - .4) <= .1 and abs(cue['MF']['papyrus_layers'] - .5) <= .1 and abs(cue['MF']['whole'] - .5) <= .1, NO_CUE_MN=abs(cue['MN']['share'] - .4) <= .1 and abs(cue['MN']['papyrus_layers'] - .5) <= .1 and abs(cue['MN']['whole'] - .5) <= .1)
print('GATES:', G); json.dump(dict(lines=o, sham=sham, strength=stg, cue=cue, gates={k: bool(v) for k, v in G.items()}, code=Q.A.md5f(os.path.abspath(__file__)), arms=Q.A.md5f(Q.__file__)), open(out, 'w'), indent=1)
