"""Fits and checks P1, P3, P4 for ONE cell on that cell's own training letters (public TRAIN; A's training half). No reader, no score. REAL = letter at its own place, BLANK = the bare papyrus its painted copy sits on, TODAY = today's training paint there (gate strength), P1 / P3 / P4 = TODAY changed by paintv.py. Letters are split by place into two halves: FIT sets the numbers, CHECK is only printed.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H); sys.path[:0] = [H, P4]; import cv2, numpy as np, gate4 as G, diag_ct as DC, paintv as V, a3data as A, items3
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'out')]; p.add_argument('--limit', type=int, default=700); a = p.parse_args(); cv2.setNumThreads(1); c = a.cell; cg5, px, a2, run = A.frozen(); t0 = time.time(); D = A.Data(a.pack, int(c[0])); ink = G.Ink(f'{a.ink}/ink_{c}', c, a.pack, D, A.md5f(a.split), False); ink.kind = (1, 0, 0); P = items3.cg5.Pack(a.pack, int(c[0]), 'train'); q = (ink.q0, DC.lean(np.load(f'{a.ink}/ink_{c}/UNIT.npz')['ink'])[1]); w = ink.q0; un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool); L, g, sc = [], [], []; first = {}
for i in np.random.default_rng([78, A.CELLS.index(c)]).permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
for i in list(first.values())[:a.limit]:
    r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, M = un(ink.K, i), un(ink.M, i); cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160]); X, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
    far = lambda T, pp: pp & (cv2.distanceTransform((~((T > 64) & (sd > 4))).astype(np.uint8), cv2.DIST_L2, 5) > 8); al, bl = far(cut(D.T(s), r[4], r[5]), cut(D.P(s), r[4], r[5])), far(cut(D.T(h), r[7], r[8]), cut(D.P(h), r[7], r[8]))      # papyrus at least 8 px from any OTHER labelled ink; the same rule in both places
    if K.sum() < 150 or min((al & (sd >= 16) & (sd <= 34)).sum(), (bl & (sd >= 16) & (sd <= 34)).sum(), (al & (sd >= 2) & (sd <= 8)).sum()) < 150: continue
    e = np.asarray(ink.D[i] / 128., np.float32); lv = ink.level(i, e)
    if lv <= 1e-2: continue
    gr = np.random.default_rng([7801, i]); v = ink.V['S'][ink.sc[i]]; e = e * np.clip(max(v['t'] + v['ts'] * gr.standard_normal(), ink.V['floor']) / lv, 0, 12); L.append(dict(i=i, s=px.norm_stats(D, [s])[0], h=px.norm_stats(D, [h])[0], X=X, B=B, K=K, M=M, sd=sd, al=al, bl=bl, e=e)); g.append(D.seg[s]); sc.append(ink.sc[i])
g = np.unique(g, return_inverse=True)[1]; fit = np.isin(g, np.random.default_rng(7802).permutation(g.max() + 1)[::2]); NAMES = [f'grain {l}-{h_}' for l, h_ in V.BANDS] + ['halo 2-8', 'halo 8-14', 'layers together', 'strength']
def num(X, K, sd, ok, st):
    X = (X.astype(np.float32) - st[0]) / st[1]; N = ok & (sd >= 16) & (sd <= 34); m = np.tensordot(w, X, 1); b = [V.blur(m[None], s)[0] for s in (0, 1, 2, 4, 8)]; o = [float(np.log((b[i] - b[i + 1])[K].var() / (b[i] - b[i + 1])[N].var())) for i in range(4)]
    for lo, hi in ((2, 8), (8, 14)): z = ok & (sd > lo) & (sd <= hi); o.append(float(m[z].mean() - m[N].mean()) if z.sum() > 30 else np.nan)
    k = X[:, K]; k = k - k.mean(1, keepdims=True); C = k @ k.T; C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); return o + [float(np.diag(C, 1).mean()), float(m[K].mean() - m[N].mean())]
def kind(n, law=None):
    o = []
    for x in L:
        if n == 'REAL': o.append(num(x['X'], x['K'], x['sd'], x['al'], x['s'])); continue
        y = x['B'].copy()
        if n != 'BLANK': e = x['e'] if n == 'TODAY' else V.apply(n, law, x['B'], x['K'], x['M'], x['e'], float(x['h'][1]), w, np.random.default_rng([7803, x['i'], ord(n[1])])); y[:, x['M']] = np.clip(np.rint(y[:, x['M']].astype(np.float32) + e), 0, 255).astype(np.uint8)
        o.append(num(y, x['K'], x['sd'], x['bl'], x['h']))
    return np.array(o)
def line(T, B, ok): d = np.nanmean(T[ok], 0) - np.nanmean(B[ok], 0); s = np.nanvar(T[ok], 0) - np.nanvar(B[ok], 0); return d, np.sign(s) * np.sqrt(np.abs(s))
R, B, T = kind('REAL'), kind('BLANK'), kind('TODAY'); (rm, rs), (tm, ts) = line(R, B, fit), line(T, B, fit); 
se = np.std([line(R, B, np.flatnonzero(fit)[np.concatenate([np.flatnonzero(g[fit] == q) for q in np.random.default_rng([7804, k]).choice(np.unique(g[fit]), len(np.unique(g[fit])))])])[0][:4] for k in range(400)], 0); raw = rm[:4].copy(); rm[:4] = raw * np.maximum(1 - (se / np.where(raw == 0, 1e-9, raw)) ** 2, 0)      # a mean that is no larger than its own error becomes 0 (positive-part shrinkage, places redrawn)
law = dict(grain_m=rm[:4].tolist(), grain_s=np.maximum(rs[:4], 0).tolist(), halo_s=float(np.sqrt(max(max(rs[4], 0) ** 2 - max(ts[4], 0) ** 2, 0))), halo_far=float(np.clip(max(rs[5], 0) / max(rs[4], 1e-3), 0, 1)), layers_a=.15); aim = {k: np.array(law[k]) for k in ('grain_m', 'grain_s')}; hs = law['halo_s']
for _ in range(4):                                                                                  # the numbers are set so that the PAINTED letters show the real effect, not so that the dial equals it
    m, s = line(kind('P1', law), B, fit); law['grain_m'] = (np.array(law['grain_m']) + .8 * (aim['grain_m'] - m[:4])).tolist(); law['grain_s'] = np.clip(np.array(law['grain_s']) * np.clip(aim['grain_s'] / np.maximum(s[:4], .02), .5, 2), 0, 1.5).tolist()
    d = line(kind('P4', law), B, fit)[0][6]; law['layers_a'] = float(np.clip(law['layers_a'] * np.sqrt(np.clip(min(rm[6], -1e-4) / min(d, -1e-4), .25, 4)), 0, 1)); s = line(kind('P3', law), B, fit)[1][4]; law['halo_s'] = float(np.clip(law['halo_s'] * np.clip(rs[4] / max(s, .02), .5, 2), 0, 1)) if hs else 0.
print(f'{c}: {len(L)} letters, {g.max() + 1} places, FIT {fit.sum()} / CHECK {(~fit).sum()}, scrolls {dict(zip(*np.unique(sc, return_counts=True)))}, {time.time() - t0:.0f} s\n   mean grain change measured {raw.round(3).tolist()}, its error {se.round(3).tolist()}, used {rm[:4].round(3).tolist()}\n   law {json.dumps({k: np.round(v, 3).tolist() for k, v in law.items()})}')
Z = dict(REAL=R, TODAY=T) | {n: kind(n, law) for n in ('P1', 'P3', 'P4')}
for nm, ok in (('FIT', fit), ('CHECK', ~fit)):
    print(f'   {nm}: effect against bare papyrus, mean (spread between letters)'); print('      ' + ' ' * 6 + ''.join(f'{n:>18s}' for n in NAMES))
    for n, t in Z.items(): m, s = line(t, B, ok); print(f'      {n:6s}' + ''.join(f'{x:+10.3f} ({y:+.2f})' for x, y in zip(m, s)))
json.dump(dict(cell=c, law=law, letters=len(L), split=A.md5f(a.split), code={f: A.md5f(f'{H}/{f}') for f in ('paintv.py', 'fit_paintv.py')}), open(a.out, 'w'), indent=1); print(f'   {time.time() - t0:.0f} s')
