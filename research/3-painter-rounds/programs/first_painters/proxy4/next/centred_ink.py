"""CENTRED MAP AGAINST THE SINGLE PASS, ON REAL HELD-OUT 0814 INK (the checker 01:32 and 02:50; proposal the painter lab 02:50; test rules: the test rules below, none yet = refuses).
LETTERS: the 392 of 1A's half that (109) 2 named (PAIRS_P2 set H1A, fold 1, target in the own window), FZ_SEEN16 out, as read3c.mine. Used only as a read-out of a map, never to shape a paint ((121) 2).

MAPS, per reader and window, both from the untouched window:
  SINGLE  = px.infer over the whole window (one pass, as today), px.smooth;
  CENTRED = 16 x 16 px blocks, each read from its own 128 px crop with the block in the middle, only the middle kept (centred3.py a35faPLACE_B's construction; byte-equal on one window, see test_centred_ink.py), over the window's [64, 960) square, px.smooth;
  each map ranked against ITS OWN bare px (px.allow_of) inside the common square [80, 944), the same smoothing.
INTACT = mean rank over the letter's outline - mean over up to 3 NEAR sites (read_mix.py's rule: the same outline 8 to 64 px away, all papyrus, no label and teacher value under 64 within 8 px, under 1 % empty px; 8 px apart), the same sites for both maps. A letter or site not wholly inside [80, 944) is left out and counted.
STATISTICS: read_mix.est (letter = mean over seeds of the paired difference, place = mean of its letters weighing sqrt(letters), 2.5 / 97.5 % over redraws of places AND seeds).
WORDS on CENTRED - SINGLE: CENTRED NO WORSE (lower end above -.02, about a quarter of today's INTACT of +.07 to +.08, filed before any score) | CENTRED LOSES (upper end below 0) | OPEN.
CONTROL: SINGLE's own INTACT must have its lower end above 0, else NO WORD. All letters are 0814, so 0814 is the whole reading, not printed apart.
"""
import argparse, hashlib, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, read_mix as RM, away_spots as AS, train3d as T3; A, cg5 = T3.A, AS.cg5
FILED_MD5 = '635ed6499883a569f2073e04c17e3aa8'; C, K16, LO, HI = 128, 16, 80, 944; SEEN = f'{os.path.dirname(os.path.dirname(os.path.dirname(H)))}/data/teach/FZ_SEEN16.json'; md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); stop = RM.stop
def centred_map(net, v, st, off, top, dev, cover=None):
    """centred3.py's centred(), made a module function: blocks start at off + 16 k while the block ends by top - 64; only the middle 16 x 16 of each block's 128 px crop is kept"""
    import torch; o = np.full(v.shape[1:], np.nan, np.float32); B = [(y, x) for y in range(off, top - 64 - K16 + 1, K16) for x in range(off, top - 64 - K16 + 1, K16)]
    if cover is not None: B = [(y, x) for y, x in B if cover[y + 8 - 64:y + 8 + 64, x + 8 - 64:x + 8 + 64].any()]
    X = [v[:, y + 8 - 64:y + 8 + 64, x + 8 - 64:x + 8 + 64] for y, x in B]; out = []
    with torch.no_grad():
        for b in range(0, len(X), 32): out.append(torch.sigmoid(net(torch.from_numpy(((np.stack(X[b:b + 32]).astype(np.float32) - st[0]) / st[1])).to(dev))).float().cpu().numpy().reshape(-1, C, C))
    for (y, x), q in zip(B, np.concatenate(out) if out else []): o[y:y + K16, x:x + K16] = q[56:72, 56:72]
    return o
def letters(pack, pairs, dry):
    Q = np.load(pairs); k = (Q['set'] == 'H1A') & (Q['rows'][:, 0] == 1) & (Q['rows'][:, 3] == Q['rows'][:, 9]); k.sum() == 392 or stop(f'{k.sum()} letters instead of 392'); k &= ~np.isin(np.arange(len(k)), json.load(open(SEEN))['letters']); idx = np.flatnonzero(k)
    P = cg5.Pack(pack, 1, 'train'); comp = {q['win']: q['comp'] for q in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}; L, Cn = [], dict(named=len(idx), outside=0, no_near=0, used=0); g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]; cache = {}
    for i in idx[:12] if dry else idx:
        f, b, j, w, y, x, n = map(int, Q['rows'][i][:7]); d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('letter differs from the list')
        ys, xs = np.nonzero(K); k_ = K[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; y0, x0 = y + ys.min(), x + xs.min(); inside = lambda p: LO <= p[0] and p[0] + k_.shape[0] <= HI and LO <= p[1] and p[1] + k_.shape[1] <= HI
        if not inside((y0, x0)): Cn['outside'] += 1; continue
        if w not in cache:
            v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); cache = {w: ((v == 0).mean(0), cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap)}
        vz, bad = cache[w]; Kw = np.zeros(vz.shape, bool); Kw[y0:y0 + k_.shape[0], x0:x0 + k_.shape[1]] = k_; dk = cv2.distanceTransform((~Kw).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); kd = cv2.dilate(np.pad(k_, 8).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool); near = []
        def apart(p, q):
            da, db = q[0] - p[0], q[1] - p[1]; h, w_ = k_.shape
            if abs(da) >= h + 8 or abs(db) >= w_ + 8: return True
            o = np.zeros((h + 16 + 2 * abs(da), w_ + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w_ + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w_] = k_; return not (o & z).any()
        for dy, dx in OFF:
            p = (y0 + int(dy), x0 + int(dx))
            if not inside(p): continue
            s = (slice(p[0], p[0] + k_.shape[0]), slice(p[1], p[1] + k_.shape[1])); dd = dk[s][k_]
            if dd.min() < 8 or dd.min() > 64 or bad[s][k_].any() or vz[s][k_].mean() >= .01 or not all(apart(u, p) for u in near): continue
            near.append(p)
            if len(near) == 3: break
        if not near: Cn['no_near'] += 1; continue
        L.append(dict(row=int(i), w=w, n=P.names[w], place=comp[P.names[w]], k=k_, own=(y0, x0), near=near)); Cn['used'] += 1
    return P, L, Cn
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'pairs', 'split', 'weights', 'seal', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    a.dry or FILED_MD5 and md5(a.filed) == FILED_MD5 and 'H1A' in open(a.filed).read() or stop('(105): no test rules that names these letters'); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant')
    Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] and Z['arms'] == ['RP'] and not Z['dry'] or stop('other split, arm or a dry seal'); tr = set(SP['cells']['1B']['train']); P, L, Cn = letters(a.pack, a.pairs, a.dry); print('letters:', Cn, flush=True); {e['n'] for e in L} & tr and stop("a window of 1B's training")
    import torch; torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); ws = sorted({e['w'] for e in L}); S = {'single': {}, 'centred': {}}; NW = list(Z['weights'])[:1] if a.dry else list(Z['weights'])
    for n in NW:
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); t0 = time.time()
        for k_ in S: S[k_][n] = [None] * len(L)
        for w in (ws[:1] if a.dry else ws):
            V = np.asarray(P.sv[w]); st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [P.names[w]], {})[0]; sq = np.zeros(V.shape[1:], bool); sq[LO:HI, LO:HI] = 1; bl = px.allow_of(P.t[w], P.pap[w]) & sq
            maps = dict(single=px.smooth(px.infer(m, V, st, a.device)), centred=px.smooth(np.nan_to_num(centred_map(m, V, st, 64, V.shape[1], a.device))))
            if a.dry: print(f'DRY: maps of one window in {time.time() - t0:.0f} s; NO LETTER IS SCORED without a filed ((105))', flush=True); return
            for k_, mp in maps.items():
                sb = np.sort(mp[bl]); rk = lambda e, q: float(px.rank_in(sb, mp[q[0]:q[0] + e['k'].shape[0], q[1]:q[1] + e['k'].shape[1]][e['k']]).mean())
                for i, e in enumerate(L):
                    if e['w'] == w: z = [rk(e, q) for q in e['near']]; S[k_][n][i] = (rk(e, e['own']), float(np.mean(z)), z)
        print(f'read {n}: {time.time() - t0:.0f} s', flush=True)
    np.savez(a.out + '_scores.npz', S=json.dumps(S), rows=[e['row'] for e in L], place=[e['place'] for e in L], seal=A.md5f(a.seal), code=md5(os.path.abspath(__file__)))
    if a.dry: print('DRY, MEANS NOTHING: scores saved, no line is computed.'); return
    pl = np.array([e['place'] for e in L]); M = lambda k_: np.array([[S[k_][n][i][0] - S[k_][n][i][1] for i in range(len(L))] for n in NW]); si, ce = M('single'), M('centred'); O = {}
    for tag, val in (('CONTROL: SINGLE alone, INTACT', si), ('CENTRED alone, INTACT (beside)', ce), ('CENTRED - SINGLE', ce - si)): O[tag] = RM.est(val, pl); r = O[tag]; print(f'{tag}: {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] half-width {(r[2] - r[1]) / 2:.3f}, {len(L)} letters on {r[3]} places')
    ok = O['CONTROL: SINGLE alone, INTACT'][1] > 0; d = O['CENTRED - SINGLE']; w = 'NO WORD: the single pass does not read' if not ok else 'CENTRED NO WORSE' if d[1] > -.02 else 'CENTRED LOSES' if d[2] < 0 else 'OPEN'; print('WORD:', w)
    json.dump(dict(lines=O, word=w, letters=Cn, seal=A.md5f(a.seal), code=md5(os.path.abspath(__file__)), filed=md5(a.filed)), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__': main()
