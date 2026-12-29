"""lab inkphys loop/maskctl.py: the MASK CONTROL (the judge 11:00:55). Painted crops carry more 'other ink' mask than real ones (the pair's second letter is masked although this view does not paint it). Can the features tell a real letter from a real letter by the mask alone?
Class 0 = one half of the loop's real letters (halved inside each place, as in the round's real-against-real), class 1 = the other half after each letter got a painted letter's mask. No painted grey value, feature or score is opened: only the painted crops' masks 'K' and 'other'.
mask given to real letter i: that of the painted letter (v4ro1, round 0's used draws, same half) with the most similar outline (largest overlap of the two centred outlines, each painted letter used at most once), added to the letter's own mask, outside the letter; those pixels also leave 'bare', as in crops_loop.paint.

MODE = painted (the control) | none (mock: nothing added) | full (mock: everything from 3 to 20 px masked)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import cv2, fit as FT, round as RD, glob
O = f'{HERE}/maskctl'; NS, FR = RD.RG, RD.FR; S0 = RD.seed0('maskctl')
def near(o, K): return np.array([bool((a & (d > 0) & (d <= 20)).any()) for a, k in zip(o, K) for d in (cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5),)])
def make(half, mode, out):
    import feat; D = dict(np.load(f'{HERE}/crops/REAL_{half}_LOOP.npz')); K = D['K'].astype(bool); own = D['other'].astype(bool); n = len(K); add = np.zeros_like(own)
    if mode == 'painted':
        z = np.load(f'{HERE}/r1/PAINT_v4ro1_{half}.npz'); Kp, op = z['K'].astype(bool), z['other'].astype(bool); A, B = K.reshape(n, -1).astype(np.float32), Kp.reshape(len(Kp), -1).astype(np.float32); I = A @ B.T; J = I / (A.sum(1)[:, None] + B.sum(1)[None] - I); pick = np.full(n, -1)
        for i in np.random.default_rng([S0, 1]).permutation(n): j = int(np.argmax(J[i])); pick[i] = j; J[:, j] = -1
        add = op[pick]; print(half, 'overlap of outlines, median', round(float(np.median([(K[i] & Kp[pick[i]]).sum() / (K[i] | Kp[pick[i]]).sum() for i in range(n)])), 2), '| within 20 px: painted letters as they are', round(float(near(op, Kp).mean()), 3))
    if mode == 'full': add = np.array([(d > 3) & (d <= 20) for k in K for d in (cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5),)])
    add &= ~K; D['other'] = own | add; D['bare'] = D['bare'].astype(bool) & ~add; print(half, mode, 'other ink within 20 px: real', round(float(near(own & ~K, K).mean()), 3), '-> with the added mask', round(float(near(D['other'] & ~K, K).mean()), 3)); t = out[:-4] + '_crops.npz'; np.savez(t, **D); feat.main(t, out, {}); os.remove(t)
def halves(pl, s):          # round.py's own real-against-real halving
    r = np.random.default_rng([S0, 42, s]); h = np.zeros(len(pl), bool)
    for u in np.unique(pl): j = r.permutation(np.flatnonzero(pl == u)); h[j[:len(j) // 2 + int(len(j) % 2 and r.random() < .5)]] = True
    return np.flatnonzero(~h), np.flatnonzero(h)
def fit(half, mode, F, out, part):
    a_, b_ = np.load(f'{HERE}/r1/F_REAL_{half}.npz'), np.load(F); i, n = map(int, part.split('/')); R = {}; pl = a_['place']; nm = a_['names'].tolist(); ix = b_['idx']; np.array_equal(ix, np.arange(len(pl))) or print('letters refused by the features:', len(pl) - len(ix)); at = {int(q): t for t, q in enumerate(ix)}; f104 = [k for k, x in enumerate(nm) if not x.startswith('ol_')]
    for q, (fr, s) in enumerate([(fr, s) for fr in FR for s in range(NS)]):
        if q % n != i: continue
        a, b = halves(pl, s); X0, X1 = a_['F_' + fr], b_['F_' + fr]
        for c in ('RR', 'MASK', 'MASK104'):
            e = b if c == 'RR' else np.array([k for k in b if int(k) in at]); Fx = np.r_[X0[a], X0[e] if c == 'RR' else X1[[at[int(k)] for k in e]]]; Fx = Fx[:, f104] if c == 'MASK104' else Fx; y = np.r_[np.zeros(len(a)), np.ones(len(e))]; P = np.r_[pl[a], pl[e]]; R[f'{c}|{fr}|{s}'] = np.stack([y, FT.gbm(Fx, y, FT.folds(P, S0 + s), S0 + s, np.full(len(y), -1)), np.r_[a, e]])
    np.savez(out, code=md5f(os.path.abspath(__file__)), fit=md5f(FT.__file__), feats=md5f(F), **R); print('saved', out, md5f(out), len(R))
def read(mode):
    out = dict(mode=mode, code=md5f(os.path.abspath(__file__)), cells={}); bad = False; fo = f'{O}/READ_{mode}.json'; os.path.exists(fo) and stop('exists: one reading')
    for h in ('P4A', 'P4B'):
        pl = np.load(f'{HERE}/r1/F_REAL_{h}.npz')['place']; P = {}; [P.update({k: z[k] for k in z.files if '|' in k}) for f in sorted(glob.glob(f'{O}/P_{mode}_{h}_?.npz')) for z in (np.load(f),)]; len(P) == 6 * NS or stop('parts missing'); B = Boot(np.unique(pl))
        for fr in FR:
            g = lambda c: [(P[f'{c}|{fr}|{s}'][0], P[f'{c}|{fr}|{s}'][1], pl[P[f'{c}|{fr}|{s}'][2].astype(int)], np.full(P[f'{c}|{fr}|{s}'].shape[1], -1)) for s in range(NS)]; r = rr(g('RR'), B); m, m4 = Cell(g('MASK'), B), Cell(g('MASK104'), B); x = diff(m, Cell(g('RR'), B)); w = 'INSIDE' if r['lo'] <= m.auc <= r['hi'] else 'ABOVE' if m.auc > r['hi'] else 'BELOW'; bad |= w == 'ABOVE'
            out['cells'][f'{h} {fr}'] = dict(real_vs_real=r, masked=m.d(), masked_filed104=m4.d(), masked_minus_rr=x, word=w); print(f'{h} {fr:6s} masked {m.auc:.3f} [{m.lo:.3f}, {m.hi:.3f}] (filed 104: {m4.auc:.3f}) | real-vs-real mean {r["mean"]:.3f}, one test [{r["lo"]:.3f}, {r["hi"]:.3f}] | {w} | masked - unmasked {x["d"]:+.3f} [{x["lo"]:+.3f}, {x["hi"]:+.3f}]')
    out['WORD'] = 'MASK-CONFOUNDED' if bad else 'CLOSED'; print('WORD', out['WORD']); json.dump(out, open(fo, 'w'), indent=1); print(fo, md5f(fo))
def shares(rd, vs):          # the judge's condition for ON minus OFF: masks only
    q = {}
    for h in ('P4A', 'P4B'):
        T = json.load(open(f'{HERE}/{rd}/TASKS_{h}_{vs[0]}.json'))['tasks'] + json.load(open(f'{HERE}/{rd}/TASKS_{h}_{vs[1]}.json'))['tasks']; R = np.load(f'{HERE}/{rd}/F_REAL_{h}.npz'); print(h, 'real', round(float(near(R['other'].astype(bool), R['K'].astype(bool)).mean()), 3))
        for v in vs: t = next(t for t in T if t['id'] == f'{v}|crop|0'); z = np.load(t['B']); q[h, v] = float(near(z['other'][t['ib']].astype(bool), z['K'][t['ib']].astype(bool)).mean()); print(h, v, 'used letters with other ink within 20 px:', round(q[h, v], 3))
        print(h, f'{vs[1]} - {vs[0]}: {100 * (q[h, vs[1]] - q[h, vs[0]]):+.1f} points', 'WITHIN 5' if abs(q[h, vs[1]] - q[h, vs[0]]) <= .05 else 'MORE THAN 5')
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]
    if a[0] == 'make': os.path.exists(a[3]) and stop('exists'); make(*a[1:4])
    elif a[0] == 'fit': os.path.exists(a[4]) and stop('exists'); fit(*a[1:5], a[6])
    elif a[0] == 'read': read(a[1])
    else: shares(a[1], a[2].split(','))
