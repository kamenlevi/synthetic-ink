"""
 (1) every cv2.warpAffine call inside dv.transform (the outline and halo cut at >= .5) is recorded; a NEAR TIE = a pixel within 5e-6 of .5 (1e-5 relative);
 
 
"""
import sys, os, time; sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q, numpy as np, json, multiprocessing as mp, cv2 as _cv2
st, seed, KS, OUT = sys.argv[1], int(sys.argv[2]), [int(q) for q in sys.argv[3].split(',')], sys.argv[4]; NEAR = 5e-6; T0 = time.time(); R2, px, a2, torch = Q.frozen(); Q.pins(); arm = {'DVA4': 'DVA4', 'DVA8': 'DVA8', 'DVB4': 'DVB4'}[st]
log = json.load(open(Q.STREAMS[st][1][arm][1].replace('SEED', str(seed))))['batches']; print('cv2', _cv2.__version__, 'numpy', np.__version__, flush=True); z = Q.build(st, seed, px, a2, R2); import dv; print(f'built {time.time() - T0:.0f} s', flush=True)
base = getattr(z, 'base', z); o0 = base.R + base.B; OFFS = o0 + (5 if st == 'DVA8' else 0); P = base.P
class CV:
    def __init__(s): s.n, s.rec, s.alt = 0, None, {}
    def __getattr__(s, k): return getattr(_cv2, k)
    def warpAffine(s, src, A, dsize, flags=None):
        o = _cv2.warpAffine(src, A, dsize, flags=flags); i = s.n; s.n += 1
        if s.rec is not None: s.rec.append((src.copy(), A.copy(), o))
        return s.alt.get(i, o)
cv = CV(); dv.cv2 = cv; TR = []; _tr = dv.transform
def tr(K, M, s, th, d, cy=None, cx=None): TR.append((s, th, d)); return _tr(K, M, s, th, d, cy, cx)
dv.transform = tr
def pair(k, i, alt=None, rec=False):
    """MixD.at's own lines for pair i"""
    cv.n, cv.alt, cv.rec = 0, alt or {}, [] if rec else None; TR.clear(); r = np.random.default_rng([base.seed, 8686, k, i]); va, vb, la, lb, _, _ = base.paint.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5; zz = np.linspace(-1, 1, va.shape[0], dtype=np.float32)[:, None, None]; out = []
    for v, l in ((va, la), (vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * zz; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); out.append((v[..., ::-1], l[..., ::-1]) if f else (v, l))
    return out, cv.rec, list(TR)
def alts(src, A, o):
    m0 = o >= .5; R = {}
    def add(n, v):
        m = v >= .5
        if (m != m0).any() and m.tobytes() not in {x[1] for x in R.values()}: R[n] = (v, m.tobytes(), int((m != m0).sum()))
    c = np.argwhere(np.abs(o - .5) <= NEAR)
    for y, x in c[np.argsort(np.abs(o - .5)[tuple(c.T)], kind='stable')][:60]: v = o.copy(); v[y, x] = np.nextafter(np.float32(.5), np.float32(0)) if m0[y, x] else np.float32(.5); add(f'TIP {y} {x} {float(o[y, x])!r}', v)
    w = lambda B: _cv2.warpAffine(src, B, o.shape[::-1], flags=_cv2.INTER_LINEAR)
    for a in range(2):
        for b in range(3):
            for s in (-1, 1): B = A.copy(); B[a, b] = np.nextafter(B[a, b], s * np.inf); add(f'matrix[{a},{b}] one float step {"+-"[s < 0]}', w(B))
    for e in (1e-12, 1e-9, 1e-7, 1e-6):
        for s in (-1, 1): add(f'matrix x (1 {"+-"[s < 0]} {e:g})', w(A * (1 + s * e)))
    return R, len(c), np.sort(np.abs(o - .5).ravel())[:3]
def y_x(k): X, Y = z.at(k); return np.ascontiguousarray(X), np.ascontiguousarray(Y)
def trace(k):
    X, Y = y_x(k); L = log[k]; A_ = np.abs(X).astype(np.float64).sum(); S = lambda v: float(v.astype(np.float64).sum()); dy = L['y_sum'] - S(Y); J = dict(k=k, labels_equal=Q.md5b(Y) == L['y_md5'], images_equal=Q.md5b(X) == L['x_md5'], label_sum_pod_minus_mac=dy, image_sum_pod_minus_mac=L['x_sum'] - S(X), hit=None, near_ties=[], tries=[]); f = open(f'{OUT[:-5]}_{k}.log', 'w'); say = lambda *a: print(*a, file=f, flush=True); say(J); cand = []
    for i in range(P):
        out, rec, trs = pair(k, i, rec=True); s0 = OFFS + 2 * i
        if not all((out[c][1] == Y[s0 + c]).all() and (out[c][0] == X[s0 + c]).all() for c in (0, 1)): say('pair not reproduced', i); return dict(J, error=f'pair {i} not reproduced')
        dm = min((min(abs(np.sqrt(n) - abs(d)) for n in range(max(int(d * d) - 1, 0), int(d * d) + 3)) for _, _, d in trs), default=9); N = [(c, *alts(*q)) for c, q in enumerate(rec)]; J['near_ties'].append(dict(pair=i, warps=len(rec), near_tie_pixels=sum(q for _, _, q, _ in N), stroke_threshold_gap=float(dm))); say(J['near_ties'][-1]); cand += [(n.startswith('TIP'), i, c, n, v, ch, trs[c // 2]) for c, R, _, _ in N for n, (v, _, ch) in R.items()]
    cand.sort(key=lambda q: (not q[0], q[2] % 2))                                                              # tips before nudges, outlines before halos
    def test(i, alt):
        o2, _, _ = pair(k, i, alt); s0 = OFFS + 2 * i; X2, Y2 = X.copy(), Y.copy()
        for q in (0, 1): X2[s0 + q], Y2[s0 + q] = o2[q]
        return Q.md5b(Y2) == L['y_md5'], Q.md5b(X2) == L['x_md5'], S(Y2) - S(Y), S(X2) - L['x_sum'], int((Y2 != Y).sum())
    for tip, i, c, n, v, ch, tr_ in cand:
        try: hy, hx, ly, gx, npx = test(i, {c: v})
        except Exception as e: say('ERROR', i, c, n, repr(e)); continue
        r = dict(pair=i, part='halo' if c % 2 else 'outline', call=c, scale_angle_stroke=tr_, change=n, px_changed=ch, label_md5_is_pod=hy, image_md5_is_pod=hx, label_sum_change=ly, label_px_changed=npx, image_gap_after=gx, image_gap_rel=abs(gx) / A_); J['tries'].append(r); say(r)
        if tip and hy and hx: J['hit'] = r; break
        if hy and tip:                                                                                       # labels right, image not yet: one more near tie of the same pair, reported as two decisions
            for t2, i2, c2, n2, v2, _, _ in cand:
                if t2 and i2 == i and c2 != c:
                    q = test(i, {c: v, c2: v2})
                    if q[0] and q[1]: J['two_decisions'] = [r, n2, c2]; say('TWO DECISIONS', n2, c2); break
    say('HIT' if J['hit'] else 'NO HIT', f'{time.time() - T0:.0f} s'); return J
def forced(k):
    """"""
    ev = 0; CUR = dict(i=-1); du = base.paint.duo
    def duo(r): CUR['i'] += 1; cv.n = 0; return du(r)
    def warp(src, A, dsize, flags=None):
        nonlocal ev
        o = _cv2.warpAffine(src, A, dsize, flags=flags); c = cv.n; cv.n += 1
        for k_, i_, c_, y_, x_, v_ in FORCE:
            if (k_, i_, c_) == (k, CUR['i'], c) and float(o[y_, x_]) == v_: o[y_, x_] = np.nextafter(np.float32(.5), np.float32(0)) if v_ >= .5 else np.float32(.5); ev += 1
        return o
    m0 = [Q.md5b(q) for q in y_x(k)]; base.paint.duo = duo; dv.cv2 = type('W', (CV,), dict(warpAffine=staticmethod(warp)))()
    try: m1 = [Q.md5b(q) for q in y_x(k)]
    finally: base.paint.duo = du; dv.cv2 = cv
    L = [log[k]['x_md5'], log[k]['y_md5']]; return k, m1 == L, m1 == m0, m0 == L, ev
if __name__ == '__main__':
    C = mp.get_context('fork')
    with C.Pool(len(KS)) as p: R = p.map(trace, KS, 1)
    print(f'traced {time.time() - T0:.0f} s', flush=True); FORCE = [(r['k'], r['hit']['pair'], r['hit']['call'], *[int(q) for q in r['hit']['change'].split()[1:3]], float(r['hit']['change'].split()[3])) for r in R if r.get('hit')]; print('FORCED PIXELS (batch, pair, call, y, x, value)', FORCE, flush=True)
    with C.Pool(4) as p: V = p.map(forced, range(200), 5)
    tr_ = {f[0] for f in FORCE}; ok = dict(covered=sorted(v[0] for v in V) == list(range(200)), traced_equal_pod={v[0]: v[1] for v in V if v[0] in KS}, others_changed=[v[0] for v in V if v[0] not in tr_ and not v[2]], forced_events=sum(v[4] for v in V), mac_md5_equal_pod_unforced=sum(v[3] for v in V), md5_equal_pod_forced=sum(v[1] for v in V))
    J = dict(stream=st, seed=seed, cv2=_cv2.__version__, near=NEAR, batches=R, forced_pixels=FORCE, check=ok, all_pass=len(tr_) == len(KS) and all(ok['traced_equal_pod'].values()) and not ok['others_changed'] and ok['covered'] and ok['forced_events'] == len(KS), code=Q.md5f(os.path.abspath(__file__)), dv=Q.md5f(dv.__file__), log_md5=Q.md5f(Q.STREAMS[st][1][arm][1].replace('SEED', str(seed))))
    json.dump(J, open(OUT, 'w'), indent=1, default=float); [print('batch', r['k'], 'HIT' if r.get('hit') else 'NO HIT', r.get('hit') or r.get('error') or '', 'two' if r.get('two_decisions') else '') for r in R]; print('CHECK', ok); print('ALL PASS' if J['all_pass'] else 'NOT ALL', f'{time.time() - T0:.0f} s')
