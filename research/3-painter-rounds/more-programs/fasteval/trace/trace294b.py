"""
 
 
"""
import sys, os, time; sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q, numpy as np, json, multiprocessing as mp, cv2 as _cv2
st, seed, KS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; RULE, WIDE = 5e-6, 1e-4; T0 = time.time(); R2, px, a2, torch = Q.frozen(); Q.pins(); arm = {'DVA4': 'DVA4', 'DVA8': 'DVA8', 'DVB4': 'DVB4'}[st]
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
def ties(rec):
    """near ties by LOCATION: one canvas pixel of one transform (one rotation matrix). A location counts in every cut (outline, halo) of that transform where its value is within WIDE of .5, as force114.py forces every matching warp. -> {(transform, y, x): [(call, value)]}"""
    R = {}
    for c, (_, A, o) in enumerate(rec):
        for y, x in np.argwhere(np.abs(o - .5) <= WIDE): R.setdefault((c // 2, int(y), int(x)), []).append((c, float(o[y, x])))
    return R
def tip(v): return np.nextafter(np.float32(.5), np.float32(0)) if v >= .5 else np.float32(.5)
def y_x(k): X, Y = z.at(k); return np.ascontiguousarray(X), np.ascontiguousarray(Y)
def scan(k): X, Y = y_x(k); L = log[k]; S = lambda v: float(v.astype(np.float64).sum()); ex, ey = Q.md5b(X) == L['x_md5'], Q.md5b(Y) == L['y_md5']; g = abs(S(X) - L['x_sum']) / np.abs(X).astype(np.float64).sum(); return dict(k=k, word='equal' if ex and ey else 'near' if g <= 1e-6 else 'OTHER', labels_equal=ey, label_sum_diff=abs(S(Y) - L['y_sum']), image_gap_rel=g)
def trace(k):
    X, Y = y_x(k); L = log[k]; J = dict(k=k, pairs=[], tries=[], hit=None)
    for i in range(P):
        out, rec, trs = pair(k, i, rec=True); s0 = OFFS + 2 * i
        if not all((out[c][1] == Y[s0 + c]).all() and (out[c][0] == X[s0 + c]).all() for c in (0, 1)): return dict(J, error=f'pair {i} not reproduced')
        T = ties(rec); J['pairs'].append(dict(pair=i, transforms=len(trs), locations_within_rule=sum(min(abs(v - .5) for _, v in q) <= RULE for q in T.values()), locations_within_wide=len(T)))
        for (t, y, x), q in T.items():
            alt = {}
            for c, v in q: a = rec[c][2].copy(); a[y, x] = tip(v); alt[c] = a
            r = dict(pair=i, transform=t, scale_angle_stroke=trs[t], pixel=[y, x], cuts=[dict(cut='halo' if c % 2 else 'outline', call=c, value=v, rel_distance=abs(v - .5) / .5) for c, v in q])
            try: o2, _, _ = pair(k, i, alt)
            except Exception as e: J['tries'].append(dict(r, error=repr(e))); continue
            X2, Y2 = X.copy(), Y.copy()
            for c in (0, 1): X2[s0 + c], Y2[s0 + c] = o2[c]
            r.update(label_md5_is_pod=Q.md5b(Y2) == L['y_md5'], image_md5_is_pod=Q.md5b(X2) == L['x_md5'], label_px_changed=int((Y2 != Y).sum()), label_sum_change=float(Y2.astype(np.float64).sum()) - float(Y.astype(np.float64).sum())); J['tries'].append(r)
            if r['label_md5_is_pod'] and r['image_md5_is_pod'] and J['hit'] is None: J['hit'] = dict(r, within_1e5_relative=all(c['rel_distance'] <= 1e-5 for c in r['cuts']))
    return J
def forced(k):
    """"""
    ev = 0; CUR = dict(i=-1); du = base.paint.duo
    def duo(r): CUR['i'] += 1; cv.n = 0; return du(r)
    def warp(src, A, dsize, flags=None):
        nonlocal ev
        o = _cv2.warpAffine(src, A, dsize, flags=flags); c = cv.n; cv.n += 1
        for k_, i_, c_, y_, x_, v_ in FORCE:
            if (k_, i_, c_) == (k, CUR['i'], c) and float(o[y_, x_]) == v_: o[y_, x_] = tip(v_); ev += 1
        return o
    m0 = [Q.md5b(q) for q in y_x(k)]; base.paint.duo = duo; dv.cv2 = type('W', (CV,), dict(warpAffine=staticmethod(warp)))()
    try: m1 = [Q.md5b(q) for q in y_x(k)]
    finally: base.paint.duo = du; dv.cv2 = cv
    L = [log[k]['x_md5'], log[k]['y_md5']]; return k, m1 == L, m1 == m0, m0 == L, ev
if __name__ == '__main__':
    C = mp.get_context('fork')
    with C.Pool(4) as p: SC = p.map(scan, range(200), 5); KS = [q['k'] for q in SC if q['word'] == 'OTHER' or not q['labels_equal']]; print('counts equal, near, OTHER', [sum(q['word'] == w for q in SC) for w in ('equal', 'near', 'OTHER')], 'differing batches', KS, flush=True); R = p.map(trace, KS, 1) if KS else []
    print(f'traced {time.time() - T0:.0f} s', flush=True); FORCE = [(r['k'], r['hit']['pair'], c['call'], *r['hit']['pixel'], c['value']) for r in R if r.get('hit') for c in r['hit']['cuts']]; print('FORCED PIXELS (batch, pair, call, y, x, value)', FORCE, flush=True)
    with C.Pool(4) as p: V = p.map(forced, range(200), 5)
    tr_ = {f[0] for f in FORCE}; ok = dict(covered=sorted(v[0] for v in V) == list(range(200)), traced_equal_pod={v[0]: v[1] for v in V if v[0] in KS}, others_changed=[v[0] for v in V if v[0] not in tr_ and not v[2]], forced_events=sum(v[4] for v in V), mac_md5_equal_pod_unforced=sum(v[3] for v in V), md5_equal_pod_forced=sum(v[1] for v in V))
    J = dict(stream=st, seed=seed, cv2=_cv2.__version__, rule_abs=RULE, wide_abs=WIDE, scan=[q for q in SC if q['word'] != 'equal'], differing=KS, batches=R, forced_pixels=FORCE, check=ok, all_pass=len(tr_) == len(KS) and all(ok['traced_equal_pod'].values()) and not ok['others_changed'] and ok['covered'] and ok['forced_events'] == len(FORCE) and all(r['hit']['within_1e5_relative'] for r in R), code=Q.md5f(os.path.abspath(__file__)), dv=Q.md5f(dv.__file__), log_md5=Q.md5f(Q.STREAMS[st][1][arm][1].replace('SEED', str(seed))))
    json.dump(J, open(OUT, 'w'), indent=1, default=float); [print('batch', r['k'], ('HIT, within 1e-5 relative' if r['hit']['within_1e5_relative'] else 'pod reproduced, but the tie is WIDER than 1e-5 relative') if r.get('hit') else 'NO HIT', r.get('hit') or r.get('error') or '') for r in R]; print('CHECK', ok); print('ALL PASS' if J['all_pass'] else 'NOT ALL', f'{time.time() - T0:.0f} s')
