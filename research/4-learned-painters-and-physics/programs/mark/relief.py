"""relief.py (lab mark, the test page): the greys of the outer skin don't carry the winner's net's answer to real ink. Is it the HEIGHT MAP of the surface, the greys DEEPER or FURTHER OUT, or the PLACE?
  relief.py test | cut look|say | word look|say      (read by twins.py card relief_look|relief_say)"""
import sys, json, time, twins as W, form as F, numpy as np, cv2; H, N = W.H, W.N; edt = W.edt
ARMS = ('ALL', 'ALB', 'OA', 'ALW', 'ABW', 'OAW', 'REL', 'RB', 'RSL', 'RFI', 'FLAT', 'FC', 'FB', 'DEEP', 'DB', 'HIGH', 'HB')          # ALL ALB OA: the outline; all others: everything that isn't surely bare, 12 px wider
def slid(V, D):
    """every column moved by D [y, x] layers (up = to higher layers), cubic between layers, ends held; px without data stay without"""
    X = V.astype(np.float32); n = len(V); z = np.arange(n, dtype=np.float32)[:, None, None] - D[None]; k = np.floor(z).astype(int); t = (z - k).astype(np.float32); y, x = np.indices(D.shape); a, b, c, d = (X[np.clip(k + i, 0, n - 1), y[None], x[None]] for i in (-1, 0, 1, 2)); o = b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))); hole = X[np.clip(np.rint(z).astype(int), 0, n - 1), y[None], x[None]] == 0; return np.where(hole, 0, np.clip(o, 1, 255)).astype(np.float32)
def ground(f, ok, bare):
    """(plane through the face on surely bare px, or on all px if these are under a quarter of the crop; height over it: at most 3 layers, single px smoothed)"""
    s = ok & bare; s = s if s.mean() > .25 else ok; y, x = np.indices(f.shape); A = np.stack([y.ravel() / N, x.ravel() / N, np.ones(N * N)], 1); k = s.ravel()
    for _ in range(6): c = np.linalg.lstsq(A[k], f.ravel()[k], rcond=None)[0]; r = f.ravel() - A @ c; lim = max(1., 2 * np.median(np.abs(r[k]))); k = s.ravel() & (np.abs(r) < lim)
    p = (A @ c).reshape(f.shape); return p, cv2.GaussianBlur(cv2.medianBlur(np.clip(f - p, -3, 3).astype(np.float32), 3), (0, 0), .7)
def wide(d): return edt(~((d['lab'] != 0) | d['m'])) <= 12
def arms(d):
    m, W2 = d['m'], wide(d); w, v = W.soft(m), W.soft(W2); I, t, B = d['ink'], d['tar'], d['bar']; whole = np.ones((N, N), bool); pi, hi = ground(I['f'], I['ok'], (d['lab'] == 0) & (edt(~m) > 3)); (pt, ht), (pb, hb) = (ground(q['f'], q['ok'], whole) for q in (t, B)); s = lambda h: W.g(h, W.SLOW); L = np.arange(16, dtype=np.float32)[:, None, None]; into = lambda V, C, k: V * (1 - k) + C * k
    u = t['f'][None] - L; deep, high = 1 / (1 + np.exp(-(u - 2.5) / .25)), 1 / (1 + np.exp((u + 2.) / .25)); Vi, Vt = (q['V'].astype(np.float32) for q in (I, t)); fc, fb = slid(I['V'], t['f'] - I['f']), slid(B['V'], t['f'] - B['f']); ink, bare, home = slid(I['V'], pt - pi), slid(B['V'], pt - pb), slid(B['V'], pi - pb)
    a = dict(ALL=into(Vt, ink, w), ALB=into(Vt, bare, w), OA=into(Vi, home, w), ALW=into(Vt, ink, v), ABW=into(Vt, bare, v), OAW=into(Vi, home, v), REL=slid(t['V'], v * (hi - ht)), RB=slid(t['V'], v * (hb - ht)), RSL=slid(t['V'], v * (s(hi) - s(ht))), RFI=slid(t['V'], v * (hi - s(hi) - ht + s(ht))), FLAT=slid(I['V'], v * (hb - hi)), FC=into(Vt, fc, v), FB=into(Vt, fb, v), DEEP=into(Vt, fc, v * deep), DB=into(Vt, fb, v * deep), HIGH=into(Vt, fc, v * high), HB=into(Vt, fb, v * high))
    lift = [float(q[k].mean()) for k in (m, W2) for q in (hi, ht, hb)] + [float(W2.mean())]; return np.stack([np.clip(np.rint(a[k]), 0, 255).astype(np.uint8) for k in ARMS]), lift, (pi, hi, pt, ht, pb, hb)
def full(name):
    for d in F.places(name):
        for k in ('ink', 'tar', 'bar'): d[k]['ok'] = W.face(d[k]['V'])[1]
        yield d
def cut(name):
    t = time.time(); X, M, Z = [], [], []
    for d in full(name): x, l, _ = arms(d); X.append(x); M.append(np.stack([d['m'], wide(d), d['m']])); Z.append(l)
    f = f'{H}/CUT_relief_{name}'; np.savez(f + '.tmp.npz', X=np.array(X), M=np.array(M), arms=np.array(ARMS), lift=np.array(Z), scroll='PHerc 0139'); W.os.replace(f + '.tmp.npz', f + '.npz'); Z = np.array(Z); e = Z.std(0) / len(Z) ** .5; print('relief', name, np.array(X).shape, 'height of the outline over its ground, layers: ink %+.2f (+-%.2f), target %+.2f (%.2f), bare piece %+.2f (%.2f)' % tuple(v for q in zip(Z.mean(0)[:3], e) for v in q), '| the wide area: ink %+.2f, target %+.2f, bare %+.2f, it covers %.0f %% of a crop (%.0f to %.0f)' % (*Z.mean(0)[3:6], *(100 * v for v in (Z[:, 6].mean(), Z[:, 6].min(), Z[:, 6].max()))), f'{time.time() - t:.0f} s')
SHARE = (('A', 'the outline: ink\'s whole columns on bare, log odds'), ('AW', 'the wide area: the same, log odds'), ('p', 'bare columns in the outline, what stays'), ('pw', 'bare columns in the wide area, what stays'), ('a', 'HEIGHT given to bare papyrus'), ('as', '  its slow part (over 24 px)'), ('af', '  its fine part'), ('b', 'HEIGHT taken from the real place, what stays'), ('c', 'GREYS of every depth, bare height'), ('d', '  only deeper than 2.5 px'), ('e', '  only further out than 2 px'))
def count(o, wind):
    """o[arm] -> number, 99 % range by places, keeps its side of .5 without any one winding"""
    n = len(wind); r = np.random.default_rng(9).integers(0, n, (4000, n)); A = o['ALW'] - o['ABW']; one = np.ones(n); real = o['real']; T = dict(A=(o['ALL'] - o['ALB'], one), AW=(A, one), p=(o['OA'] - o['ALB'], real - o['ALB']), pw=(o['OAW'] - o['ABW'], real - o['ABW']), a=(o['REL'] - o['RB'], A), b=(o['FLAT'] - o['OAW'], real - o['OAW']), c=(o['FC'] - o['FB'], A), d=(o['DEEP'] - o['DB'], A), e=(o['HIGH'] - o['HB'], A)); T['as'], T['af'] = (o['RSL'] - o['RB'], A), (o['RFI'] - o['RB'], A); S = {}
    for k, (x, y) in T.items(): v = [x[wind != q].mean() / y[wind != q].mean() for q in np.unique(wind)]; S[k] = (x.mean() / y.mean(), *np.percentile(x[r].mean(1) / y[r].mean(1), (.5, 99.5)), len({z > .5 for z in v}) == 1)
    return S
def say(S):
    lo, hi = lambda k: S[k][1] > .5 and S[k][3], lambda k: S[k][2] < .5 and S[k][3]; where = 'INK BESIDE THE OUTLINE IS ENOUGH | ' if lo('p') and hi('pw') else 'IT SITS IN THE OUTLINE | ' if hi('p') and lo('A') else ''
    if lo('pw'): return 'THE PLACE ITSELF: bare columns in the whole wide area still answer like ink; suspect the labels first'
    if not lo('AW'): return where + 'NO WORD: ink\'s whole columns don\'t bring the answer along'
    w = [t for k, t in (('d', 'THE GREYS DEEPER THAN 2.5 PX'), ('e', 'THE GREYS FURTHER OUT THAN 2 PX')) if lo(k)] or (['THE GREYS OF ALL DEPTHS TOGETHER'] if lo('c') else [])
    if lo('a') and hi('b'): w = ['THE HEIGHT IS THE MARK'] + w
    elif lo('a'): w = ['THE HEIGHT IS ENOUGH, not needed'] + w
    elif hi('b') and hi('a'): w = ['THE HEIGHT IS NEEDED, not enough'] + w
    return where + (' + '.join(w) or ('NEITHER HEIGHT NOR GREYS ALONE' if hi('a') and hi('c') else 'UNDECIDED'))
def word(name):
    Z = np.load(f'{H}/CUT_relief_{name}.npz'); R = np.load(f'{H}/CARD_relief_{name}.npz'); assert str(R['cut']) == W.md5(f'{H}/CUT_relief_{name}.npz'), 'answers of another cut'; x = json.load(open(f'{H}/EXCLUDE.json')); q = json.load(open(f'{H}/PLACES.json'))[name]; R = R['p']; s = np.s_[16:112, 16:112]; ok = np.array([p['name'] not in x for p in q]); C = [edt(z[0][s]) > 2 for z in Z['M']]; o = {a: np.array([R[i, j][C[i]].mean() for i in np.flatnonzero(ok)]) for j, a in enumerate(ARMS)}; Q = np.load(f'{H}/CARD_{name}.npz'); assert str(Q['cut']) == W.md5(f'{H}/CUT_{name}.npz'); Q = Q['p']
    for a in ('real', 'bare', 'out', 'I', 'B'): o[a] = np.array([Q[i, W.ARMS.index(a)][C[i]].mean() for i in np.flatnonzero(ok)])
    S = count(o, np.array([p['wind'] for p in q])[ok]); print(f'{name}: {ok.sum()} places; mean log odds inside the outline:', ', '.join(f'{a} {v.mean():+.2f}' for a, v in o.items())); [print('  %-50s %+.2f [%+.2f, %+.2f]%s' % (t, *S[k][:3], '' if S[k][3] else '  not with every winding left out')) for k, t in SHARE]; print('  WORD:', say(S), '(look: not a proof)' if name == 'look' else '')
def test():
    bad = 0; r = np.random.default_rng(3)
    def tell(t, k): nonlocal bad; bad += not k; print('PASS' if k else 'FAIL', t)
    D = []
    for d in full('look'):
        D.append(d)
        if len(D) == 5: break
    V = D[0]['tar']['V']; q = W.g(r.standard_normal((N, N)).astype(np.float32), 6.); q = q / np.abs(q).max() * 1.5; tell('no slide changes nothing', (slid(V, q * 0) == V).all()); a = slid(np.rint(slid(V, q)).astype(np.uint8), -q)[3:13]; tell('there and back by up to 1.5 layers: %.2f grey on average' % np.abs(a - V[3:13]).mean(), np.abs(a - V[3:13]).mean() < 3)
    e = {}
    for d in D:
        X, l, (pi, hi, pt, ht, pb, hb) = arms(d); c = edt(d['m']) > 5; w2 = wide(d)
        for k, want in (('REL', pt + hi), ('RB', pt + hb), ('ALL', pt + hi), ('ALW', pt + hi), ('ABW', pt + hb), ('FLAT', pi + hb), ('OA', pi + hb), ('OAW', pi + hb), ('FC', pt + ht)): f, ok = W.face(X[ARMS.index(k)]); g = c & ok & (np.abs(want - f) < 6); e.setdefault(k, []).append(float(np.median(np.abs(f - want)[g])))
        tell('nothing changes over 9 px outside; no surely bare px beyond 21 px is touched, no other px left', all((X[ARMS.index(k)][:, far] == d['ink' if k in ('OA', 'OAW', 'FLAT') else 'tar']['V'][:, far]).all() for k in ARMS for far in [edt(~(d['m'] if k in ('ALL', 'ALB', 'OA') else w2)) > 9]) and w2[d['lab'] != 0].all() and not w2[edt((d['lab'] == 0) & ~d['m']) > 21].any())
    print('   the face found afterwards lies off the wanted height by (median, layers):', {k: round(float(np.mean(v)), 2) for k, v in e.items()}); tell('every arm has the height it should have', max(np.mean(v) for v in e.values()) < .5)
    n = 24; w = np.repeat(np.arange(5), 5)[:n]
    for want, up in (('IT SITS IN THE OUTLINE | THE HEIGHT IS THE MARK', dict(REL=1.5, RSL=1.4)), ('THE PLACE ITSELF', dict(ALL=0, ALW=0, OA=1.6, OAW=1.6, FLAT=1.6)), ('INK BESIDE THE OUTLINE IS ENOUGH | THE GREYS DEEPER', dict(OA=1.5, ALL=.3, FLAT=1.6, FC=1.5, DEEP=1.5)), ('NEITHER HEIGHT NOR GREYS', dict(FLAT=.8, REL=.2, FC=.2)), ('NO WORD', dict(ALL=0, ALW=0)), ('THE HEIGHT IS NEEDED, not enough', dict(REL=.1, FC=.1))):
        t = {a: r.normal(0, .25, n) + up.get(a, dict(real=1.6, ALL=1.5, ALW=1.5).get(a, 0)) for a in ARMS + ('real',)}; g = say(count(t, w)); tell(f'planted "{want}": {g}', want in g)
    print('RELIEF TEST', 'PASS' if not bad else f'{bad} FAIL'); sys.exit(1 if bad else 0)
if __name__ == '__main__': dict(cut=cut, word=word, test=test)[sys.argv[1]](*sys.argv[2:])
