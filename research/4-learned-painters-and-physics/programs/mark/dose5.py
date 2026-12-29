"""dose5.py (lab mark, the test page): bare papyrus, no ink anywhere: HOW SMALL a misfit between its fine height and its greys makes the winner's net say ink, and is it any surgery at all?
  dose5.py test | cut look|say | word look|say      (read by twins.py card dose_look|dose_say)"""
import sys, json, time, relief as L, twins as W, numpy as np; H, N = W.H, W.N; edt = W.edt
ARMS = ('A10', 'A25', 'A50', 'OM', 'NO', 'L0', 'L05', 'L15', 'SKN', 'INN', 'BK')
def slidz(V, D):
    """as relief.slid, but the move D [16, y, x] may differ from layer to layer"""
    X = V.astype(np.float32); n = len(V); z = np.arange(n, dtype=np.float32)[:, None, None] - D; k = np.floor(z).astype(int); t = (z - k).astype(np.float32); y, x = np.indices(D.shape[1:]); a, b, c, d = (X[np.clip(k + i, 0, n - 1), y[None], x[None]] for i in (-1, 0, 1, 2)); o = b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))); return np.where(X[np.clip(np.rint(z).astype(int), 0, n - 1), y[None], x[None]] == 0, 0, np.clip(o, 1, 255)).astype(np.float32)
fine = lambda h: h - W.g(h, W.SLOW)
def arms(d, i):
    whole = np.ones((N, N), bool); v = W.soft(L.wide(d)); t, B = d['tar'], d['bar']; (pt, ht), (pb, hb) = (L.ground(q['f'], q['ok'], whole) for q in (t, B)); r = np.random.default_rng(900 + i); o, s = fine(ht), fine(hb); e = hb - ht; a = r.uniform(0, 2 * np.pi); far = np.roll(o, (int(round(9 * np.sin(a))), int(round(9 * np.cos(a)))), (0, 1)); q = np.fft.rfft2(s); no = np.fft.irfft2(np.abs(q) * np.exp(1j * np.angle(np.fft.rfft2(r.standard_normal((N, N))))), s=(N, N)); no = no * s.std() / no.std(); S = lambda e: L.slid(t['V'], (v * e).astype(np.float32)); u = t['f'][None] - np.arange(16, dtype=np.float32)[:, None, None]; outer = 1 / (1 + np.exp((u - 1.75) / .35)); r8 = lambda x: np.clip(np.rint(x), 0, 255).astype(np.uint8); one = r8(S(e))
    m = dict(A10=S(.1 * e), A25=S(.25 * e), A50=S(.5 * e), OM=S(far - o), NO=S(no - o), L0=S(-o), L05=S(-.5 * o), L15=S(.5 * o), SKN=slidz(t['V'], v * e * outer), INN=slidz(t['V'], v * e * (1 - outer)), BK=L.slid(one, (-v * e).astype(np.float32))); return np.stack([r8(m[k]) for k in ARMS]), (pt, ht, hb, o, far, no, v)
def cut(name):
    t = time.time(); X, M = [], []
    for i, d in enumerate(L.full(name)): X.append(arms(d, i)[0]); M.append(np.stack([d['m'], L.wide(d), d['m']]))
    M = np.array(M); assert (M == np.load(f'{H}/CUT_relief_{name}.npz')['M']).all(); f = f'{H}/CUT_dose_{name}'; np.savez(f + '.tmp.npz', X=np.array(X), M=M, arms=np.array(ARMS), scroll='PHerc 0139'); W.os.replace(f + '.tmp.npz', f + '.npz'); print('dose', name, np.array(X).shape, f'{time.time() - t:.0f} s')
TXT = dict(A10="a tenth of a stranger's height", A25='a quarter', A50='a half', OM='its OWN fine height, moved by 9 px', NO='plain noise of the same strength and waves', L0='LEVELLED: fine height gone, greys kept', L05='half levelled', L15='fine height half as strong again', SKN='only the skin slid (to 1.75 px)', INN='only the inner layers slid', BK='control: slid there and back')
def count(o, wind):
    n = len(wind); r = np.random.default_rng(9).integers(0, n, (4000, n)); U = o['RB'] - o['bare']; S = {}
    for a in ARMS: x = o[a] - o['bare']; v = [x[wind != q].mean() / U[wind != q].mean() for q in np.unique(wind)]; S[a] = (x.mean() / U.mean(), *np.percentile(x[r].mean(1) / U[r].mean(1), (.5, 99.5)), len({z > .5 for z in v}) == 1, x.mean())
    return S
def say(S):
    lo, hi = lambda k: S[k][1] > .5 and S[k][3], lambda k: S[k][2] < .5 and S[k][3]
    if S['BK'][2] > .25: return 'NO WORD: the slide itself moves the answer'
    w = ['A TENTH IS ENOUGH' if lo('A10') else 'A QUARTER IS ENOUGH' if lo('A25') else 'A HALF IS ENOUGH, a quarter ' + ('is not' if hi('A25') else 'open') if lo('A50') else 'EVEN A HALF IS NOT ENOUGH' if hi('A50') else 'DOSE OPEN']
    w += ['ANY SURGERY DOES IT (own height moved, and noise)' if lo('OM') and lo('NO') else 'IT TAKES REAL PAPYRUS\' HEIGHT' if lo('OM') and hi('NO') else 'NOT EVEN ITS OWN HEIGHT MOVED' if hi('OM') and hi('NO') else 'SURGERY OPEN', 'LEVELLING IS ENOUGH' if lo('L0') else 'LEVELLING IS NOT' if hi('L0') else 'LEVELLING OPEN', {(1, 1): 'SKIN OR INSIDE, EITHER', (1, 0): 'THE SKIN SLID IS ENOUGH', (0, 1): 'THE INSIDE SLID IS ENOUGH'}.get((int(lo('SKN')), int(lo('INN'))), 'DEPTH OPEN')]
    return ' | '.join(w)
def word(name):
    R = np.load(f'{H}/CARD_dose_{name}.npz'); assert str(R['cut']) == W.md5(f'{H}/CUT_dose_{name}.npz'), 'answers of another cut'; Q, B = np.load(f'{H}/CARD_relief_{name}.npz')['p'], np.load(f'{H}/CARD_{name}.npz')['p']; R = R['p']; q = json.load(open(f'{H}/PLACES.json'))[name]; x = json.load(open(f'{H}/EXCLUDE.json')); ok = [i for i, p in enumerate(q) if p['name'] not in x]; M = np.load(f'{H}/CUT_dose_{name}.npz')['M'][:, 0, 16:112, 16:112]; g = lambda Z, j: np.array([Z[i, j][edt(M[i]) > 2].mean() for i in ok]); o = {a: g(R, j) for j, a in enumerate(ARMS)}; o.update(RB=g(Q, L.ARMS.index('RB')), bare=g(B, W.ARMS.index('bare')), real=g(B, W.ARMS.index('real')))
    S = count(o, np.array([q[i]['wind'] for i in ok])); print(f"{name}: {len(ok)} places, bare papyrus alone. One = a stranger's whole height, {(o['RB'] - o['bare']).mean():+.2f} log odds (real ink {(o['real'] - o['bare']).mean():+.2f}); shares [99 % by places]"); [print('  %-46s %+.2f [%+.2f, %+.2f] = %+.2f log odds%s' % (TXT[a], *S[a][:3], S[a][4], '' if S[a][3] else '  not with every winding left out')) for a in ARMS]; print('  WORD:', say(S), '(look: not a proof)' if name == 'look' else '')
def test():
    bad = 0; r = np.random.default_rng(3); E = {}
    def tell(t, k): nonlocal bad; bad += not k; print('PASS' if k else 'FAIL', t)
    for i, d in enumerate(L.full('look')):
        X, (pt, ht, hb, o, far, no, v) = arms(d, i); c = v > .99; j = ARMS.index
        for k, want in (('A25', ht + .25 * (hb - ht)), ('A50', ht + .5 * (hb - ht)), ('OM', ht - o + far), ('NO', ht - o + no), ('L0', ht - o), ('L15', ht + .5 * o), ('SKN', hb), ('INN', ht), ('BK', ht)): f, ok = W.face(X[j(k)]); g = c & ok & (np.abs(pt + want - f) < 6); E.setdefault(k, []).append(float(np.median(np.abs(f - pt - want)[g])))
        if i == 0: a = L.slid(d['tar']['V'], (v * (hb - ht)).astype(np.float32)); tell('slidz with one move for all layers is slid (%.1e)' % np.abs(slidz(d['tar']['V'], np.repeat((v * (hb - ht))[None], 16, 0).astype(np.float32)) - a).max(), np.abs(slidz(d['tar']['V'], np.repeat((v * (hb - ht))[None], 16, 0).astype(np.float32)) - a).max() < 1e-2)
        if i == 4: break
    print('   face found off the wanted height by (median, layers):', {k: round(float(np.mean(e)), 2) for k, e in E.items()}); tell('every arm has its height', max(np.mean(e) for e in E.values()) < .3); n = 24; w = np.repeat(np.arange(5), 5)[:n]
    for want, up in (('A QUARTER IS ENOUGH | ANY SURGERY', dict(A25=1.5, A50=1.7, OM=1.7, NO=1.7, L0=1.5, SKN=1.6, INN=1.6)), ('EVEN A HALF IS NOT ENOUGH | IT TAKES REAL', dict(OM=1.7, SKN=1.6)), ('A HALF IS ENOUGH, a quarter is not | NOT EVEN', dict(A50=1.6, L0=1.6, INN=1.6)), ('NO WORD', dict(BK=1.))): t = {a: r.normal(0, .2, n) + up.get(a, {'RB': 1.8}.get(a, 0)) for a in ARMS + ('RB', 'bare')}; g = say(count(t, w)); tell(f'planted "{want}": {g}', want in g)
    print('DOSE5 TEST', 'PASS' if not bad else f'{bad} FAIL'); sys.exit(1 if bad else 0)
if __name__ == '__main__': dict(cut=cut, word=word, test=test)[sys.argv[1]](*sys.argv[2:])
