"""patch2.py (lab mark, the test page): OVER HOW LARGE A PATCH must real ink's columns be moved so that bare papyrus gives real ink's whole answer? PHerc 0139, winner's net. Laying as form3's COL (whole columns once along the smoothed faces, 13 depths, levels put right by depth), nothing else changed; the ladder: S0 this stroke's outline alone; S12 with 12 px round it; COL every labelled stroke of the crop with 12 px round it (the test page's .77 on look); ALL the whole crop. Noughts S0b, COLb, ALLb: a bare piece's columns moved over the same px.
  patch2.py test | cut | word"""
import sys, json, os, time; sys.path.insert(0, 'LABS/mark'); import form3 as F3, numpy as np; L, W, R, H, N, IN, edt, whole = F3.L, F3.W, F3.R, F3.H, F3.N, F3.IN, F3.edt, F3.whole
ARMS = ('S0', 'S12', 'COL', 'ALL', 'S0b', 'COLb', 'ALLb'); LADDER = ARMS[:4]; NOUGHT = dict(S0='S0b', S12='COLb', COL='COLb', ALL='ALLb'); SETS = ('look', 'say')
def masks(d): return dict(S0=W.soft(d['m']), S12=W.soft(edt(~d['m']) <= 12), COL=W.soft(L.wide(d)), ALL=np.ones((N, N), np.float32))
def arms(d):
    m = d['m']; I, t, B = d['ink'], d['tar'], d['bar']; near = (lambda k: k if k.mean() > .15 else whole)((d['lab'] == 0) & (edt(~m) > 3)); fi, ft, fb = R.read(I, near)[2], R.read(t, whole)[2], R.read(B, whole)[2]; lt = F3.level(t['V'], ft, whole); X, xl = F3.cols(I['V'], fi, ft), F3.level(I['V'], fi, near) - lt; Y, yl = F3.cols(B['V'], fb, ft), F3.level(B['V'], fb, whole) - lt; v = masks(d)
    return np.stack([F3.lay(t['V'], ft, X, xl, v[a]) if a in v else F3.lay(t['V'], ft, Y, yl, v[a[:-1]]) for a in ARMS]), ft
def cut():
    t = time.time(); X, M, who, grain = [], [], [], []
    for s in SETS:
        for i, d in enumerate(L.full(s)):
            a, ft = arms(d); X.append(a); M.append(d['m']); who.append((s, i)); near = (d['lab'] == 0) & (edt(~d['m']) > 3); k = edt(d['m']) > 2; g = lambda V, f: R.read(dict(V=V, f=f, ok=np.ones((N, N), bool)), whole)[1][:, k].std(1); g0 = R.read(d['ink'], near if near.mean() > .15 else whole)[1][:, k].std(1); grain.append(g(a[2], ft) / g0)
    X = np.array(X); f = f'{H}/CUT_patch'; assert X.shape == (63, len(ARMS), 16, N, N), X.shape; np.savez_compressed(f + '.tmp.npz', X=X, M=np.array(M), arms=np.array(ARMS), set=np.array([w[0] for w in who]), scroll='PHerc 0139'); os.replace(f + '.tmp.npz', f + '.npz'); G = np.median(grain, 0); old = np.load(f'{H}/CUT_form2_look.npz') if os.path.exists(f'{H}/CUT_form2_look.npz') else None; same = 'not looked at' if old is None else bool((old['X'][:, F3.ARMS.index('COL')] == X[:37, 2]).all() and (old['X'][:, F3.ARMS.index('COLb')] == X[:37, 5]).all()); print('PATCH CUT', X.shape, '; COL and COLb are the test page\'s to the last grey:', same, '; no net: strength of the fine greys inside the moved stroke over the real one\'s, by depth -4..+8:', ' '.join(f'{g:.2f}' for g in G), f'{time.time() - t:.0f} s')
def share(o, u, wind):
    n = len(u); r = np.random.default_rng(17).integers(0, n, (4000, n)); q = o[r].sum(1) / u[r].sum(1); return o.sum() / u.sum(), *np.percentile(q, (.5, 99.5)), [o[wind != w].sum() / u[wind != w].sum() for w in np.unique(wind)]
def choose(S):
    """on look: the smallest patch that brings .80 or more; if none does, the one that brings most"""
    good = [a for a in LADDER if S[a][0] >= .80]; return good[0] if good else max(LADDER, key=lambda a: S[a][0])
def say(v, b, gap):
    """v the chosen arm on say, b its nought, gap = arm less nought (value, low, high at 99 %, without each winding)"""
    if not (gap[1] > 0 and min(gap[3]) > 0): return 'NOT SHOWN'
    if abs(b[0]) >= .15: return 'THE LAYING ITSELF MOVES THE NET: NOT KNOWN'
    return 'THE WHOLE ANSWER OF REAL INK' if .80 <= v[0] <= 1.20 else 'HALF OR MORE, NOT THE WHOLE' if v[0] >= .50 else 'A PART'
def word():
    Z = np.load(f'{H}/CUT_patch.npz'); C = np.load(f'{H}/CARD_patch.npz'); assert str(C['cut']) == W.md5(f'{H}/CUT_patch.npz'), 'answers of another cut'; x = json.load(open(f'{H}/EXCLUDE.json')); q = json.load(open(f'{H}/PLACES.json')); pick = None
    for s in SETS:
        at = np.flatnonzero(Z['set'] == s); ok = [i for i, p in enumerate(q[s]) if p['name'] not in x]; assert len(at) == len(q[s]); real, bare = F3.answers(s); c = [edt(Z['M'][at[i]])[IN] > 2 for i in ok]; g = lambda A: np.array([A[i][m].mean() for i, m in zip(ok, c)]); re, ba = g(real), g(bare); P = C['p'][at]; o = {a: g(P[:, j]) - ba for j, a in enumerate(ARMS)}; u = re - ba; wind = np.array([q[s][i]['wind'] for i in ok]); print(f'{s}: {len(ok)} places. One = real ink over bare papyrus, {u.mean():+.2f} log odds; [99 % by places]')
        S = {a: share(o[a], u, wind) for a in (ARMS if s == 'look' else (pick, NOUGHT[pick]))}; [print('  %-5s %+.2f [%+.2f, %+.2f]  without any one winding %.2f to %.2f' % (a, *v[:3], min(v[3]), max(v[3]))) for a, v in S.items()]
        if s == 'look': pick = choose(S); print('  CHOSEN ON LOOK:', pick)
        else: gap = share(o[pick] - o[NOUGHT[pick]], u, wind); print('  less its nought %+.2f [%+.2f, %+.2f]' % gap[:3]); print('WORD (the test page, say, once):', pick, '=', say(S[pick], S[NOUGHT[pick]], gap))
def test():
    ok = []; chk = lambda n, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', n, flush=True)); d = next(iter(L.full('look'))); a, ft = arms(d); v = masks(d); chk('the ladder grows: every patch holds the one before', all((v[y] >= v[x] - 1e-6).all() for x, y in zip(LADDER, LADDER[1:]))); far = edt(~d['m']) > 12; chk('S0 leaves everything 12 px from the stroke as it was, ALL moves the whole crop', (a[0][:, far] == d['tar']['V'][:, far]).all() and (a[3] != d['tar']['V']).any(0).mean() > .95); t = d['tar']; b = F3.lay(t['V'], ft, F3.cols(t['V'], ft, ft), np.zeros(F3.NS), v['ALL']); chk('own columns laid back over the whole crop: not a bit changed', (b == t['V']).all())
    r = np.random.default_rng(0); u = r.uniform(1, 2, 24); w = np.repeat(np.arange(4), 6); s = lambda k: share(k * u + r.normal(0, .1, 24), u, w); n = share(r.normal(0, .1, 24), u, w); chk('words', [say(s(k), n, share(k * u + r.normal(0, .1, 24), u, w)) for k in (1., .6, .3, 0.)] == ['THE WHOLE ANSWER OF REAL INK', 'HALF OR MORE, NOT THE WHOLE', 'A PART', 'NOT SHOWN'] and say(s(1.), s(.3), s(.7)).startswith('THE LAYING')); chk('choose(): the smallest that reaches .80, else the largest', choose(dict(S0=(.3,), S12=(.82,), COL=(.77,), ALL=(1.,))) == 'S12' and choose(dict(S0=(.3,), S12=(.6,), COL=(.77,), ALL=(.7,))) == 'COL'); print('TEST', sum(ok), 'of', len(ok))
if __name__ == '__main__': dict(test=test, cut=cut, word=word)[sys.argv[1]]()
