"""form.py (lab mark, the test page): WHICH FEATURE of a laid-in piece of real ink carries the winner's net's answer? Everything lies on the same bare target as twins.py's arms, with the same outline, bare piece and levels; only one feature of the ink piece is changed at a time.
  form.py cut look|say    -> CUT_form_<set>.npz (read by twins.py card form_look|form_say)
  form.py word look|say   the count of the test page
  form.py test            every change does what its name says, and nothing else (no net)"""
import sys, json, time, twins as W, numpy as np; H, N, K, U = W.H, W.N, W.K, W.U
ARMS = ('I', 'B', 'SL', 'SC', 'CF', 'CD', 'RK', 'RB', 'D-1', 'D0', 'D1', 'D2', 'LV', 'LF', 'BL', 'BT'); STEP = json.load(open(f'{H}/STEP.json'))['step'] if W.os.path.exists(f'{H}/STEP.json') else None; CUTS = ('SL', 'SC', 'CF', 'CD')
def slide(F, s):
    """every depth moved sideways by its own s[k] = (y, x) px (wrapped round the window)"""
    return np.stack([np.roll(F[k], s[k], (0, 1)) for k in range(K)])
def move(F, q):
    """one picture moved by q = (y, x) px, parts of a px too (wrapped)"""
    return np.fft.irfft2(np.fft.rfft2(F) * np.exp(-2j * np.pi * (W.FY * q[0] + W.FX * q[1])), s=F.shape).astype(np.float32)
def band(F): q = np.fft.rfft2(F); return np.fft.irfft2(q * ((W.FR > 1 / 11) & (W.FR <= 1 / 5)), s=F.shape[-2:])
def link(F, m, a=2, b=3): x, y = (band(F[k])[m] for k in (a, b)); return float(np.corrcoef(x, y)[0, 1])          # 2, 3 = depths 0 and +1 px, waves 5 to 11 px
def way(i): t = np.random.default_rng(500 + i).uniform(0, 2 * np.pi); return np.array([np.sin(t), np.cos(t)])
def step():
    """how far must bare papyrus' outer depths slide so that the link 0/+1 falls as much as under ink? look pieces only, no net"""
    D = list(places('look')); L = {q: np.mean([link(np.stack([move(d['bar']['fine'][k], q * way(i)) if W.U[k] < .5 else d['bar']['fine'][k] for k in range(K)]), d['m']) for i, d in enumerate(D)]) for q in (0, .5, 1, 1.5, 2, 3, 9)}; ink = np.mean([link(d['ink']['fine'], d['m']) for d in D]); tar = np.mean([link(d['tar']['fine'], d['m']) for d in D]); want = .165; q = np.array([k for k in L if k <= 3]); fall = np.array([L[0] - L[k] for k in q]); best = float(np.interp(want, fall, q)); print('link 0/+1 of the bare pieces, outer depths slid by px:', {k: round(v, 3) for k, v in L.items()}, f'| ink pieces {ink:.3f}, targets {tar:.3f} | a fall of {want} needs {best:.2f} px'); json.dump(dict(step=best, want=want, links={str(k): v for k, v in L.items()}, ink=ink, targets=tar), open(f'{H}/STEP.json', 'w'))
def rank(F, G, m):
    """F keeps its order of dark and bright, its values become G's (both inside m, depth by depth); outside m by the same table"""
    o = np.empty_like(F)
    for k in range(K): a, b = np.sort(F[k][m]), np.sort(G[k][m]); o[k] = np.interp(F[k], a, b)
    return o
def places(name):
    for q in json.load(open(f'{H}/PLACES.json'))[name]:
        v = np.load(f'{W.A}/{q["pack"]}/v.npy', mmap_mode='r'); box = lambda a, c: np.asarray(v[q['w']][:16, a:a + N, c:c + N]); m = np.zeros((N, N), bool); m[16:112, 16:112] = np.load(f'{W.T}/{q["src"]}_m.npz')['m'][q['row']] == 1; lab = np.asarray(np.load(f'{W.L}/{q["pack"]}_b.npy', mmap_mode='r')[q['w']][q['y']:q['y'] + N, q['x']:q['x'] + N]); near = (lab == 0) & (W.edt(lab != 1) > 9); d = dict(m=m, lab=lab, near=near if near.sum() > 600 else ~m)
        for k, (a, c) in (('ink', (q['y'], q['x'])), ('tar', q['target'][:2]), ('bar', q['bare'][:2])): V = box(a, c); f, _ = W.face(V); S = W.sheet(V, f); s, h = W.split(S); d[k] = dict(V=V, f=f, S=S, slow=s, fine=h)
        yield d
def shifts(i, r=9): t = np.random.default_rng(500 + i).uniform(0, 2 * np.pi); return [(int(round(r * np.sin(t + 2 * np.pi * k * 2 / 5))), int(round(r * np.cos(t + 2 * np.pi * k * 2 / 5)))) for k in range(K)]      # neighbouring depths end 17 px apart
def arms(d, i):
    m = d['m']; w = W.soft(m); I, t, B = d['ink'], d['tar'], d['bar']; one = np.ones((N, N)); lev = lambda Q, k: W.level(Q['S'], k)[:, None, None]; si, sb = I['slow'] - lev(I, d['near']), B['slow'] - lev(B, one); lt = lev(t, one); put = lambda Q, f: W.lay(t['V'], t['f'], lt + Q, W.soft(f) if f is not None else w); s = shifts(i); fi, fb = I['fine'], B['fine']; mean = W.level(si, m)[:, None, None] * one; pick = lambda u: (np.abs(U - u) < .5).astype(np.float32)[:, None, None]
    flat = sb - W.level(sb, m)[:, None, None]; off = lambda lim: [s[2] if u < lim else (0, 0) for u in U]; small = np.stack([move(fb[k], STEP * way(i)) if U[k] < .5 else fb[k] for k in range(K)])
    a = dict(I=put(si + fi, None), B=put(sb + fb, None), SL=put(si + slide(fi, s), None), SC=put(si + slide(fi, [s[2]] * K), None), RK=put(si + rank(fi, fb, m), None), RB=put(sb + rank(fb, fi, m), None), LV=put(mean + flat + fb, None), LF=put(mean + flat + fi, None), CF=put(si + slide(fi, off(.5)), None), CD=put(si + slide(fi, off(1.5)), None), BL=put(sb + small, None), BT=put(sb + slide(fb, off(.5)), None))
    for u in (-1, 0, 1, 2): a[f'D{u}'] = put(sb + fb + pick(u) * (si + fi - sb - fb), None)
    return np.stack([a[k] for k in ARMS])
# what stands for the ink piece after a slide: only px that ink's own outline still covers at every depth
def cover(m, i): s = shifts(i); return m & np.logical_and.reduce([np.roll(m, q, (0, 1)) for q in s])
def cut(name):
    t = time.time(); D = list(places(name)); X = np.stack([arms(d, i) for i, d in enumerate(D)]); M = np.stack([np.stack([d['m'], cover(d['m'], i), d['m']]) for i, d in enumerate(D)]); f = f'{H}/CUT_form_{name}'; np.savez(f + '.tmp.npz', X=X, M=M, arms=np.array(ARMS), scroll='PHerc 0139'); W.os.replace(f + '.tmp.npz', f + '.npz'); print('form', name, X.shape, 'px left for the slid arms', [int((W.edt(q[1]) > 2).sum()) for q in M], f'{time.time() - t:.0f} s')
WORDS = dict(SL='  print only: ink, every depth slid', SC='  control: ink slid as a whole', RK="ink with bare papyrus's grey values", CF='ink, cut and slid AT THE FACE (0 | +1 px)', CD='  control: ink, cut and slid deeper (+1 | +2)', RB="bare papyrus with ink's grey values", LV="bare papyrus at ink's brightness", LF="ink's fine part at ink's brightness", BL='bare papyrus, link at the face as weak as ink', BT='  print only: bare papyrus, that link broken', **{f'D{u}': f'ink only {u} px inside the face' for u in (-1, 0, 1, 2)}); TAKE, GIVE = ('CF', 'RK'), ('RB', 'LV', 'BL', 'D-1', 'D0', 'D1', 'D2')
def count(o, wind):
    """o[arm] -> means inside the outline, one a place -> share of G with its 99 % range by places, how many places, and whether it keeps its side of .5 with any one winding left out"""
    n = len(o['I']); r = np.random.default_rng(9).integers(0, n, (4000, n)); S = {}
    for a in ARMS[2:]:
        g, d = (o['Is'] - o['Bs'], o[a + 's'] - o['Bs']) if a in CUTS else (o['I'] - o['B'], o[a] - o['B']); k = np.isfinite(g) & np.isfinite(d); g, d = np.where(k, g, np.nan), np.where(k, d, np.nan); S[a] = (np.nanmean(d) / np.nanmean(g), *np.nanpercentile(np.nanmean(d[r], 1) / np.nanmean(g[r], 1), (.5, 99.5)), int(k.sum())); e = [np.nanmean(d[wind != u]) / np.nanmean(g[wind != u]) for u in np.unique(wind)]; S[a] += (len({v > .5 for v in e}) == 1,)
    return S
def word(name):
    Z = np.load(f'{H}/CUT_form_{name}.npz'); R = np.load(f'{H}/CARD_form_{name}.npz'); assert str(R['cut']) == W.md5(f'{H}/CUT_form_{name}.npz'), 'answers of another cut'; x = json.load(open(f'{H}/EXCLUDE.json')); q = json.load(open(f'{H}/PLACES.json'))[name]; R = R['p']; s = np.s_[16:112, 16:112]; o = {a + e: [] for a in ARMS for e in ('', 's')}
    for i, p in enumerate(q):
        if p['name'] in x: continue
        a, b = (W.edt(Z['M'][i][k][s]) > 2 for k in (0, 1))
        for j, n in enumerate(ARMS): o[n].append(R[i, j][a].mean()); o[n + 's'].append(R[i, j][b].mean() if b.sum() > 150 else np.nan)
    o = {k: np.array(v) for k, v in o.items()}; S = count(o, np.array([p['wind'] for p in q if p['name'] not in x])); print(f'{name}: {len(o["I"])} places; G = ink piece less bare piece {(o["I"] - o["B"]).mean():+.2f} log odds; shares of G [99 % by places]'); [print('  %-42s %+.2f [%+.2f, %+.2f] %d places%s' % (WORDS[a], *S[a][:4], '' if S[a][4] else ', NOT with every winding left out')) for a in ARMS[2:]]
    print('  WORD:', say(S), '(look: not a proof)' if name == 'look' else ''); return S
def say(S):
    lo, hi = lambda a: S[a][1] > .5 and S[a][4], lambda a: S[a][2] < .5 and S[a][4]; face = 'AT THE FACE' if hi('CF') and lo('CD') else 'NET DISLIKES BROKEN SHEETS' if hi('CF') and hi('CD') else 'NO' if lo('CF') else '?'; weak = lo('BL')
    t = {('AT THE FACE', True): 'THE LINK: A CONTRADICTION, no word on it', ('AT THE FACE', False): 'THE LINK: THE NET NEEDS IT WHOLE AT THE FACE, its weakness under ink is not the mark', ('NO', True): 'THE LINK: ITS WEAKNESS IS THE MARK', ('NO', False): 'THE LINK: NOT IT'}.get((face, weak), 'THE LINK: ' + ('THE NET DISLIKES BROKEN SHEETS, no word about ink' if face.startswith('NET') else 'UNDECIDED') + (', though a weak link alone is enough' if weak else ''))
    return t + ' | GREY VALUES: ' + ('NEEDED' if hi('RK') else 'not needed' if lo('RK') else '?') + ' | ENOUGH ALONE: ' + (', '.join(WORDS[a] for a in GIVE if lo(a)) or 'nothing shown')
def test():
    bad = 0; r = np.random.default_rng(2); m = np.zeros((N, N), bool); m[30:98, 34:94] = 1
    def tell(t, k): nonlocal bad; bad += not k; print('PASS' if k else 'FAIL', t)
    F = np.stack([W.g(q.astype(np.float32), 1.6) for q in r.standard_normal((K, N, N))]) * 40; F = .8 * F.mean(0) * 2 + .5 * F; G = np.stack([W.g(q.astype(np.float32), 1.6) for q in r.exponential(1, (K, N, N))]) * 60; G -= G.mean(); lk = lambda Q, a, b: np.corrcoef(Q[a][m], Q[b][m])[0, 1]; s = shifts(3); Q = slide(F, s); tell(f'sliding breaks the link of neighbouring depths ({lk(F, 2, 3):.2f} -> {max(abs(lk(Q, k, k + 1)) for k in range(K - 1)):.2f}), keeps every depth as it is', max(abs(lk(Q, k, k + 1)) for k in range(K - 1)) < .25 and all(np.allclose(np.sort(Q[k].ravel()), np.sort(F[k].ravel())) for k in range(K))); Q = slide(F, [s[2]] * K); tell('the control slide keeps the link', abs(lk(Q, 2, 3) - lk(F, 2, 3)) < .1)
    Q = rank(F, G, m); sk = lambda q: float((((q - q.mean()) / q.std()) ** 3).mean()); tell(f'grey values are the other piece\'s (skew {sk(F[2][m]):.2f} -> {sk(Q[2][m]):.2f}, wanted {sk(G[2][m]):.2f}), the order stays', abs(sk(Q[2][m]) - sk(G[2][m])) < .02 and (np.argsort(Q[2][m], kind='stable') == np.argsort(F[2][m], kind='stable')).mean() > .99)
    Q = np.stack([move(F[k], (1.5, -.7)) for k in range(K)]); tell('moving by parts of a px and back changes nothing (%.1e)' % np.abs(np.stack([move(q, (-1.5, .7)) for q in Q]) - F).max(), np.abs(np.stack([move(q, (-1.5, .7)) for q in Q]) - F).max() < .5)
    n = 24; w = np.repeat(np.arange(5), 5)[:n]
    for want, up in (('ITS WEAKNESS IS THE MARK', dict(SC=1.9, CF=1.9, CD=1.9, RK=1.9, BL=1.8)), ('NEEDS IT WHOLE AT THE FACE', dict(SC=1.9, CF=.1, CD=1.9, RK=1.9)), ('DISLIKES BROKEN SHEETS', dict(SC=1.9, CF=.1, CD=.1, RK=1.9)), ('A CONTRADICTION', dict(SC=1.9, CF=.1, CD=1.9, RK=1.9, BL=1.8)), ('NOT IT', dict(SC=1.9, CF=1.9, CD=1.9, RK=.1, D0=1.8))):
        t = {a + e: r.normal(0, .3, n) + {'I': 2.}.get(a, up.get(a, 0)) for a in ARMS for e in ('', 's')}; g = say(count(t, w)); tell(f'planted "{want}" comes out: {g[:150]}', want in g and ('NEEDED' in g) == (up['RK'] < 1) and (WORDS['D0'] in g) == ('D0' in up))
    print('FORM TEST', 'PASS' if not bad else f'{bad} FAIL'); sys.exit(1 if bad else 0)
if __name__ == '__main__': dict(cut=cut, word=word, test=test, step=step)[sys.argv[1]](*sys.argv[2:])
