""""""
import sys; mode = sys.argv[1]; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink9 as I, cpaint as CP, hashlib, time, glob
ARMS = ['real', 'near', 'far1', 'far2', 'own', 'own_t', 'flat', 'flat_t', 'smooth', 'smooth_t', 'fine', 'fine_t', 'other', 'other_t', 'paint3', 'look139']; c = slice(16, 112); fn = lambda f: f'{HERE}/out/T11_B_{f}.json'
OUT = f'{HERE}/out/SEE_%s_%s.npz'; QN = 100
def donors(S, i):
    g = np.random.default_rng([900085, int(i)]); J = [j for j in g.permutation(S.n) if S.place[j] != S.place[i]][:60]; K = (S.sd[i] <= 0) & BOX; cov = [((S.sd[j] <= 0) & K).sum() / K.sum() for j in J]; b = int(np.argmax(cov)); return J[b], cov[b]
def crops(S, i, q, t139):
    A = S.x(i).astype(np.float32); X = np.moveaxis(A, 1, -1); L, H, F = X[0], X[1], X[2]; sd = S.sd[i]; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; k = core(sd); G4 = lambda a: CP.G(a, 4.); mn = lambda a: (a[k].mean(0) - H[k].mean(0))[None, None]
    j, cov = donors(S, i); D = np.moveaxis(S.x(j).astype(np.float32), 1, -1); K = (sd <= 0) & BOX; Kc = K & (S.sd[j] <= 0); wo = np.interp(np.maximum(sd, S.sd[j]), (0, 6), (1, 0)).astype(np.float32)[..., None]
    t, d = q['0' if S.fit[i] else '1']; sp = t['spread']; z = np.random.default_rng([900060, ord('B'), int(i)]).standard_normal(4); ln = lambda n, v: float(np.exp(sp.get(n, 0.) * v - .5 * sp.get(n, 0.) ** 2)); ch = I.look(H, np.interp(sd, d['wf_px'], d['wf_w']).astype(np.float32), np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32), d, t['p'], t['q'], t['r'], np.asarray(t['b'], np.float32) + sp.get('b', 0.) * z[3], ln('F', z[0]), ln('d', z[1]), sp.get('z', 0.) * z[2])
    l9 = np.moveaxis(I.paint(np.moveaxis(H, -1, 0), sd <= 0, (sd < 11) * 1., 8, 1., 900000 + int(i), *t139), 0, -1); P = lambda Z: H + w * (Z - H)
    V = [L, H, F, X[3], P(L), P(F), H + w * mn(L), H + w * mn(F), H + w * (G4(L) - G4(H)), H + w * (G4(F) - G4(H)), H + w * ((L - G4(L)) - (H - G4(H))), H + w * ((F - G4(F)) - (H - G4(H))), H + wo * (D[0] - H), H + wo * (D[2] - H), H + 3 * ch, H + l9]
    V = np.stack(V); V[4:] = np.where(H[None] == 0, 0, V[4:]); return np.moveaxis(np.clip(np.rint(V), 0, 255), -1, 1), K, Kc, cov          # empty px of the host stay empty in every made crop
def tabs(): return {f: I.table(fn(f), hashlib.md5(open(fn(f), 'rb').read()).hexdigest()) for f in '01'}, (f'{HERE}/INK139_B.json', '43e292bab5bd6de4d4f2a6f83f1ddbe4')
def order(S):
    Z = np.load(f'{C2.OUT}/FM_B.npz'); st = dict(zip(Z['win'].astype(str), Z['st'])); return np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st]), st
def run(seed, ch, model=None, tag=None):
    import torch, proof as P; torch.set_num_threads(1); t0 = time.time(); m, px = (model, None) if model else P.reader(seed); S = Side('B'); J, st = order(S); J = J[40 * ch:40 * ch + 40] if model is None else J[:3]; q, t139 = tabs(); R, RC, CV = [], [], []; qs = np.linspace(.005, .995, QN)
    for i in J:
        V, K, Kc, cov = crops(S, i, q, t139); a, b = st[S.win[i]]; V = V[:, :, c, c]; K, Kc = K[c, c], Kc[c, c]; o = []
        with torch.no_grad():
            for j in range(0, len(V), 2):
                p = torch.sigmoid(m((torch.from_numpy(V[j:j + 2]).float() - float(a)) / float(b))).numpy(); o += [(u if model else px.smooth(u)).astype(np.float32) for u in p]
        R.append([np.quantile(p[K], qs) for p in o]); RC.append([np.quantile(p[Kc], qs) if Kc.sum() >= 40 else np.full(QN, np.nan) for p in o]); CV.append(cov)
    if model: return np.array(R)
    import resource; np.savez(OUT % (seed, ch), r=np.array(R, np.float32), rc=np.array(RC, np.float32), cov=np.array(CV), idx=J, place=S.place[J]); print(seed, ch, len(J), f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def report(E, EC, cov, pl):
    from read_clear import Boot
    B = Boot(pl); a = {n: k for k, n in enumerate(ARMS)}; e, ec = E.mean(0), EC.mean(0); f = lambda v, b=B: '%+.3f [%+.3f, %+.3f]' % b(v)[:3]; real = e[:, 0] - e[:, 1]; r0 = B(real); tw = B(e[:, a['own_t']] - e[:, 1]); ok = r0[1] > 0 and tw[2] < .25 * r0[0]; print('letters', len(pl), 'places', len(set(pl)), '| real - near', f(real), '| own twin - near', f(e[:, a['own_t']] - e[:, 1]), '| CONTROLS', 'pass' if ok else 'FAIL: NO WORD'); W = B.W
    def line(n, v, re, W):
        s = (W @ v) / (W @ re); m = v.mean() / re.mean(); lo, hi = np.quantile(s, (.025, .975)); w = 'CARRIES IT' if m >= .5 and lo > .25 else "DOESN'T" if hi < .25 else 'UNCLEAR'; print(f'{n:34s} {f(v, Boot0)} | share of real {m:.2f} [{lo:.2f}, {hi:.2f}] | {w if ok else "NO WORD"}'); return w
    Boot0 = B
    for n in ('own', 'flat', 'smooth', 'fine'): line(n + ' - twin', e[:, a[n]] - e[:, a[n + '_t']], real, W)
    for n in ('paint3', 'look139'): line(n + ' - near', e[:, a[n]] - e[:, 1], real, W)
    k = (cov >= .5) & np.isfinite(ec).all(1); Boot0 = Boot(pl[k]); rc = (ec[:, 0] - ec[:, 1])[k]; print(f'on the covered px, {k.sum()} letters, median cover {np.median(cov[k]):.2f}: real - near', f(rc, Boot0))
    for n in ('other', 'own'): line(n + ' - twin, covered px', (ec[:, a[n]] - ec[:, a[n + '_t']])[k], rc, Boot0.W)
    print('each arm - near, per reader:'); [print(f'  {n:9s}', ' '.join('%+.3f' % (E[s][:, j] - E[s][:, 1]).mean() for s in range(len(E)))) for n, j in a.items() if n != 'near']
def rank(r, pool): return (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool)
def read():
    E, EC = [], []
    for s in (511, 512, 513):
        f = [OUT % (s, k) for k in range(3)]; all(os.path.exists(g) for g in f) or sys.exit(f'reader {s}: pieces missing'); p = [np.load(g) for g in f]; r, rc = (np.concatenate([g[k] for g in p]) for k in ('r', 'rc')); len(r) == 120 or sys.exit('not 120 letters'); pl, cov = (np.concatenate([g[k] for g in p]) for k in ('place', 'cov')); pool = np.sort(r[:, 1:4].ravel()); E.append(rank(r, pool)); q = np.where(np.isfinite(rc), rc, 0); v = rank(q, pool); v[~np.isfinite(rc).all(-1)] = np.nan; EC.append(v)
    report(np.array(E), np.array(EC), cov, pl)
def test():
    import torch; S = Side('B'); q, t139 = tabs(); J, st = order(S); ok = []
    for i in J[:4]: V, K, Kc, cov = crops(S, i, q, t139); sd = S.sd[i]; A = S.x(i); far = sd >= 11; ok += [np.array_equal(V[:4].astype(np.uint8), A), all(np.array_equal(v[:, far], A[1][:, far]) for v in V[4:]), all((v[A[1] == 0] == 0).all() for v in V[4:]), abs(V[4][:, sd <= -1] - np.where(A[1] == 0, 0, A[0])[:, sd <= -1]).max() == 0, S.place[donors(S, i)[0]] != S.place[i], abs(V[12][:, Kc] - np.where(A[1] == 0, 0, S.x(donors(S, i)[0])[0])[:, Kc]).max() == 0]
    print('PASS' if all(ok) else 'FAIL', 'crops: arms as filed, nothing beyond 11 px, empty stays empty, own = the letter inside, donor from another place, its ink inside', len(ok)); m = lambda x: x[:, 9] * 0 + x[:, 9]; print('PASS' if run(0, 0, m).shape == (3, len(ARMS), QN) else 'FAIL', 'stand-in reader runs through all arms')
    g = np.random.default_rng(1); n = 120; pl = g.integers(0, 60, n).astype(str); base = g.normal(.5, .05, (3, n, len(ARMS))); a = {k: j for j, k in enumerate(ARMS)}
    for k, v in dict(real=.46, own=.40, fine=.30, smooth=.05, flat=.01, other=.35, paint3=.1).items(): base[:, :, a[k]] += v
    print('made-up answers planted: own .87, flat .02, smooth .11, fine .65, paint3 .22, look139 0, other .76'); report(base, base, np.full(n, .8), pl); base[:, :, a['own_t']] += .3; print('a twin that scores by itself must give NO WORD:'); report(base, base, np.full(n, .8), pl)
if __name__ == '__main__': dict(read=read, test=test)[mode]() if mode in ('read', 'test') else run(int(sys.argv[2]), int(sys.argv[3]))
