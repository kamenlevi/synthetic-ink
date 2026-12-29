"""
Host = the letter's near bare spot; the change lies under the real letter's own outline, full inside, 0 at 6 px outside. Same letters, readers, score path as cuts.py f80eed1b, which is used unchanged."""
import sys; av = sys.argv[1:]; sys.argv = ['cuts', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]); BANDS4 = ('b0_2', 'b2_4', 'b4_8', 'b8_16'); STEP = (-20, -6, 6, 20); GAIN = (0, .5, 1.5, 2)
def probes(S, i, q):
    X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); L, N, F, G2 = X; sd = S.sd[i]; k = (sd <= 0) & BOX; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; O = dict(real=L, near=N, far1=F, far2=G2, own=N + w * (L - N), own_t=N + w * (F - N)); bd = lambda n: (lambda B: B - B[k].mean(0))(part(N, n, k))          # bd = a size band of the spot's own pattern without its mean over the stroke, so that no pattern arm moves the brightness
    for n, (a, b) in DEP.items():
        for s in STEP: e = np.zeros(17, np.float32); e[a:b] = s; O[f'{n}{s:+d}'] = N + w * e          # an even step in grey, one depth range
    for n in BANDS4: B = bd(n); O.update({f'{n}x{g}': N + w * (g - 1) * B for g in GAIN})          # one size band of the spot's own pattern, weaker or stronger, all layers
    for n, bb in (('under2', BANDS4[:1]), ('under4', BANDS4[:2]), ('under16', BANDS4)): O[f'neg_{n}'] = N - 2 * w * sum(bd(b_) for b_ in bb)          # the spot's own pattern turned negative, links between layers unchanged (lab learned3 03:00:17)
    ch = change9(S, i, N, q); t, d = q['0' if S.fit[i] else '1']; sp = t['spread']; z = np.random.default_rng([900060, ord('B'), int(i)]).standard_normal(4); fd = float(np.exp(sp.get('d', 0.) * z[1] - .5 * sp.get('d', 0.) ** 2)); br = np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32)[..., None] * d['d'] * fd * (N > 0); O.update({f'v9{n}x{m}': N + m * c_ for n, c_ in (('bright', br), ('detail', ch - br)) for m in (-10, -3, 10)})
    V = np.stack(list(O.values())); h = np.stack([L if n == 'real' else F if n == 'far1' else G2 if n == 'far2' else N for n in O]); return list(O), np.moveaxis(np.clip(np.rint(np.where(h == 0, 0, V)), 0, 255), -1, 1), k, ch, br
def run4(ch):
    import torch, proof as P, resource; torch.set_num_threads(1); t0 = time.time(); ms = {e: P.reader(e) for e in (511, 512, 513)}; S = side(); q = tabs(); J = S.J[40 * ch:40 * ch + 40]; A = {e: [] for e in ms}
    for i in J: names, V, k, _, _ = probes(S, i, q); [A[e].append(score(m, px.smooth, V, names, [], S.st[S.win[i]], k, k)) for e, (m, px) in ms.items()]
    for e in ms: f = f'{ROOT}/out/tmp_4_{e}_{ch}.npz'; np.savez(f, names=np.array(names), r=np.array([a[0] for a in A[e]], np.float32), logit=np.array([a[2] for a in A[e]]), idx=J, place=S.place[J]); os.replace(f, f'{ROOT}/out/R4_{e}_{ch}.npz')
    print('round 4 chunk', ch, len(J), 'letters', len(names), 'arms', f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def read4(Z=None):
    from read_clear import Boot; E = []
    for e in (511, 512, 513):
        if Z is None: f = [f'{ROOT}/out/R4_{e}_{c_}.npz' for c_ in range(3)]; all(map(os.path.exists, f)) or sys.exit('pieces missing'); p = [np.load(g) for g in f]; r, pl, n = np.concatenate([g['r'] for g in p]), np.concatenate([g['place'] for g in p]), [str(x) for x in p[0]['names']]
        else: n, r, pl = Z
        pool = np.sort(r[:, [n.index(x) for x in ('near', 'far1', 'far2')]].ravel()); E.append((np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); a = {x: j for j, x in enumerate(n)}; B = Boot(pl); ref = e[:, a['own']] - e[:, a['own_t']]; out = {}; sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); tw = sh(e[:, a['own_t']] - e[:, 1]); ctl = B(ref)[1] > 0 and -.25 < tw[1] and tw[2] < .25
    print('letters', len(pl), 'places', len(set(pl)), '| yardstick: real letter pasted on bare minus twin %+.3f [%+.3f, %+.3f]' % B(ref)[:3], '| twin, share %.2f [%.2f, %.2f]' % tw, '| CONTROLS', 'PASS' if ctl else 'FAIL: NO WORDS')
    for x in n:
        if x in ('real', 'near', 'far1', 'far2', 'own', 'own_t'): continue
        v = e[:, a[x]] - e[:, 1]; m, lo, hi = sh(v); out[x] = 'NO WORD' if not ctl else 'LOOKS LIKE INK' if lo > .25 else 'LOOKS LESS LIKE INK' if hi < -.1 else 'NOTHING MUCH' if hi < .25 and lo > -.25 else 'UNCLEAR'; print(f'{x:14s} %+.3f [%+.3f, %+.3f] | share {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | readers ' % B(v)[:3] + ' '.join('%+.3f' % (q_[:, a[x]] - q_[:, 1]).mean() for q_ in E) + f' | {out[x]}')
    return ctl, out
def natural(n=120):
    """printed beside the table: how much real letters differ from their own near bare spot in the same quantities, no reader"""
    S = side(); D = {a: [] for a in (*DEP, *BANDS4)}
    for i in S.J[:n]:
        L, N = np.moveaxis(S.x(i).astype(np.float32), 1, -1)[:2]; k = (S.sd[i] <= 0) & BOX; [D[a].append(L[k][:, x:y].mean() - N[k][:, x:y].mean()) for a, (x, y) in DEP.items()]; [D[b].append(part(L, b, k)[k].std() / part(N, b, k)[k].std()) for b in BANDS4]
    print('REAL letters against their near bare spot, 5 / 50 / 95 % of letters:'); [print(f'  {a:7s}', *np.round(np.quantile(v, (.05, .5, .95)), 2), 'grey brighter' if a in DEP else 'x the pattern strength') for a, v in D.items()]; return D
def test4():
    S = side(); q = tabs(); ok = []
    for i in S.J[:2]:
        n, V, k, ch, br = probes(S, i, q); D = {a: v.astype(float) for a, v in zip(n, V)}; A = S.x(i).astype(float); N = A[1]; sd = S.sd[i]; ins = sd <= 0; far = sd >= 6; fr = lambda a: (D[a] > 0) & (D[a] < 255) & (N > 0); d = lambda a: D[a] - N
        ok += [('nothing beyond 6 px (version 9 arms: 11)', all((D[a][:, far if not a.startswith('v9') else sd >= 11] == N[:, far if not a.startswith('v9') else sd >= 11]).all() for a in n[4:])), ('a step moves its own layers by its own grey, no other', all(abs(d(f'{a}{s:+d}')[l][ins & fr(f'{a}{s:+d}')[l]] - (s if DEP[a][0] <= l < DEP[a][1] else 0)).max() <= .5 for a in DEP for s in STEP for l in range(17))), ('bright + detail = all of version 9', abs((d('v9brightx10') + d('v9detailx10')) - np.moveaxis(10 * ch, -1, 0))[fr('v9brightx10') & fr('v9detailx10')].max() <= 1.01), ('v9 brightness arm is even inside the core', br[(sd <= -12)].std(0).max() < 1.5)]
        f = lambda a: np.moveaxis(D[a].astype(np.float32), 0, -1); g = lambda y: np.sqrt((part(y, 'b0_2', k)[k] ** 2).mean()); r = [g(f(f'b0_2x{m}')) / g(f('near')) for m in GAIN]; ok.append((f'fine band x 0, .5, 1.5, 2 gives {np.round(r, 2)} of its strength', r[0] < .5 and r[0] < r[1] < 1 < r[2] < r[3]))
        u, v = [part(f(a), 'b0_2', k)[k].ravel() for a in ('neg_under2', 'near')]; ok += [('negative: the fine pattern comes back with the other sign, at least 60 % of its strength', np.corrcoef(u, v)[0, 1] < -.6 and u.std() > .6 * v.std()), ('no pattern arm moves the stroke mean of any layer by more than 1.5 grey', max(abs(f(a)[k].mean(0) - f('near')[k].mean(0)).max() for a in n if a[:4] == 'neg_' or a[0] == 'b') < 1.5)]
    g = np.random.default_rng(1); r = np.clip(g.normal(.5, .05, (120, len(n), 100)), 0, 1); [r.__setitem__((slice(None), n.index(a)), r[:, n.index(a)] + v) for a, v in (('own', .35), ('real', .4), ('d8_10-20', .2), ('b0_2x2', -.15))]; c_, o = read4((n, r, np.array([f'p{j % 40}' for j in range(120)]))); ok.append(('planted answers come back', bool(c_) and o['d8_10-20'] == 'LOOKS LIKE INK' and o['b0_2x2'] == 'LOOKS LESS LIKE INK' and o['d0_3+6'] == 'NOTHING MUCH')); D = natural(3); ok.append(('real against bare is printed for every quantity', len(D) == 9 and all(np.isfinite(v).all() for v in D.values()))); ag = {}; [ag.setdefault(a, []).append(bool(b)) for a, b in ok]; [print('PASS' if all(b) else 'FAIL', a, len(b)) for a, b in ag.items()]; print(len(n), 'arms'); sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test4() if av[0] == 'test' else (read4(), natural()) if av[0] == 'read' else run4(int(av[1]))
