""""""
import sys, hashlib; PF = 'LABS/seen/code/probe.py'; _s = open(PF).read(); assert hashlib.md5(_s.encode()).hexdigest() == 'ec49ee2d331850a3927b0580661a69bc'
exec(_s.rsplit('if __name__ ==', 1)[0].replace('R4_', 'R8_').replace('tmp_4_', 'tmp_8_').replace('round 4', 'round 8')); ARMS = ('rev', 'revfine', 'revcoarse', 'revmid', 'swap2', 'mix', 'profile', 'revkeep', 'slide1', 'slide2', 'shear', 'same9', 'only9'); SW = np.array([l ^ 1 if (l ^ 1) < 17 else l for l in range(17)]); MID = np.r_[0:4, 13:3:-1, 14:17]
def roll(X, s): return np.stack([np.roll(np.pad(X[..., l], 16, mode='reflect'), (int(s[l, 0]), int(s[l, 1])), (0, 1))[16:-16, 16:-16] for l in range(17)], -1)
def change(Z, H, a, i, k):
    """one arm applied to a piece Z (128, 128, 17); H = the host. The draws depend on the letter only, so letter and twin get the same"""
    fine = part(Z, 'b0_2', k); sd = fine[k].std(0) + 1e-3; g = np.random.default_rng([900080, int(i)]); s = g.standard_normal((17, 2)); s = (s - s.mean(0)) / s.std(0); pm = g.permutation(17); lin = (np.arange(17) - 8) / 2 if g.random() < .5 else (8 - np.arange(17)) / 2
    if a == 'rev': return Z[..., ::-1]
    if a == 'revfine': return Z - fine + fine[..., ::-1]
    if a == 'revcoarse': return (Z - fine)[..., ::-1] + fine
    if a == 'revmid': return Z[..., MID]
    if a == 'swap2': return Z[..., SW]
    if a == 'mix': return Z[..., pm]
    if a == 'profile': return Z + fine * (sd[::-1] / sd - 1)
    if a == 'revkeep': return Z[..., ::-1] + fine[..., ::-1] * (sd / sd[::-1] - 1)
    if a in ('slide1', 'slide2'): return roll(Z, np.rint(s * int(a[-1])))
    if a == 'shear': return roll(Z, np.stack([np.rint(lin), 0 * lin], 1) if g.random() < .5 else np.stack([0 * lin, np.rint(lin)], 1))
    if a == 'same9': return np.repeat(Z[..., 9:10], 17, -1)
    if a == 'only9': o = H.copy(); o[..., 9] = Z[..., 9]; return o
def probes(S, i, q):
    X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); L, N, F, G2 = X; sd = S.sd[i]; k = (sd <= 0) & BOX; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; O = dict(real=L, near=N, far1=F, far2=G2, own=N + w * (L - N), own_t=N + w * (F - N))
    for a in ARMS: O[a], O[f'{a}_t'] = N + w * (change(L, N, a, i, k) - N), N + w * (change(F, N, a, i, k) - N)
    V = np.stack(list(O.values())); h = np.stack([L if n == 'real' else F if n == 'far1' else G2 if n == 'far2' else N for n in O]); return list(O), np.moveaxis(np.clip(np.rint(np.where(h == 0, 0, V)), 0, 255), -1, 1), k, None, None
def read8(Z=None, back=.0337):
    from read_clear import Boot; E = []
    for e in (511, 512, 513):
        if Z is None: f = [f'{ROOT}/out/R8_{e}_{c_}.npz' for c_ in range(3)]; all(map(os.path.exists, f)) or sys.exit('pieces missing'); p = [np.load(g) for g in f]; r, pl, n = np.concatenate([g['r'] for g in p]), np.concatenate([g['place'] for g in p]), [str(x) for x in p[0]['names']]
        else: n, r, pl = Z
        pool = np.sort(r[:, [n.index(x) for x in ('near', 'far1', 'far2')]].ravel()); E.append((np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); a_ = {x: j for j, x in enumerate(n)}; B = Boot(pl); d = lambda x, y, q=e: q[:, a_[x]] - q[:, a_[y]]; ref = d('own', 'own_t'); sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); rv = d('rev', 'rev_t').mean(); ctl = B(ref)[1] > 0 and abs(rv - back) <= .02; out = {}
    print('letters', len(pl), 'places', len(set(pl)), '| pasted letter minus twin %+.3f [%+.3f, %+.3f]' % B(ref)[:3], f'| rev comes back as {rv:+.4f}, round 2 had {back:+.4f} | CONTROLS', 'PASS' if ctl else 'FAIL: NO WORDS')
    for x in ARMS: v = d(x, x + '_t'); m, lo, hi = sh(v); t = sh(d(x + '_t', 'near')); out[x] = 'NO WORD' if not ctl else 'NO WORD: its twin moves' if t[1] < -.25 or t[2] > .25 else 'KEEPS IT' if lo > .75 else 'LOSES IT' if hi < .5 else 'PART'; print(f'  {x:10s} %+.3f [%+.3f, %+.3f]' % B(v)[:3] + f' | share {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | readers ' + ' '.join('%+.3f' % d(x, x + '_t', q).mean() for q in E) + ' | twin alone %+.2f [%+.2f, %+.2f]' % t + f' | {out[x]}')
    return ctl, out
def test8():
    S = side(); ok = []; q = tabs()
    for i in S.J[:3]:
        n, V, k, *_ = probes(S, i, None); D = dict(zip(n, V)); X = S.x(i).astype(np.float32); L, N = np.moveaxis(X[0], 0, -1), np.moveaxis(X[1], 0, -1); n2, V2, *_ = crops(S, i, q, 2); D2 = dict(zip(n2, V2)); c_ = lambda a: change(L, N, a, i, k); fs = lambda Y: part(Y, 'b0_2', k)[k].std(0)
        ok += [('rev is round 2\'s arm, bit for bit', np.array_equal(D['rev'], D2['in_reversed']) and np.array_equal(D['rev_t'], D2['in_reversed_t'])), ('nothing beyond 6 px', all((D[a][:, S.sd[i] >= 6] == X[1][:, S.sd[i] >= 6]).all() for a in n[4:])), ('fine reversed + coarse reversed = all reversed', abs(c_('revfine') + c_('revcoarse') - L - L[..., ::-1]).max() < .01), ('profile mirrors the fine strength', abs(fs(c_('profile')) / fs(L)[::-1] - 1).max() < .25), ('revkeep keeps the fine strength of each place', abs(fs(c_('revkeep')) / fs(L) - 1).max() < .25), ('swap2 and revmid only change the order', np.array_equal(np.sort(SW), np.arange(17)) and np.array_equal(np.sort(MID), np.arange(17)) and np.array_equal(c_('swap2')[..., 0], L[..., 1]) and np.array_equal(c_('revmid')[..., 4], L[..., 13])), ('letter and twin get the same draw', np.array_equal(change(L, N, 'mix', i, k), change(L.copy(), N, 'mix', i, k))), ('slides keep a layer whole', abs(c_('slide2')[30:-30, 30:-30].std((0, 1)) / L[30:-30, 30:-30].std((0, 1)) - 1).max() < .3)]
    g = np.random.default_rng(1); r = np.clip(g.normal(.4, .05, (120, len(n), 100)), 0, 1); [r.__setitem__((slice(None), n.index(a)), r[:, n.index(a)] + v) for a, v in (('own', .35), ('real', .4), ('swap2', .35), ('mix', .35), ('mix_t', .35))]; pl = np.array([f'p{j % 40}' for j in range(120)]); c1, o = read8((n, r, pl), 0.); ok.append(('planted answers come back', bool(c1) and o['swap2'] == 'KEEPS IT' and o['rev'] == 'LOSES IT' and o['mix'].startswith('NO WORD'))); c2, o = read8((n, r, pl), .1); ok.append(('no words if rev does not come back', not c2 and set(o.values()) == {'NO WORD'})); ag = {}; [ag.setdefault(a, []).append(bool(b)) for a, b in ok]; [print('PASS' if all(b) else 'FAIL', a, len(b)) for a, b in ag.items()]; print(len(n), 'crops a letter'); sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test8() if av[0] == 'test' else read8() if av[0] == 'read' else run4(int(av[1]))
