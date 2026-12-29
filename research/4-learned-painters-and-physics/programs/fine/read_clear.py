"""
effect = letter - near bare, and letter - far bare (each spot logged first, then averaged). z = mean / bootstrap se, places redrawn 2 000 x.
SHOWN = pooled |z| >= 3.6, the same sign on side A and side B alone, and letter - far has the same sign with an interval that leaves out 0. Values are given per side (the judge 22:33:44)."""
import sys, glob, json, warnings, numpy as np; warnings.simplefilter('ignore'); sys.path.insert(0, 'LABS/fine/code')
O = 'LABS/fine/out'; PX = sys.argv[1] if len(sys.argv) > 1 else 'C'; GR = {'0-3': (0, 4), '4-7': (4, 8), '8-12': (8, 13), '13-16': (13, 17)}; SDB = [-99, -6, -4, -2, 0, 2, 4, 7, 11, 16, 24]
def load(side):
    p = [np.load(f, allow_pickle=False) for f in sorted(glob.glob(f'{O}/{PX}_{side}_*.npz'))]; ix = np.concatenate([q['idx'] for q in p]); o = np.argsort(ix); assert (ix[o] == np.arange(len(ix))).all(); return {k: np.concatenate([q[k] for q in p])[o] for k in p[0].files}
def props(Z):
    """-> {(row, layer group): (n, arms)}; logs are taken per spot"""
    P = {}; A = Z['fine'].shape[1]
    def put(n, v):          # v (n, arms, 17)
        for g, (a, b) in GR.items(): P[(n, g)] = np.nanmean(v[:, :, a:b], 2)
    lg = lambda a: .5 * np.log(np.maximum(a, 1e-6)); G = {}
    for g, (a, b) in GR.items():          # strengths: power averaged over the layers of a group, then the log
        q = lambda v: lg(v[..., a:b].mean(-1)); P[('a FINE strength', g)] = q(Z['fine'][:, :, 0]); P[('a MID strength', g)] = q(Z['mid'][:, :, 0]); P[('a FINE strength / brightness', g)] = P[('a FINE strength', g)] - np.log(Z['mean'][:, :, 0, a:b].mean(-1))
        for i, s in enumerate(('0-.7', '.7-1', '1-1.4', '1.4-2', '2-2.8', '2.8-4', '4-5.6', '5.6-8')): P[(f'b band {s} px', g)] = q(Z['band'][:, :, i])
        P[('b tilt: 0-.7 against 1.4-2', g)] = P[('b band 0-.7 px', g)] - P[('b band 1.4-2 px', g)]; P[('e FINE edge / core', g)] = q(Z['fine'][:, :, 1]) - q(Z['fine'][:, :, 0]); P[('e FINE 5-11 px outside / core', g)] = q(Z['fine'][:, :, 3]) - q(Z['fine'][:, :, 0])
    put('brightness, core (grey)', Z['mean'][:, :, 0]); put('brightness, edge (grey)', Z['mean'][:, :, 1]); put('brightness, 5-11 px outside (grey)', Z['mean'][:, :, 3])
    J = Z['J']; tr = J[:, :, 0] + J[:, :, 1]; c, s = (J[:, :, 0] - J[:, :, 1]) / tr, 2 * J[:, :, 2] / tr; put('c coherence', np.sqrt(c * c + s * s)); fc, fs = c[:, 2:4].mean(1), s[:, 2:4].mean(1); m = np.sqrt(fc ** 2 + fs ** 2) + 1e-6; put("c gradient along the far spots' own axis", (c * (fc / m)[:, None] + s * (fs / m)[:, None]))          # axis from the FAR spots only, so near and letter are both free of it
    for nm, k in (('FINE', 'cov'), ('MID', 'covm')):
        v = Z[k]; d = np.sqrt(np.einsum('najj->naj', v)); r = v / (d[..., None] * d[..., None, :])
        for L in (1, 2, 4): w = np.full(r.shape[:3], np.nan); w[:, :, L:] = np.stack([r[:, :, l, l - L] for l in range(L, 17)], -1); put(f'd {nm} link to the layer {L} below', w)
        pp = v[:, :, 4:7, 4:7].mean((2, 3)); sl = v[:, :, :, 4:7].mean(3) / np.maximum(pp, 1e-3)[..., None]; P[(f'd {nm}: rise per unit of the sheet pattern (layers 4-6)', '8-12')] = sl[:, :, 8:13].mean(2)
    put('f skew', np.clip(Z['skew'], -4, 4)); put('f tails (log kurtosis)', np.log(Z['kurt'])); q = Z['quant']; rm = np.sqrt(Z['fine'][:, :, 0]) + 1e-3; put('f bright tail p99-p50 / rms', (q[:, :, 8] - q[:, :, 4]) / rm); put('f dark tail p50-p1 / rms', (q[:, :, 4] - q[:, :, 0]) / rm)
    put('g patchiness of FINE', Z['patch']); put('g patchiness of brightness (log)', np.log(Z['patchmean'] + 1e-3)); a = (Z['acf'] / (Z['fine'][:, :, 0][:, :, None, None] + 1e-6)).mean(3)
    for i, L in enumerate((1, 2, 3, 4)): put(f'g correlation at {L} px', a[:, :, i])
    return P
class Boot:
    def __init__(s, place, side=None, n=2000):
        u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(899200); s.W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(n)]).astype(float)
    def __call__(s, v): k = np.isfinite(v); w = s.W[:, k]; b = (w @ v[k]) / np.maximum(w.sum(1), 1); return float(v[k].mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975)), float(v[k].mean() / (b.std() + 1e-12))
def main():
    Z = {s: load(s) for s in 'AB'}; P = {s: props(Z[s]) for s in 'AB'}; B = {s: Boot(Z[s]['place']) for s in 'AB'}; pl = np.concatenate([Z[s]['place'] for s in 'AB']); BB = Boot(pl); R = []; AR = ('flat', 'today')
    print('clear patches', {s: len(Z[s]['idx']) for s in 'AB'}, 'places', {s: len(set(Z[s]['place'])) for s in 'AB'})
    for k in P['A']:
        d = {s: P[s][k] for s in 'AB'}; al = np.concatenate([d['A'], d['B']]); e = lambda v, i, j: v[:, i] - (v[:, 1] if j == 'near' else v[:, 2:4].mean(1)); n, f = BB(e(al, 0, 'near')), BB(e(al, 0, 'far')); a, b = B['A'](e(d['A'], 0, 'near')), B['B'](e(d['B'], 0, 'near')); pb = BB(al[:, 1] - al[:, 2:4].mean(1)); p2 = BB(al[:, 2] - al[:, 3]); sd = float(np.nanstd(al[:, 1]))
        ok = abs(n[3]) >= 3.6 and a[0] * b[0] > 0 and n[0] * f[0] > 0 and f[1] * f[2] > 0; R.append(dict(row=k[0], layers=k[1], pooled=n, far=f, A=a, B=b, placebo_near_far=pb, placebo_far_far=p2, spot_sd=sd, shown=bool(ok), flat=BB(e(al, 4, 'near')), today=BB(e(al, 5, 'near')), today_A=B['A'](e(d['A'], 5, 'near')), today_B=B['B'](e(d['B'], 5, 'near'))))
    json.dump(R, open(f'{O}/{PX}_ROWS.json', 'w'), indent=0); R.sort(key=lambda r: -abs(r['pooled'][3])); t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
    print(f'rows {len(R)}, SHOWN {sum(r["shown"] for r in R)}\n{"row":62s} {"layers":6s} | letter - near, pooled (z) | side A | side B | letter - far | near - far | flat | today')
    for r in R:
        if r['shown'] or abs(r['pooled'][3]) >= 3: print(f"{'SHOWN ' if r['shown'] else '      '}{r['row']:56s} {r['layers']:6s} | {t(r['pooled'])} ({r['pooled'][3]:+.1f}) | {t(r['A'])} | {t(r['B'])} | {t(r['far'])} | {t(r['placebo_near_far'])} | {r['flat'][0]:+.3f} | {r['today'][0]:+.3f}")
    al = {k: np.concatenate([Z['A'][k], Z['B'][k]]) for k in ('mean', 'fine', 'mid', 'sdmean', 'sdfine', 'shift', 'tcore', 'deep')}
    print('\nper layer: bare grey | brightness A | brightness B | FINE log ratio A | B | MID log ratio A | B | today: brightness, FINE')
    lr = lambda q, l, i=0: .5 * np.log(q[:, i, 0, l] / q[:, 1, 0, l])
    for l in range(17): x = lambda f: ' | '.join(t(B[s](f(Z[s]))) for s in 'AB'); print(f"{l:2d} {al['mean'][:, 1, 0, l].mean():5.1f} | {x(lambda z: z['mean'][:, 0, 0, l] - z['mean'][:, 1, 0, l])} | {x(lambda z: lr(z['fine'], l))} | {x(lambda z: lr(z['mid'], l))} | {np.mean(al['mean'][:, 5, 0, l] - al['mean'][:, 1, 0, l]):+.2f}, {lr(al['fine'], l, 5).mean():+.3f}")
    print('\n(e) by distance to the edge, layers 8-12: brightness letter - near | FINE log ratio')
    for i in range(10): m = al['sdmean'][:, :, i, 8:13].mean(-1); f = .5 * np.log(al['sdfine'][:, :, i, 8:13].mean(-1)); print(f'{SDB[i]:4d}..{SDB[i + 1]:3d} px', t(BB(m[:, 0] - m[:, 1])), '|', t(BB(f[:, 0] - f[:, 1])), '| flat', t(BB(f[:, 4] - f[:, 1])))
    print('\nshifted label (0, 4, 8, 12, 16 px), layers 8-12: brightness and FINE against near'); s = al['shift']
    for j, d in enumerate((0, 4, 8, 12, 16)): print(f'{d:3d} px', t(BB(s[:, j, 2, 8:13].mean(-1) - al['mean'][:, 1, 0, 8:13].mean(-1))), '|', t(BB(.5 * np.log(s[:, j, 0, 8:13].mean(-1) / al['fine'][:, 1, 0, 8:13].mean(-1)))))
    print('\n(h) thirds by teacher value in the core, layers 8-12: brightness | FINE'); c = al['tcore']; q = np.nanquantile(c, [1 / 3, 2 / 3])
    for n, m in (('weakest', c < q[0]), ('middle', (c >= q[0]) & (c < q[1])), ('strongest', c >= q[1])): b = Boot(pl[m]); print(f'{n:9s} t {np.nanmean(c[m]):.0f}', t(b((al['mean'][:, 0, 0, 8:13] - al['mean'][:, 1, 0, 8:13]).mean(-1)[m])), '|', t(b((.5 * np.log(al['fine'][:, 0, 0, 8:13].mean(-1) / al['fine'][:, 1, 0, 8:13].mean(-1)))[m])))
if __name__ == '__main__': main()
