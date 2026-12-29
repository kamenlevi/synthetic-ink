""""""
import sys; av = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['LABS/fine/code', 'LABS/labels/code']
from clear2 import *; import read_clear as RC; import base as LB
T9 = 'DISK/paris4_places/build'; HALF = {'A': 'P4B', 'B': 'P4A'}; ARM = ('H', 'H-T', 'K')
def erode(src, ker, anchor=None, **k):
    """same answer as cv2.erode for a 0/1 image away from the border (callers blank the outer C px): no empty px under the kernel, counted by FFT"""
    return (cv2.filter2D((src == 0).astype(np.float32), -1, ker.astype(np.float32), anchor=anchor, borderType=cv2.BORDER_CONSTANT) < .5).astype(np.uint8)
class CV:
    def __getattr__(s, n): return erode if n == 'erode' else getattr(cv2, n)
import clear2 as C2; C2.cv2 = CV()
def hand(w): assert LB.even(w['place']); d = np.load(f"{T9}/{w['seg']}/{w['win']}_lab.npy"); return (d & 1) > 0, (d & 2) > 0
def window(v, t, Pp, ink, sup, seed, out):
    """all patches of one window for the three arms -> out[arm] gets (patch, teacher values on the patch)"""
    vz = (v == 0).mean(0); ink = ink & Pp; f0 = sup & ~ink & Pp & (vz < .5); tl = np.where(ink, 230, 0).astype(np.uint8); th, _ = ndi.label(ink); tc, _ = ndi.label((t >= 128) & Pp); drop = {}
    ids = lambda lab: [c for c in np.flatnonzero(np.bincount(lab.ravel()) >= 120) if c]; cl = [c for c, m in zip(ids(tc), ndi.median(t, tc, ids(tc)) if ids(tc) else []) if m >= 208 and sup[tc == c].mean() >= .9]
    for a, (lab, cs, tt, free) in enumerate(((th, ids(th), tl, f0), (th, ids(th), tl, f0 & (t < 64)), (tc, cl, np.maximum(t, tl), f0 & (t < 64)))):
        for c in cs:
            q = np.argwhere(lab == c); y, x = q[len(q) // 2]
            for rep in range(1 + (len(q) > 4000) + (len(q) > 12000)):
                o = one(v, tt, Pp, lab, vz, free, dict(y=y, x=x, area=len(q)), np.random.default_rng([893100, seed, int(y), int(x), rep]))
                if isinstance(o, str): drop[ARM[a], o] = drop.get((ARM[a], o), 0) + 1; continue
                cy, cx = o['yx'][0]; out[ARM[a]].append((o, t[cy - C:cy + C, cx - C:cx + C]))
    return drop
def stats(P):
    """[(patch, teacher)] -> same statistics as the clear letters + 'split': FINE power / MID power / brightness on core px with t >= 208 and t < 128, letter and near on the same px"""
    O = {}; box = cen(BOX)
    for o, t in P:
        q = np.where(box, o['sd'], 999.)
        for k, z in measure(o['X'], q <= 0, q, o['bad']).items(): O.setdefault(k, []).append(z)
        s = np.full((2, 2, 3, 17), np.nan, np.float32)
        for j, m in enumerate(((q <= -2) & (t >= 208), (q <= -2) & (t < 128))):
            if m.sum() >= 60:
                for a in (0, 1): x = np.moveaxis(o['X'][a], 0, -1).astype(np.float32); f, d, _ = bands(x); s[j, a] = (f[m] ** 2).mean(0), (d[m] ** 2).mean(0), x[m].mean(0)
        O.setdefault('split', []).append(s)
    return {k: np.stack(z) for k, z in O.items()}
def main(side, w0=0, nw0=1):
    K = LB.Kit(HALF[side]); sv = rows(f'{K.kit}/sv_0.npy'); W = sorted(LB.windows(HALF[side]), key=lambda w: (w['seg'], w['win'])); S = {a: {} for a in ARM}; D = {}; nw = 0
    for wi, w in list(enumerate(W))[w0::nw0]:
        ink, sup = hand(w)
        if sup.mean() < .01 or not ink.any(): continue
        nw += 1; t, Pp = K.get(w); assert ink.shape == t.shape; out = {a: [] for a in ARM}
        for k, n in window(sv(K.st[w['win']][1]), t, Pp, ink, sup, wi, out).items(): D[k] = D.get(k, 0) + n
        for a in ARM:
            if out[a]:
                for k, z in {**stats(out[a]), 'place': np.array([w['place']] * len(out[a]))}.items(): S[a].setdefault(k, []).append(z)
    for a in ARM:
        if S[a]: np.savez(f'{ROOT}/out/HAND_{side}_{a}_{w0}.npz', **{k: np.concatenate(z) for k, z in S[a].items()})
    print('side', side, 'windows', len(W), 'with hand ink', nw, {a: (len(np.concatenate(S[a]['place'])), 'patches', len(set(np.concatenate(S[a]['place']))), 'places') for a in ARM if S[a]}, 'dropped', D, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def lay(v, g): return .5 * np.log(v[..., g[0]:g[1]].mean(-1))
def read(test=None):
    T = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'; Z = {}; CLR = {s: RC.load(s) for s in 'AB'} if test is None else test['clear']
    for s in 'AB':
        for a in ARM:
            f = sorted(__import__('glob').glob(f'{ROOT}/out/HAND_{s}_{a}_*.npz'))
            if test is not None: Z[s, a] = test[s, a]
            elif f: z = [np.load(q) for q in f]; Z[s, a] = {k: np.concatenate([q[k] for q in z]) for k in z[0].files}
    for s in 'AB': Z[s, 'clear'] = CLR[s]
    for a in ARM + ('clear',):
        if ('A', a) in Z and ('B', a) in Z: Z['AB', a] = {k: np.concatenate([Z[s, a][k] for s in 'AB']) for k in ('mean', 'fine', 'mid', 'place') + (('split',) if a != 'clear' else ())}
    R = {}
    for (s, a), z in sorted(Z.items(), key=lambda q: (q[0][0], q[0][1])):
        B = RC.Boot(z['place']); print(f"\n{s} {a}: {len(z['place'])} patches, {len(set(z['place']))} places")
        for g in ((8, 13), (4, 8), (13, 17)):
            for b in ('fine', 'mid'): u = lay(z[b][:, :, 0], g); R[s, a, b, g[0]] = (B(u[:, 0] - u[:, 1]), B(u[:, 1] - u[:, 2:4].mean(1)), len(set(z['place']))); e = lay(z[b][:, :, 1], g); print(f'  {b.upper():4s} layers {g[0]}-{g[1] - 1}: {T(R[s, a, b, g[0]][0])} | placebo near-far {T(R[s, a, b, g[0]][1])} | edge {T(B(e[:, 0] - e[:, 1]))}')
        m = z['mean'][:, 0, 0] - z['mean'][:, 1, 0]; print('  brightness layers 8-12:', T(B(m[:, 8:13].mean(1))), '| per layer', m.mean(0).round(1).tolist()); print('  FINE per layer', [round(B(.5 * np.log(z['fine'][:, 0, 0, l] / z['fine'][:, 1, 0, l]))[0], 3) for l in range(17)])
        if a in ('H', 'H-T'):
            for j, n in enumerate(('teacher t >= 208', 'teacher t < 128')):
                u = lay(z['split'][:, j, :, 0], (8, 13)); k = np.isfinite(u).all(1)
                if len(set(z['place'][k])) >= 4: print(f'  core px where {n}: {int(k.sum())} patches, {len(set(z["place"][k]))} places, FINE {T(RC.Boot(z["place"][k])((u[:, 0] - u[:, 1])[k]))}')
    print(); W = {}
    for s in 'AB':
        for b in ('fine', 'mid'):
            if (s, 'H', b, 8) not in R: W[s, b] = 'TOO FEW'
            else: h, p, n = R[s, 'H', b, 8]; c = R[s, 'clear', b, 8][0]; W[s, b] = 'TOO FEW' if n < 8 or h[2] - h[1] > .20 or p[1] * p[2] > 0 else "THE TEACHER'S TASTE, OR ROUGH DRAWING" if h[2] < c[1] else 'HAND INK SHOWS MORE' if h[1] > c[2] else 'HAND INK SHOWS IT TOO' if h[1] > 0 else 'UNSETTLED'
            print(f'WORD side {s} {b.upper()}: {W[s, b]}')
    return W
def test():
    """made-up window: hand ink = true ink drawn 3 px too wide; ink carries x1.3 fine detail"""
    g = np.random.default_rng(1); S = {a: {} for a in ARM}
    for w in range(3):
        ink = np.zeros((1024, 1024), bool)
        for k in range(4): ink[180 + 170 * k:210 + 170 * k, 150:480] = True
        n = np.stack([cv2.GaussianBlur(g.normal(0, 1, ink.shape).astype(np.float32), (0, 0), 1.) for _ in range(17)]); n /= n.std(); v = np.clip(100 + 12 * n * np.where(ink, 1.3, 1) + 4 * ink, 1, 255).astype(np.uint8); t = np.where(ink, 230, 0).astype(np.uint8); t[180:210] = 0          # the teacher misses the first stroke
        h = ndi.binary_dilation(ink, iterations=3); sup = np.zeros(ink.shape, bool); sup[:, 80:960] = True; out = {a: [] for a in ARM}; window(v, t, np.ones(ink.shape, bool), h, sup, w, out)
        for a in ARM:
            for o, tt in out[a]:
                if a != 'K':
                    for (y, x) in o['yx'][1:]: q = o['sd'][24:104, 24:104] <= 11; assert not h[y - 40:y + 40, x - 40:x + 40][q].any() and sup[y - 40:y + 40, x - 40:x + 40][q].all()
            for k, z in {**stats(out[a]), 'place': np.array([f'p{w}'] * len(out[a]))}.items(): S[a].setdefault(k, []).append(z)
    f = (g.random((1024, 1024)) > .00005).astype(np.uint8); y, x = np.mgrid[-C:C, -C:C]; k = ((abs(y) < 9) & (x < 30)) | (y * y + x * x < 300); a, b = (h(f, k.astype(np.uint8), anchor=(C, C), borderType=cv2.BORDER_CONSTANT, borderValue=0)[C:-C, C:-C] for h in (cv2.erode, erode)); print('PASS' if np.array_equal(a, b) and 0 < a.mean() < 1 else 'FAIL', 'fast search = cv2.erode, share free', round(float(a.mean()), 3))
    S = {a: {k: np.concatenate(z) for k, z in S[a].items()} for a in ARM}; W = read({**{(s, a): S[a] for s in 'AB' for a in ARM}, 'clear': {s: S['K'] for s in 'AB'}}); n = [len(S[a]['place']) for a in ARM]
    print('PASS' if n[0] == n[1] and n[2] in (9, 18) and n[0] >= 12 else 'FAIL', 'patches per arm', n); print('PASS' if set(W.values()) == {'TOO FEW'} else 'FAIL', '3 places give no word', W)
    for a in ARM: S[a]['place'] = np.array([f'q{i % 9}' for i in range(len(S[a]['place']))])
    again = lambda H: read({**{(s, a): (H if a == 'H' else S[a]) for s in 'AB' for a in ARM}, 'clear': {s: S['K'] for s in 'AB'}})
    W = again(S['H']); print('PASS' if set(W.values()) <= {'HAND INK SHOWS IT TOO', "THE TEACHER'S TASTE, OR ROUGH DRAWING"} else 'FAIL', 'nine made-up places give a word', W)
    for nm, f, want in (('hand ink like the clear letters', None, 'HAND INK SHOWS IT TOO'), ('no detail in hand ink', 1., "THE TEACHER'S TASTE, OR ROUGH DRAWING"), ('more detail in hand ink', 4., 'HAND INK SHOWS MORE')):
        Q = {k: z.copy() for k, z in (S['K'] if f is None else S['H']).items()}
        if f: 
            for k in ('fine', 'mid'): Q[k][:, 0] = f * Q[k][:, 1]
        W = again(Q); print('PASS' if set(W.values()) == {want} else 'FAIL', nm, W)
if __name__ == '__main__': dict(test=test, go=lambda: main(av[1], *map(int, av[2:4])), read=read)[av[0]]()
