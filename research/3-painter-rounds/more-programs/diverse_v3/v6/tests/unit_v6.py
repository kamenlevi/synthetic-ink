"""unit_v6.py: Nb 2 on MADE-UP shapes only (random blobs and strokes; no real or donor letter)."""
import sys, os, importlib.util as iu; T = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(T)); import numpy as np, cv2, dv; from scipy import ndimage as ndi
sp = iu.spec_from_file_location('dv5', f'{T}/dv_ae6803b1.py'); old = iu.module_from_spec(sp); sp.loader.exec_module(old); npass = n = 0
def ok(nm, c, x=''):
    global npass, n; n += 1; npass += bool(c); print('PASS' if c else 'FAIL', nm, x, flush=True)
r = np.random.default_rng(6); E8 = np.ones((3, 3), bool)
def blob(cy, cx, R): z = ndi.gaussian_filter(r.normal(size=(160, 160)), 5); y, x = np.mgrid[:160, :160]; k = ((y - cy) ** 2 + (x - cx) ** 2) ** .5 < R * (1 + 6 * z); l, m = ndi.label(k); return l == 1 + int(np.argmax(np.bincount(l.ravel())[1:])) if m else k
S = []
while len(S) < 300:
    A = blob(80, 75, r.uniform(12, 25)); B = blob(80 + r.uniform(-20, 20), 75 + r.choice([-1, 1]) * r.uniform(28, 48), r.uniform(5, 11)); B &= ~ndi.binary_dilation(A, E8, iterations=int(r.integers(1, 4))) 
    if B.sum() > 30 and A.sum() > 1.5 * B.sum(): S.append((A, B))
full = lambda o: (lambda z: (z.__setitem__((slice(o[2][0], o[2][0] + o[0].shape[0]), slice(o[2][1], o[2][1] + o[0].shape[1])), o[0]), z)[1])(np.zeros(o[1].shape, bool)); Z = np.zeros((160, 160), np.uint8)
D0 = dict(dv.OFF, SP=dict(a=1), SS=.1, SR=30., SW=3., Ro=1.); L = np.stack([a | b for a, b in S]).astype(np.uint8); O = np.stack([a for a, b in S]).astype(np.uint8); it = [np.array([i]) for i in range(len(S))]
same = lambda a, b: (a is None and b is None) or (a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3:] == b[3:])
g = [np.random.default_rng([1, i]) for i in range(200)]; h = [np.random.default_rng([1, i]) for i in range(200)]
ok('0 without own: = v5, generator state too', all(same(dv.draw_shape(p, D0, L, lambda i: Z, None, 0, 60, it), old.draw_shape(q, D0, L, lambda i: Z, None, 0, 60, it)) and p.bit_generator.state == q.bit_generator.state for p, q in zip(g, h)))
one = np.stack([a for a, b in S]).astype(np.uint8); ok('1 no neighbour: Nb 2 = v5', all(same(dv.draw_shape(np.random.default_rng([2, i]), D0, one, lambda i: Z, None, 0, 60, it, one), old.draw_shape(np.random.default_rng([2, i]), D0, one, lambda i: Z, None, 0, 60, it)) for i in range(200)))
fo = fn = lost = van = 0; eq = gp = True; ar = []
def joined(U, A, B):          # does the 8-connected piece that holds the donor A also hold neighbour px (B, clear of A by > 2 px)?
    l, _ = ndi.label(U, E8); w = l == np.bincount(l[A & U]).argmax(); return bool((w & B & ~ndi.binary_dilation(A, E8, iterations=2)).any())
for a, b in S:
    s, th, d = float(np.exp(r.uniform(-.1, .1))), float(r.uniform(-30, 30)), float(r.uniform(-3, 3)); K = a | b; ys, xs = np.nonzero(K); c = ys.mean(), xs.mean(); A = full(dv.transform(a, Z, s, th, d, *c, None, 1.)); tb = dv.transform(b, Z, s, th, d, *c, None, 1.); u = full(dv.apart(K, a, Z, s, th, d, None, 1.)); eq &= np.array_equal(u & A, A); rest = u & ~A
    if tb is None: van += 1; eq &= np.array_equal(u, A); continue          # the neighbour itself vanishes under the stroke step
    B = full(tb); v = full(dv.transform(K, Z, s, th, d, None, None, None, 1.)); fo += joined(v, A, B); fn += joined(u, A, B) or bool((ndi.binary_dilation(A, E8) & rest).any()); lost += not rest.any()
    if rest.any(): gap = ndi.distance_transform_edt(~a)[b].min(); gp &= ndi.distance_transform_edt(~A)[rest].min() >= max(gap * s, 2) - 1e-3; ar.append(rest.sum() / B.sum())
ok('2 v5 fuses neighbours, Nb 2 never', fo > 30 and fn == 0, f'fused {fo} of 300 -> {fn}'); ok('3 the donor px for px as if drawn alone', eq); ok('4 the stored gap is kept', gp); ok('5 the neighbour stays', lost < 30, f'trimmed away in {lost}, vanished by itself in {van} of 300; px kept, median {np.median(ar):.2f}, 5 % {np.quantile(ar, .05):.2f}')
a, b = S[0]; big = blob(80, 80, 25); ys, xs = np.nonzero(big); sm = np.zeros_like(big); sm[2:14, 2:14] = 1; o = dv.apart(big | sm, sm, Z, 1.05, 5., 0., None, 1.); ok('6 a neighbour larger than the donor is left out', o[0].sum() < 220 and ndi.label(o[0], E8)[1] == 1, str(int(o[0].sum())))
print(npass, 'of', n, 'PASS')
