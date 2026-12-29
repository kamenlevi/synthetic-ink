"""lab ink0211 lineup.py: move every px of a window in depth so that its own sheet lies at one layer, as 0211's render already does (108 of 109 windows at layer 6 or 7).
lineup(V, ok, to=6, blur=24): V (17, H, W) uint8, ok (H, W) papyrus -> (same shape uint8, shift map in layers). The sheet is found per px from the layers' blurred brightness (Gaussian, blur px), brightest of layers 2-11, to a part of a layer;
layers from beyond the pack repeat its first or last layer. Works alike on training windows, on scored windows and on 0211; uses no label. lineup.py test | measure"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
def sheet(V, ok, blur=24.):
    H, W = ok.shape; d = 4; r = lambda a: cv2.resize(a, (W // d, H // d), interpolation=cv2.INTER_AREA); G = lambda a: cv2.GaussianBlur(a, (0, 0), blur / d, borderType=cv2.BORDER_REFLECT_101)
    o = ok.astype(np.float32); n = G(r(o)); m = np.stack([G(r(V[l] * o)) for l in range(len(V))]) / np.maximum(n, .02); q = m.copy(); q[1:-1] = .25 * m[:-2] + .5 * m[1:-1] + .25 * m[2:]
    j = q[2:12].argmax(0) + 2; t = lambda k: np.take_along_axis(q, np.clip(k, 0, len(V) - 1)[None], 0)[0]; a, b, c = t(j - 1), t(j), t(j + 1); e = a - 2 * b + c; f = np.where(np.abs(e) > 1e-3, .5 * (a - c) / np.where(np.abs(e) > 1e-3, e, 1), 0)
    return cv2.resize((j + np.clip(f, -.5, .5)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
def lineup(V, ok, to=6., blur=24.):
    p = sheet(V.astype(np.float32), ok, blur); N = len(V); o = np.empty_like(V)
    for l in range(N): z = np.clip(l + p - to, 0, N - 1); a = np.minimum(z.astype(int), N - 2); f = (z - a).astype(np.float32); o[l] = np.clip(np.rint(np.take_along_axis(V, a[None], 0)[0] * (1 - f) + np.take_along_axis(V, a[None] + 1, 0)[0] * f), 1, 255)
    return np.where((V > 0) & ok[None], o, V if V.dtype == np.uint8 else V.astype(np.uint8)), p - to
def test():
    """made-up sheet that wanders over layers 4-8: after the line-up it lies at 6; ink planted ALONG the sheet keeps its strength, bare spots calm down"""
    g = np.random.default_rng(3); H = 512; y, x = np.mgrid[:H, :H]; s = 6 + 1.6 * np.sin(x / 90.) + .6 * np.cos(y / 70.); l = np.arange(17)[:, None, None]; tex = np.stack([cv2.GaussianBlur(g.standard_normal((H, H)).astype(np.float32), (0, 0), 2.) for _ in range(17)]); tex *= 8 / tex.std()
    B = 70 + 45 * np.exp(-.5 * ((l - s) / 2.4) ** 2) + tex; ink = np.zeros((H, H), bool); ink[100:112, 60:440] = ink[300:312, 60:440] = True; I = B + 6 * ink * np.exp(-.5 * ((l - s) / 1.5) ** 2); ok = np.ones((H, H), bool); u = lambda a: np.clip(np.rint(a), 1, 255).astype(np.uint8)
    b, d = lineup(u(B), ok); i, _ = lineup(u(I), ok); e = np.abs(sheet(u(B).astype(np.float32), ok) - s)[40:-40, 40:-40]; r = sheet(b.astype(np.float32), ok)[40:-40, 40:-40]; gain = float((i.astype(float) - b)[5:8][:, ink].mean()); pk = float((I - B)[:, ink].reshape(17, -1).max(0).mean())
    sp = lambda V: np.std([V[5:8, a:a + 12, c:c + 40].mean() - V[5:8, a + 20:a + 32, c:c + 40].mean() for a in range(40, 440, 40) for c in range(40, 440, 50)])
    print('sheet found within', round(float(np.quantile(e, .95)), 2), 'layers (95 %) | after line-up at', round(float(r.mean()), 2), '+-', round(float(r.std()), 2), '| planted ink at layers 5-7', round(gain, 2), 'of', round(pk * np.mean(np.exp(-.5 * (np.arange(-1, 2) / 1.5) ** 2)), 2), '| bare spots', round(float(sp(u(B))), 2), '->', round(float(sp(b)), 2)); assert np.quantile(e, .95) < 1 and r.std() < .5 and gain > 3.5; print('TEST OK')
def measure():
    """0139 / 0814 TRAINING windows of cell 0B only, no label opened: where the sheet lies before and after"""
    sys.path.insert(0, 'LABS/ink0211/code'); import swap as S; F = S.F; R2, *_ = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; I, N = int(sys.argv[2]), int(sys.argv[3])
    for w in sorted(x for x in C['train'] if '_0139_' in x or '_0814_' in x)[I::N]: assert w not in C['test']; V, ok = np.asarray(D.V(w)), np.asarray(D.P(w)).astype(bool); L, d = lineup(V, ok); top = lambda A: int(A[:, ok].mean(1)[2:13].argmax()) + 2; q = np.quantile(d[ok], [.05, .5, .95]); print(w, 'brightest layer', top(V), '->', top(L), '| shift 5 / 50 / 95 %', q.round(2).tolist(), '| within the window', round(float(q[2] - q[0]), 2), flush=True)
if __name__ == '__main__': {'test': test, 'measure': measure}[sys.argv[1]]()
