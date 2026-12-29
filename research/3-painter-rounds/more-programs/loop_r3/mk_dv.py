"""mk_dv.py: loop_r3/dv.py = loop_r2/dv.py 8921168b + three dials, by exact replacements (each must hit once).
Ho  0211 hosts: the letters' spots (dial P) come from the bare px of the STEP 2 kit's windows instead of Paris 4's. Strengths, outlines, real and blank crops keep coming from the parent's own streams.
    With Ho: a spot is drawn from the list of places where the whole letter fits (window drawn first), because blind tries would almost never hit; no paint on zeroed px and host means without them (STEP 2's fix M2, (299b)); a letter whose depth can't be read is redrawn, never labelled without paint.
Bg  bare host px of the painted crop, outside both letters' reach, are labelled blank in both views (today they are ignored).
Sm  the stroke step d ~ U[-SW, SW] is moved by Sm px a side (> 0 = wider strokes); the draw itself is unchanged."""
import hashlib; H = 'LABS/'; s = open(f'{H}/loop_r2/dv.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '8921168bdacef6e049a8caf5db7e2e22'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
r("Wd=None, Js=0)", "Wd=None, Js=0, Ho=None, Bg=0, Sm=0.0)"); r("'Wd', 'Js')", "'Wd', 'Js', 'Ho', 'Bg', 'Sm')"); r("D['Wd'] is None and D['Js'] == 0", "D['Wd'] is None and D['Js'] == 0 and D['Ho'] is None and D['Bg'] == 0 and D['Sm'] == 0")
r("def hostink(box):", '''class Hosts:
    """loop round 3 Ho: the paint pool as dv sees it, with the 0211 kit's host windows added after Paris 4's (the pool itself is not changed). Label 0 = the pool's own rule: px.allow_of minus dil((T >= 64) | ~P, 8)"""
    def __init__(s, pool, ink, px, spec):
        import os; d = spec['path']; J = json.load(open(f'{d}/STORES.json')); need = lambda c, m: c or (_ for _ in ()).throw(AssertionError('dv Ho: ' + m))
        for f, m in spec['md5'].items():
            h = hashlib.md5()
            with open(f'{d}/{f}', 'rb') as g:
                for b in iter(lambda: g.read(1 << 24), b''): h.update(b)
            need(h.hexdigest() == m, f + ' md5')
        need({'STORES.json', 'sv_0.npy', 't_0.npy', 'pap_0.npy'} <= set(spec['md5']), 'pins missing'); n = int(spec['side']); sv, t, pp = (np.load(f'{d}/{q}_0.npy', mmap_mode='r') for q in ('sv', 't', 'pap')); s._p = pool; k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        s.v, s.lab, s.w, s.ix, st, s.iqr, s.new = list(pool.v), list(pool.lab), list(pool.w), dict(pool.ix), [np.asarray(q) for q in pool.st], dict(ink.iqr), []
        need(set(spec['windows']) <= set(J['stores']), 'window names')
        for w, (_, i) in sorted(J['stores'].items()):
            if w not in spec['windows']: continue          # only the windows named in the dials file
            T, P = np.asarray(t[i])[:n, :n], np.unpackbits(pp[i], axis=-1).astype(bool)[:n, :n]; bad = cv2.dilate(np.pad(((T >= 64) | ~P).astype(np.uint8), 8, constant_values=1), k8).astype(bool)[8:-8, 8:-8]; l = np.full(T.shape, 255, np.uint8); l[np.asarray(px.allow_of(T, P)) & ~bad] = 0
            if not (l == 0).any(): continue
            V = sv[i][:, :n, :n]; need(not (T >= 128).any(), 'ink label in a host'); need(not (np.asarray(V) != 0).any(0)[~P].any(), 'CT outside the bare px'); q = np.asarray(V[:, ::8, ::8])[:, P[::8, ::8]]
            if not q.shape[1]: continue
            a, m, b = np.percentile(q, [25, 50, 75]); s.new.append(len(s.v)); s.ix[w] = len(s.v); s.v.append(V); s.lab.append(l); s.w.append(w); st.append(np.array([m, max(b - a, 1)], np.float32)); s.iqr[w] = float(max(b - a, 1))
        need(s.new, 'no host window'); s.st = st
    def __getattr__(s, k): return getattr(s.__dict__['_p'], k)
class HostSpots:
    """loop round 3 Ho: as Spots, but the place is drawn from every place in the window where the whole letter lies on bare px (windows in random order; the first that holds the letter)"""
    def __init__(s, h):
        s.ws = list(h.new); s.names = [h.w[w] for w in s.ws]; s.box = {}
        for w in s.ws: l = h.lab[w] != 0; ys, xs = np.flatnonzero(~l.all(1)), np.flatnonzero(~l.all(0)); s.box[w] = (int(ys[0]), int(xs[0]), l[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32), int((~l).sum()))          # only the part with bare px is searched
    def draw(s, rd, pool, Kc, n=0):
        hy, hx = Kc.shape
        for w in rd.permutation(s.ws):
            w = int(w); H, W = pool.lab[w].shape; y0, x0, L, n0 = s.box[w]
            if n0 < Kc.sum() or L.shape[0] < hy or L.shape[1] < hx: continue          # it can't hold the letter
            q = np.argwhere(cv2.matchTemplate(L, Kc.astype(np.float32), cv2.TM_CCORR) < .5) + (y0, x0)
            if not len(q): continue
            y, x = (int(v) for v in q[int(rd.integers(len(q)))]); lo = lambda p, k, N: (max(p - (160 - MARGIN - k), 0), min(p - MARGIN, N - 160)); (a, b), (c, d) = lo(y, hy, H), lo(x, hx, W)
            if a > b or c > d: continue
            ty, tx = int(rd.integers(a, b + 1)), int(rd.integers(c, d + 1)); return w, ty, tx, y - ty, x - tx
        return None
def hostink(box):''')
r("d = float(rd.uniform(-D['SW'], D['SW'])) if D['SW'] else 0.0\n", "d = (float(rd.uniform(-D['SW'], D['SW'])) if D['SW'] else 0.0) + float(D['Sm'])\n")
r("or D['SW'] != 0 or D['Wa'] != 0\n", "or D['SW'] != 0 or D['Wa'] != 0 or D['Sm'] != 0\n")
# the paint on hosts with zeroed px
r("O = np.zeros(B.shape, np.float64); M_ = p['m']\n", "O = np.zeros(B.shape, np.float64); M_ = p['m']\n    if p.get('zs'):          # Ho: no paint on zeroed px, host means over the others (fix M2)\n        v = (Bf != 0).any(0); sup, m = sup & v, m & v\n        if not sup.any() or not m.any(): return O\n")
r("    s = pool; D = dict(OFF, **D); MIN", "    D = dict(OFF, **D); s = pool if D['Ho'] is None else Hosts(pool, ink, px, D['Ho']); IQ = ink.iqr if D['Ho'] is None else s.iqr; MIN")
r("    (D['Hh'] == 0 or 0", "    (D['Ho'] is None or D['P'] and shape_on(D)) or (_ for _ in ()).throw(AssertionError('dv: Ho needs P and the shape dials')); (D['Ho'] is None or X15.P_FE3 == 0) or (_ for _ in ()).throw(AssertionError('dv: Ho needs the neighbour painter off')); (D['Ho'] is not None or D['Pm'] == 1 and D['Pw'] == 0) or (_ for _ in ()).throw(AssertionError('dv: the polarity dials are for 0211 hosts only')); (not D['Bg'] or D['P']) or (_ for _ in ()).throw(AssertionError('dv: Bg needs P'))\n    (D['Hh'] == 0 or 0")
r("spots = Spots(s, ink) if D['P'] else None", "spots = (Spots(s, ink) if D['Ho'] is None else HostSpots(s)) if D['P'] else None"); r("if spots: info['spot_windows'] = len(spots.ws)", "if spots: info['spot_windows'] = len(spots.ws)\n    if D['Ho'] is not None: info['host_windows_0211'] = {s.w[q]: int((s.lab[q] == 0).sum()) for q in s.new}")
r("ka = ka * (ink.iqr[s.w[w]] / ink.iqr[s.w[w_i]])", "ka = ka * (IQ[s.w[w]] / IQ[s.w[w_i]])"); r("np.asarray(f) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[j]])", "np.asarray(f) * (IQ[s.w[w]] / IQ[ink.w[j]])", 2)
r("if (c < 0).any() or (c > px.HW - n).any(): continue", "if (c < 0).any() or (c > min(px.HW, s.lab[w].shape[-1]) - n).any(): continue")
r("                    sa_, sb_ = e4_of(w, ty, tx, Ka), e4_of(w, ty, tx, Kb)\n", "                    sa_, sb_ = e4_of(w, ty, tx, Ka), e4_of(w, ty, tx, Kb)\n                    if D['Ho'] is not None:\n                        if sa_ < 0 or sb_ < 0: continue          # depth not readable: draw again, never a label without paint\n                        pa['zs'] = pb['zs'] = True\n")
r("                return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))",
  "                l1, l2 = l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8)\n                if D['Bg']: bg = np.zeros(s.lab[w].shape, bool); bg[ty:ty + 160, tx:tx + 160] = (box == 0) & ~Sa & ~Sb; bg = bg[y:y + n, x:x + n] & (l == 255); l1[bg] = 0; l2[bg] = 0\n                return put(ua), put(ub), l1, l2, g(V), (s.w[w], int(h[0]))")
open(f'{H}/loop_r3/dv.py', 'w').write(s); compile(s, 'dv.py', 'exec'); print(hashlib.md5(s.encode()).hexdigest())
