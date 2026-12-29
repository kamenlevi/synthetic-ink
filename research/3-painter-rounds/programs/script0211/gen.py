"""gen.py: Greek letters from strokes, with one style vector per scribe, worn into pieces and saved in dv.py's Nd donor format (lab script0211).

No real outline is an input. 1 px = 9.36 um. Skeletons: x to the right, y up, 0 = baseline, 1 = top line; a stroke is ('l', points) = straight segments or ('c', points) = a smooth curve through the points."""
import sys, json, hashlib, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
def arc(cx, cy, rx, ry, a0, a1, n=9): t = np.radians(np.linspace(a0, a1, n)); return [(cx + rx * np.cos(q), cy + ry * np.sin(q)) for q in t]
C, L = (lambda *p: ('c', list(p))), (lambda *p: ('l', list(p)))
lun = lambda w=.7, a=48: ('c', arc(w * .62, .5, w * .62, .5, a, 360 - a, 11))          # the lunate bow of epsilon / sigma
ring = lambda cx, cy, rx, ry: ('c', arc(cx, cy, rx, ry, 95, 455, 15))
# letter: list of (advance width, strokes); several entries = variants a scribe may use
G = {
 'α': [(.85, [L((.0, 0), (.48, 1)), L((.40, .98), (.86, 0)), L((.12, .26), (.66, .36))]), (.85, [C((.62, .52), (.36, .60), (.06, .30), (.10, .04), (.34, .06), (.62, .45)), L((.34, .98), (.85, .0))]), (.85, [L((.05, .0), (.0, .08), (.60, .48)), L((.05, .02), (.56, .22)), L((.34, 1), (.86, 0))])],
 'β': [(.62, [L((.05, 0), (.05, 1)), C((.05, 1), (.42, .92), (.40, .62), (.08, .54)), C((.08, .54), (.58, .46), (.54, .06), (.05, .0))])],
 'γ': [(.62, [L((.06, 0), (.06, 1)), L((.0, .98), (.62, .98))])],
 'δ': [(.92, [L((.0, .02), (.46, 1)), L((.38, 1.0), (.92, .02)), L((.0, .03), (.92, .03))])],
 'ε': [(.70, [lun(), L((.06, .5), (.62, .5))]), (.72, [lun(.7, 40), L((.28, .52), (.76, .52))]), (.66, [lun(.62, 35), L((.04, .56), (.58, .60))])],
 'ζ': [(.70, [L((.02, .98), (.66, .98), (.02, .03), (.70, .03))])],
 'η': [(.78, [L((.04, 0), (.04, 1)), L((.04, .54), (.74, .54)), L((.74, 1), (.74, 0))]), (.76, [L((.04, 0), (.04, 1)), C((.04, .56), (.45, .60), (.68, .45), (.74, .0))])],
 'θ': [(.84, [ring(.42, .5, .40, .5), L((.06, .5), (.78, .5))]), (.76, [ring(.38, .5, .34, .5), L((-.04, .52), (.80, .52))])],
 'ι': [(.16, [L((.08, 0), (.08, 1))])],
 'κ': [(.70, [L((.05, 0), (.05, 1)), L((.62, 1), (.08, .48)), L((.20, .56), (.70, .0))]), (.70, [L((.05, 0), (.05, 1)), C((.62, .98), (.34, .72), (.12, .5), (.36, .26), (.70, .02))])],
 'λ': [(.85, [L((.0, 0), (.46, .92)), L((.34, 1.04), (.86, 0))])],
 'μ': [(1.0, [L((.02, 0), (.14, 1), (.50, .30), (.86, 1), (1.0, 0))]), (1.02, [L((.04, 0), (.10, 1)), C((.10, 1), (.30, .42), (.52, .30), (.74, .44), (.92, 1)), C((.92, 1), (.93, .3), (1.04, .0))])],
 'ν': [(.80, [L((.04, 0), (.04, 1)), L((.04, 1), (.76, .02)), L((.76, 0), (.76, 1))])],
 'ξ': [(.64, [L((.03, .98), (.62, .98)), L((.12, .52), (.54, .52)), L((.0, .03), (.64, .03))]), (.62, [L((.04, .98), (.58, .98)), C((.58, .98), (.16, .62), (.50, .54), (.12, .34), (.20, .06), (.62, .04))])],
 'ο': [(.74, [ring(.37, .5, .36, .48)]), (.52, [ring(.26, .54, .25, .30)])],
 'π': [(.82, [L((.10, 0), (.10, .98)), L((.0, .98), (.82, .98)), L((.70, .98), (.70, 0))]), (.84, [L((.10, 0), (.10, .98)), L((.0, .98), (.82, .98)), C((.68, .98), (.68, .4), (.74, .06), (.88, .06))])],
 'ρ': [(.52, [L((.05, -.32), (.05, 1)), C((.05, .98), (.40, 1.0), (.50, .72), (.34, .48), (.05, .48))])],
 'σ': [(.66, [lun()]), (.62, [lun(.6, 32)]), (.68, [C((.70, .94), (.30, 1.0), (.02, .62), (.10, .12), (.42, .0), (.66, .10))])],
 'τ': [(.78, [L((.39, 0), (.39, .98)), L((.0, .98), (.78, .98))]), (.76, [C((.0, .90), (.12, 1.0), (.38, .96)), L((.36, .98), (.76, .98)), L((.40, .98), (.40, 0))])],
 'υ': [(.76, [L((.0, 1), (.38, .46)), L((.76, 1), (.36, .40), (.36, -.18))]), (.72, [C((.0, .96), (.16, .90), (.34, .42)), C((.72, 1), (.44, .62), (.34, .40), (.33, -.20))])],
 'φ': [(1.0, [ring(.5, .5, .48, .36), L((.5, -.34), (.5, 1.30))]), (.86, [L((.0, .5), (.43, .80), (.86, .5), (.43, .18), (.0, .5)), L((.43, -.34), (.43, 1.28))])],
 'χ': [(.80, [L((.0, 1), (.80, 0)), L((.78, 1), (.0, 0))])],
 'ψ': [(.92, [C((.0, .92), (.12, .46), (.46, .36), (.80, .46), (.92, .94)), L((.46, -.30), (.46, 1.26))])],
 'ω': [(1.06, [C((.18, .96), (.0, .52), (.20, .03), (.50, .20), (.54, .62)), C((.54, .62), (.58, .18), (.88, .03), (1.06, .50), (.88, .96))])]}
FREQ = dict(zip('αβγδεζηθικλμνξοπρστυφχψω', (11.0, .7, 1.7, 2.6, 9.6, .4, 4.6, 1.4, 9.4, 4.0, 2.9, 3.4, 9.4, .5, 9.4, 3.8, 4.4, 8.3, 7.6, 4.7, .8, .9, .2, 3.7)))          # rounded letter shares of Greek prose, percent: an ASSUMPTION, only sets how often a letter comes
WEAR0 = dict(amp=1.0, ell=38., sig=8., tau=.42, rough=.10)          # replaced by the fitted WEAR.json
def scribe(r, pitch=None):
    """one scribe = one style vector, fixed within a page. Ranges: SOURCES.md; those marked there as assumptions are wide on purpose"""
    pitch = float(r.uniform(400, 620)) if pitch is None else float(pitch); h = pitch * r.uniform(.45, .65)
    return dict(pitch=pitch, h=h, pen=h * r.uniform(.09, .17), nib=r.uniform(0, 70), con=r.uniform(0, .5), press=r.uniform(0, .18), slant=r.uniform(-4, 12), wide=r.uniform(.82, 1.18), square=r.uniform(-.12, .12), gap=r.uniform(.10, .30), jit=r.uniform(.008, .028), base=r.uniform(.005, .03), size=r.uniform(.01, .05), serif=r.uniform(0, .10) * (r.random() < .5), tilt=r.uniform(-1.5, 1.5),
                var={k: int(r.integers(len(v))) for k, v in G.items()}, keep=r.uniform(.8, 1.0))
def path(st, r, S, w):
    kind, p = st; p = np.array(p, float); p[:, 0] *= S['wide']; p += r.normal(0, S['jit'], p.shape)
    if kind == 'c':
        d = np.r_[0, np.cumsum(np.maximum(np.hypot(*np.diff(p, axis=0).T), 1e-3))]; q = CubicSpline(d, p)(np.linspace(0, d[-1], 60)); c = np.array([.5 * w, .5]); q = c + (q - c) * (1 + S['square'] * (np.abs((q - c)[:, ::-1]).min(1, keepdims=True) * 2))
    else: q = np.concatenate([np.linspace(p[i], p[i + 1], 24, endpoint=False) for i in range(len(p) - 1)] + [p[-1:]])
    return q
def draw(M, ID, gid, ch, x, y, S, r, SS=2):
    """one letter with its baseline-left corner at (x, y) px, y down; returns its advance in px"""
    v = S['var'][ch] if r.random() < S['keep'] else int(r.integers(len(G[ch]))); w, sts = G[ch][v]; h = S['h'] * np.exp(r.normal(0, S['size'])); y = y + r.normal(0, S['base']) * S['h']; t = np.zeros(M.shape, np.uint8); sl = np.tan(np.radians(S['slant']))
    sts = list(sts)
    for st in sts:
        q = path(st, r, S, w * S['wide']); X = x + h * (q[:, 0] + sl * q[:, 1]); Y = y - h * q[:, 1]; dx, dy = np.gradient(X), np.gradient(Y); a = np.arctan2(-dy, dx); n = len(q); f = cv2.resize(r.normal(0, 1, (1, 5)).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]
        d = S['pen'] * (1 - S['con'] * np.abs(np.cos(a - np.radians(S['nib'])))) * np.exp(S['press'] * f)
        for i in range(n - 1): cv2.line(t, (int(X[i] * 8), int(Y[i] * 8)), (int(X[i + 1] * 8), int(Y[i + 1] * 8)), 1, max(int(round((d[i] + d[i + 1]) / 2)), 1), cv2.LINE_8, 3)
        if S['serif']:
            for e in (0, -1):
                if st[0] == 'l': k = S['serif'] * h; cv2.line(t, (int(X[e] - k), int(Y[e])), (int(X[e] + k), int(Y[e])), 1, max(int(S['pen'] * .7), 1))
    M |= t; ID[(t > 0) & (ID == 0)] = gid; return h * w * S['wide'] + S['gap'] * S['h']
def page(r, S=None, size=2048):
    """a page of continuous writing -> (ink mask, letter id map, letter of each id, style)"""
    S = scribe(r) if S is None else S; M, ID, names = np.zeros((size, size), np.uint8), np.zeros((size, size), np.int32), ['']; ch = list(FREQ); p = np.array([FREQ[c] for c in ch]); p /= p.sum(); y = r.uniform(.2, 1) * S['pitch']
    while y < size + S['h']:
        x = -r.uniform(0, 1) * S['h']
        while x < size: c = ch[int(r.choice(len(ch), p=p))]; names.append(c); x += draw(M, ID, len(names) - 1, c, x, y + np.tan(np.radians(S['tilt'])) * x, S, r)
        y += S['pitch']
    return M, ID, names, S
def smooth(r, n, ell): k = int(np.ceil(n / ell)) + 3; g = cv2.resize(r.normal(0, 1, (k, k)).astype(np.float32), (int(k * ell),) * 2, interpolation=cv2.INTER_CUBIC); o = r.integers(0, g.shape[0] - n + 1, 2); g = g[o[0]:o[0] + n, o[1]:o[1] + n]; return (g - g.mean()) / g.std()
def wear(M, r, W):
    """ink strength varies over the page (two scales), blur, -> a field like the teacher's: >= 1 is 'ink' (its t >= 128), >= .5 its fringe (t >= 64)"""
    n = len(M); f = np.exp(W['amp'] * (.8 * smooth(r, n, W['ell']) + .6 * smooth(r, n, 4 * W['ell'])) - .5 * W['amp'] ** 2); E = cv2.GaussianBlur(M.astype(np.float32) * f, (0, 0), W['sig']); return E * np.exp(W['rough'] * smooth(r, n, W.get('rl', 9.))) / W['tau']
R_APPLY, S160, FIT = 20, 160, 138; EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_APPLY + 1,) * 2)
def pieces(E, ID=None):
    """new_donors.py's rule on a page: pieces of closing(ink, 3) & ink, >= 100 px, box <= 138, centred 160 px tile, halo = own fringe grown by 20 px -> (lab, M, meta rows, letter ids, counts)"""
    ink = E >= 1; l, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); dist, (iy, ix) = ndi.distance_transform_edt(l == 0, return_indices=True); hal = np.where((E >= .5) & (dist <= 12), l[iy, ix], 0); n = len(E); lab, Ms, meta, gl, c_ = [], [], [], [], dict(pieces=0, too_big=0, edge=0)
    for c, sl in enumerate(ndi.find_objects(l), 1):
        K0 = l[sl] == c; a = int(K0.sum())
        if a < 100: continue
        c_['pieces'] += 1; ya, yb, xa, xb = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if ya < 80 or xa < 80 or yb > n - 80 or xb > n - 80: c_['edge'] += 1; continue
        if max(yb - ya, xb - xa) > FIT: c_['too_big'] += 1; continue
        y0, x0 = (ya + yb) // 2 - 80, (xa + xb) // 2 - 80; q = (slice(y0, y0 + 160), slice(x0, x0 + 160)); K = l[q] == c; m = cv2.dilate(((hal[q] == c) | K).astype(np.uint8), EL).astype(bool)
        if K.sum() != a: continue
        lab.append(ink[q] & m); Ms.append(np.packbits(m)); meta.append((c, y0, x0, a, 0, 160)); gl.append(int(np.bincount(ID[sl][K0]).argmax()) if ID is not None else 0)
    return lab, Ms, meta, gl, c_
if __name__ == '__main__':
    if sys.argv[1] == 'show':
        r = np.random.default_rng(int(sys.argv[3])); W = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else WEAR0; T = []
        for _ in range(3): M, ID, nm, S = page(r); E = wear(M, r, W); T.append(np.vstack([M * 255, np.clip(E * 128, 0, 255).astype(np.uint8)]))
        cv2.imwrite(sys.argv[2], cv2.resize(np.hstack(T), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)); sys.exit()
    out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); W = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else WEAR0; A = [[], [], [], [], []]; tot = dict(pieces=0, too_big=0, edge=0); pg = 0; styles = []
    while len(A[0]) < N:
        r = np.random.default_rng([211, seed, pg]); M, ID, nm, S = page(r); lab, Ms, me, gl, c = pieces(wear(M, r, W), ID); A[0] += lab; A[1] += Ms; A[2] += [(pg, *m) for m in me]; A[3] += [nm[g] for g in gl]; styles.append(S); pg += 1
        for k in tot: tot[k] += c[k]
    np.savez_compressed(out, lab=np.array(A[0][:N]), M=np.array(A[1][:N]), meta=np.array(A[2][:N]), cols=np.array(['page', 'piece', 'y0', 'x0', 'npx_ink', 'cut', 'tmed']), letter=np.array(A[3][:N]), styles=np.array([json.dumps(s, ensure_ascii=False) for s in styles]), wear=json.dumps(W), seed=seed)
    print(N, 'pieces from', pg, 'pages;', tot, out, hashlib.md5(open(out, 'rb').read()).hexdigest())
