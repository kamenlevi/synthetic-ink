"""score4.py (lab scale128): which way of scoring sees a KNOWN difference between two readers best on 0814? It chooses the deciding score of REAL2 before anything of REAL2 exists (the lead 04:03:48). Reads only maps that lab reader0211 has made and scored; makes no map, opens no fresh window.
  b  px of ink above bare px of the same window (lab reader0211's filed measure)      c  above the bare px of all OTHER windows, every window with the same weight (the judge 03:55:48)
  d  above bare px at most 64 px from ink in the same window                          a  whole letters: a letter's mean above the mean of the same shape laid on 20 bare places of its window
RULE, fixed before any look: for each score, gap / its own standard error over places, for the two known gaps: argus3 - PUBR on A0's KEEP windows, PUBR - PUB on all the open 0814 windows. The score with the largest mean of the two ratios decides; a tie within 10 % goes to b, because it is already filed.
  test | run GO (GO = a file with the judge's own line, copied unchanged, holding SCORE4 YES and this file's md5)"""
import sys, os, re, hashlib, numpy as np; H = 'LABS/reader0211'; sys.path.insert(0, H)
import cv2, fixes as X
KINDS = 'abcd'; NB = 5000
def places(v, p): return np.array([v[p == x].mean() for x in sorted(set(p))])
def shapes(ink, bare, rg, want=20):
    """every letter (connected ink of 300 px or more) with `want` places where the same shape lies wholly on bare papyrus"""
    n, L, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); o = []
    for j in range(1, n):
        x, y, w, h, s = st[j]
        if s < 300: continue
        m = L[y:y + h, x:x + w] == j; q = []
        for _ in range(400):
            a, b = int(rg.integers(X.EDGE, ink.shape[0] - X.EDGE - h + 1)), int(rg.integers(X.EDGE, ink.shape[1] - X.EDGE - w + 1))
            if bare[a:a + h, b:b + w][m].all(): q.append((a, b))
            if len(q) == want: break
        if len(q) >= 5: o.append((y, x, m, q))
    return o
def window(y, ink, bare, near, sh, rg):
    f = lambda y0, x0, m: float(y[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m].mean()); a = [np.mean([f(r, c, m) > f(p, q, m) for p, q in P]) for r, c, m, P in sh]; i = np.flatnonzero(bare); return dict(a=float(np.mean(a)) if a else np.nan, b=X.auc(y, ink, bare), d=X.auc(y, ink, near) if near.sum() >= 1000 else np.nan, bs=np.sort(y.ravel()[rg.choice(i, NB, replace=len(i) < NB)]), ik=y[ink][::4])
def table(maps, T, P, wins):
    """reader -> score -> one value a window; maps(reader, window), T label, P papyrus"""
    out = {}
    M = {}
    for k, w in enumerate(wins):
        ink, bare = X.truth(np.asarray(T(w)), np.asarray(P(w))); dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5); M[w] = (ink, bare, bare & (dist <= 64), shapes(ink, bare, np.random.default_rng([893991, k])))
    for n in maps.names:
        R = [window(maps(n, w).astype(np.float32), *M[w], np.random.default_rng([893992, k])) for k, w in enumerate(wins)]; al = np.sort(np.concatenate([r['bs'] for r in R])); rank = lambda s, v: (np.searchsorted(s, v, 'left') + np.searchsorted(s, v, 'right')) / 2.
        out[n] = {k: np.array([r[k] for r in R]) for k in 'abd'} | dict(c=np.array([float((rank(al, r['ik']) - rank(r['bs'], r['ik'])).mean() / (len(al) - NB)) for r in R]))
    return out
def ratio(A, B, place):
    """A, B: windows; gap, its standard error over places, gap / error"""
    f = np.isfinite(A) & np.isfinite(B); d = places((A - B)[f], place[f]); e = d.std(ddof=1) / np.sqrt(len(d)); return float(d.mean()), float(e), float(d.mean() / e), len(d)
def judge(tb, place, keep, say=print):
    m = lambda g, k: np.mean([tb[n][k] for n in tb if n.startswith(g)], 0); r = {}
    for k in KINDS: q1, q2 = ratio(m('A0', k)[keep], m('PUBR', k)[keep], place[keep]), ratio(m('PUBR', k), m('PUB_', k), place); r[k] = (q1[2] + q2[2]) / 2; say(f'   {k}: argus3 - PUBR {q1[0]:+.4f}, {q1[2]:.1f} standard errors on {q1[3]} places | PUBR - PUB {q2[0]:+.4f}, {q2[2]:.1f} on {q2[3]} | mean {r[k]:.2f} | windows above .99: argus3 {np.mean(m("A0", k)[keep] > .99):.0%}, PUBR {np.mean(m("PUBR", k) > .99):.0%}')
    top = max(r, key=r.get); best = 'b' if r['b'] >= .9 * r[top] else top; say(f'DECIDES FOR REAL2: score {best}' + (f' (largest: {top})' if best != top else '')); return best, r
class Maps:
    def __init__(s, f, names): s.f, s.names = f, names
    def __call__(s, n, w): return s.f(n, w)
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); g = np.random.default_rng(1); Hh, N = 420, 24; W = [f'w{i:02d}' for i in range(N)]; TT = {}; place = np.array([f'p{i // 2}' for i in range(N)]); keep = np.arange(N) < 16
    for w in W:
        q = np.zeros((Hh, Hh), np.uint8)
        for _ in range(3): y, x = g.integers(80, 300, 2); q[y:y + 36, x:x + 24] = 255
        TT[w] = q
    def go(off):
        def f(n, w): r = np.random.default_rng([2, W.index(w)]); s = np.random.default_rng([3, W.index(w), sum(map(ord, n))]); return cv2.GaussianBlur(r.normal(0, 1, (Hh, Hh)).astype(np.float32) + .6 * s.normal(0, 1, (Hh, Hh)).astype(np.float32), (0, 0), 2) * 5 + s.normal(0, off) + dict(A=1.6, P=.5)[n[0]] * (TT[w] > 0) + (.2 if n.startswith('PUBR') else 0) * (TT[w] > 0)
        return judge(table(Maps(f, ['A0_000', 'PUBR_511', 'PUBR_512', 'PUB_511', 'PUB_512']), TT.__getitem__, lambda w: np.ones((Hh, Hh), bool), W), place, keep)
    a, r = go(0.); say(f'no brightness of its own per window: other windows as a yardstick is as good as the own one ({r["c"]:.1f} against {r["b"]:.1f})', r['c'] > .75 * r['b']); b, r2 = go(2.5); say(f'windows with a level of their own: the own window wins ({r2["b"]:.1f} against {r2["c"]:.1f})', r2['b'] > 1.5 * r2['c'] and b != 'c'); say('every score sees the planted gaps', min(r.values()) > 1); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
def cmd_run(go):
    me = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(); any(re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', l) and 'SCORE4 YES' in l and me in l for l in open(go)) or sys.exit("REFUSED: no line of the judge's with SCORE4 YES and this file's md5"); os.environ.setdefault('OMP_NUM_THREADS', '1')
    import run as R, a0 as Z; Z.frozen(); L, G = Z.groups(); W = sorted(G); E = R.env(); D = R.data(E, G, 1); f = lambda n, w: np.load(f'{H}/out/maps/base__{n}__f/{w}.npy'); tb = table(Maps(f, ['A0_000', 'PUBR_511', 'PUBR_512', 'PUB_511', 'PUB_512']), lambda w: D.T(w), lambda w: D.P(w), W); print(f'{len(W)} open windows of 0814, {len({L[w]["place"] for w in W})} places; KEEP {sum(G[w] == "KEEP" for w in W)} windows'); judge(tb, np.array([str(L[w]['place']) for w in W]), np.array([G[w] == 'KEEP' for w in W]))
if __name__ == '__main__': dict(test=cmd_test, run=cmd_run)[sys.argv[1]](*sys.argv[2:])
