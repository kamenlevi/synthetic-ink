"""the judge (28) section 4, report-only: does 0814's ink look faint because its layer sits at different depths in different segments? Spent rows only (REF51). Design fixed before its numbers.
Segment ink = mean real - mean blank profile. Template = 0139's mean ink (for 0139 itself: without the segment under test). Shift -5..+5 layers chosen on one half of a segment's PLACES (or letters if it has one place), applied to the other half; both directions, 40 random splits; segments with >= 6 letters; weights = letters. Output: the held-out profile's projection on the template, / the template's own, before and after alignment; bootstrap over segments.
Controls: blank spots posing as letters (truth: 0 both ways); 0139 itself."""
import numpy as np
Z = np.load('LABS/first_painters/data/cgen51/power/REF51.npz'); P = Z['prof'].astype(float); r = Z['kind'] == 'real'; win = np.array([str(w) for w in Z['win']]); seg = np.array(['_'.join(w.split('_')[:3]) for w in win]); sc = np.array([next((c for c in ('0139', '0814') if c in w), 'other') for w in win]); pl = np.array([str(p) for p in Z['place']]); SH = range(-5, 6); nl = P.shape[1]
def sh(p, k):
    """profile moved by k layers; layers that leave the window are dropped (nan)"""
    o = np.full(nl, np.nan); o[max(k, 0):nl + min(k, 0)] = p[max(-k, 0):nl - max(k, 0)]; return o
def proj(p, t): k = np.isfinite(p); tt = t[k] - t[k].mean(); return ((p[k] - p[k].mean()) @ tt) / (tt @ tt)
def cor(p, t): k = np.isfinite(p); return np.corrcoef(p[k], t[k])[0, 1]
def halves(i, rng):
    u = np.unique(pl[i]); a = np.isin(pl[i], rng.permutation(u)[:len(u) // 2]) if len(u) > 1 else np.isin(np.arange(len(i)), rng.permutation(len(i))[:len(i) // 2]); return i[a], i[~a]
def run(scroll, fake=False, seed=0):
    rng = np.random.default_rng(seed); o = []
    for s in np.unique(seg[sc == scroll]):
        R, B = np.flatnonzero((seg == s) & r), np.flatnonzero((seg == s) & ~r)
        if len(R) < 6 or len(B) < 12: continue
        if fake: q = rng.permutation(B); R, B = q[:len(B) // 4], q[len(B) // 4:]
        m = (sc == '0139') & (seg != s); T = P[m & r].mean(0) - P[m & ~r].mean(0); b = P[B].mean(0); v = []
        for _ in range(40):
            h = halves(R, rng)
            for x, y in (h, h[::-1]):
                if not len(x) or not len(y): continue
                px, py = P[x].mean(0) - b, P[y].mean(0) - b; k = max(SH, key=lambda k: cor(sh(px, k), T)); v.append((proj(py, T), proj(sh(py, k), T), k))
        v = np.array(v); o.append((s, len(R), len(set(pl[R])), *v[:, :2].mean(0), np.median(v[:, 2]), v[:, 2].std()))
    w = np.array([q[1] for q in o], float); A = np.array([q[3:5] for q in o]); g = np.random.default_rng(1).integers(0, len(o), (4000, len(o))); bt = (A[g] * w[g][..., None]).sum(1) / w[g].sum(1)[:, None]; pt = (A * w[:, None]).sum(0) / w.sum(); D = bt[:, 1] - bt[:, 0]
    f = lambda p, b: f'{p:+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'; print(f'{scroll:6s}{"blank spots as letters" if fake else "real mid + strong ink":24s} segments {len(o):3d} letters {int(w.sum()):4d} | as is {f(pt[0], bt[:, 0])} | depth-aligned {f(pt[1], bt[:, 1])} | change {f(pt[1] - pt[0], D)}'); return o
for s in ('0814', '0139', 'other'): O = run(s); run(s, True); print('   per segment (letters, places, median shift, spread of the chosen shift):', [(q[0][-14:], q[1], q[2], int(q[5]), round(float(q[6]), 1)) for q in O][:14])
