"""dose.py: the caps that hold the painted labels at the parent's MEAN px a crop (the loss pools all ink px of a batch, and all blank px, so means count, not medians). Label counts only: no reader, no letter's score.
count(draw, D, ks): labelled ink and blank px of every crop under dials D (draw(D, k) -> the pair) -> pair, ink / blank, view. solve(avail, M): the cap with mean(min(avail, cap)) = M; it STOPS when even everything there is falls short of M.
doses(draw, base, lohi, ks, ks2, ks3): base's means and the Pg entries for the parent, r6whole and r6bare. ks, ks2, ks3 = draws for the parent, r6whole, r6bare (r6bare needs the most: one inked view a pair, and its cap lies in the thin upper tail).
A base with round 5's extra blank labels (Bg) holds more bare px than a filled crop has: its own extra blanks are then capped (bgn) so that parent and rows all label .8 of what a filled crop has to offer."""
import numpy as np
B1 = .25          # r6bare: this share of its blank labels lies beside the strokes, in the inked view
def count(draw, D, ks):
    o = []
    for k in ks: q = draw(D, k); o.append([[int((l == v).sum()) for l in (q[2], q[3])] for v in (1, 0)])          # only the counts are kept, not the pictures
    return np.array(o)
def solve(a, M):
    a = np.asarray(a, float); a.mean() >= M or (_ for _ in ()).throw(AssertionError(f'dose: {M:.0f} px a crop asked, {a.mean():.0f} there at most')); lo, hi = 1, int(a.max())
    while lo < hi:
        m = (lo + hi) // 2
        if np.minimum(a, m).mean() < M: lo = m + 1
        else: hi = m
    return lo
def doses(draw, base, lohi, ks, ks2, ks3):
    se = lambda x: float(x.std(ddof=1) / len(x) ** .5); p = count(draw, base, ks); Mi, Mb0 = p[:, 0].mean(), p[:, 1].mean(); W = dict(base, Bg=0, Pg=dict(base['Pg'], whole=lohi)); w = count(draw, W, ks2); par, Mb = {}, float(Mb0); BP = dict(W['Pg'], bare2=1, b1=B1)
    if base.get('Bg'): Mb = min(float(Mb0), .8 * float(w[:, 1].mean())); par = dict(bgn=solve((p[:, 1] - p[:, 0, ::-1]).ravel(), Mb - Mi)) if Mb < Mb0 else {}          # a crop's extra blanks = its blanks minus the other view's ink
    b = count(draw, dict(W, Pg=BP), ks3); ba = dict(whole=lohi, bare2=1, b1=B1, cap=solve(b[:, 0, 0], 2 * Mi))
    if base.get('Bg'):
        f = count(draw, dict(W, Pg=dict(BP, cap=ba['cap'], xb=1 << 20)), ks2); n = f[:, 0, 0]; have = lambda x: float((np.minimum(f[:, 1, 0], B1 * n + x) + np.minimum(f[:, 1, 1], (1 - B1) * n + x)).mean() / 2); have(1 << 20) >= Mb or (_ for _ in ()).throw(AssertionError('dose: r6bare has too little bare papyrus')); lo, hi = 0, 1 << 14
        while lo < hi:
            m = (lo + hi) // 2
            if have(m) < Mb: lo = m + 1
            else: hi = m
        ba['xb'] = lo
    return dict(ink=float(Mi), blank=float(Mb), blank_uncapped=float(Mb0), ink_se=se(p[:, 0].mean(1)), blank_se=se(p[:, 1].mean(1)), pairs=[len(p), len(w), len(b)], parent=par, whole=dict(whole=lohi, cap=solve(w[:, 0].ravel(), Mi), capb=solve(w[:, 1].ravel(), Mb)), bare=ba, avail=dict(whole_ink=float(w[:, 0].mean()), whole_blank=float(w[:, 1].mean()), bare_twinned_ink=float(b[:, 0, 0].mean())))
