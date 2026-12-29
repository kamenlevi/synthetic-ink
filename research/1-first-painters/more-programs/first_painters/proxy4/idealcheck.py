"""AUDIT OF THE CHECKER (the lead, 04:4x): can lawfit's rule 'FLOOR, BOTTOM and MASS all hold in >= 95 % of 400 place bootstraps for some lo' be met at all with 0814's 7 places and 49 letters, by an IDEAL painter? No painter's strength is used: only the 49 letters' place labels, the real mean ink profile's shape, the filed bands, grid and depth law (c 0, a 2), and the spread of REAL ink between places (REF51). Changes no bar.

Ideal painter: paints the real mean profile. Per set, places differ by exp(sigma x normal); 100 sets per line; every set goes through lawfit's own steps (shifts with the redraw rule, log-uniform target, bars) with a fresh seed.
(I)   no limit on the strength factor: lawfit's law divides the place difference out. Can the rule be met at all?
(II)  as (I), but the place differences stay in the delivered ink (the law does not know them): the harder reading the lead asked for. Target top 8 as lawfit's, and 2.44 = the band's own end.
(III) the filed factor range .50-2.45, place differences as in (I), and a painter whose typical strength at factor 1 is m: which strength would the rule need? The floor of the range is what the real case turns on.
sigma: 0 (independent letters), then a grid; 'REAL' = 0814's between-place spread in REF51, noise removed, in units of pooled B's mean ink (the bands' own unit), turned into a log spread; 'REAL raw' = noise left in (upper end).
Printed per line: mean share of bootstraps meeting FLOOR / BOTTOM / MASS / all at each set's best lo, and the share of sets that pass the 95 % rule."""
import sys, json; OUT = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 100; sys.argv = ['x', 'y', 'z']; import multiprocessing as mp, numpy as np, lawfit2 as F, dial; CV = F.C; b, HI = F.BAND['PHerc0814'], F.HI
N0 = np.load('DISK/prizes_renders/the painter lab/cgen5_dial0b/NEW0.npz'); G = N0['comp']; U, IX = np.unique(G, return_inverse=True); BY = [np.flatnonzero(IX == j) for j in range(len(U))]; del N0                                # place labels only
R = CV.R; REAL = R['kind'] == 'real'; INK = R['prof'][REAL].astype(float).mean(0) - R['prof'][~REAL].astype(float).mean(0); SH = np.array([CV.unit(dial.mv(INK, k)) for k in F.KS]); SH = SH / SH[9]
def spread():
    w = np.char.count(R['win'].astype(str), '0814') > 0; s = CV.unit(R['prof'].astype(float)); v, e = [], []
    for p in np.unique(R['place'][w & REAL]):
        a = s[w & REAL & (R['place'] == p)]; q = s[w & ~REAL & np.isin(R['win'], R['win'][w & REAL & (R['place'] == p)])]
        if len(a) > 1 and len(q) > 1: v.append(a.mean() - q.mean()); e.append(a.var(ddof=1) / len(a) + q.var(ddof=1) / len(q))
    raw = float(np.var(v, ddof=1)); net = max(raw - float(np.mean(e)), 0.); lg = lambda x: float(np.sqrt(np.log(1 + x))); return lg(net), lg(raw), len(v), float(np.mean(v)), raw ** .5, net ** .5
def one(a):
    kind, sig, par, seed = a; rg = np.random.default_rng([3811, seed, int(sig * 1000), int(par * 100), {'I': 1, 'II': 2, 'III': 3}[kind]]); pl = np.exp(sig * rg.standard_normal(len(U)))[IX]; fr = (.5, 2.45) if kind == 'III' else (1e-6, 1e6); S = (par if kind == 'III' else 1.) * (1. if kind == 'II' else pl)[:, None] * SH if kind != 'II' else np.ones(len(G))[:, None] * SH; post = pl if kind == 'II' else np.ones(len(G)); hi = par if kind == 'II' else HI; best = None
    for lo in F.G:
        O = []
        for _ in range(400): i = np.concatenate([BY[q] for q in rg.integers(0, len(U), len(U))]); ks, _ = F.shifts(S[i], 0., 2., fr[1], b[1], rg, True); j = np.array([z for z, k in enumerate(ks) if k is not None]); s = S[i][j, np.array([ks[z] for z in j]) + 9]; t = np.exp(rg.uniform(np.log(lo), np.log(hi), len(s))); O.append(F.bars(np.clip(t / np.maximum(s, 1e-3), *fr) * s * post[i][j], b)[:3])
        O = np.array(O, float); r = (float(O.all(1).mean()), *map(float, O.mean(0)), float(lo)); best = r if best is None or r[0] > best[0] else best
    return best
if __name__ == '__main__':
    net, raw, n, mu, sr, sn = spread(); print('idealcheck.py', dial.m5(__file__), '| lawfit2', dial.m5(F.__file__), f'| {len(G)} letters in places of {sorted(map(len, BY))}\nREAL 0814 ink between places (REF51, {n} places, mean {mu:+.2f}): spread {sr:.2f} raw, {sn:.2f} with noise removed, in units of pooled mean ink -> log spread REAL {net:.2f}, REAL raw {raw:.2f}', flush=True); SG = [('0', 0.), ('.25', .25), ('.50', .5), ('REAL', net), ('REAL raw', raw)]; Q = [('I', nm, s, 0.) for nm, s in SG] + [('II', nm, s, h) for h in (8., 2.44) for nm, s in SG] + [('III', nm, s, m) for nm, s in (SG[0], SG[3]) for m in (.4, .6, .8, 1., 1.2)]; J = []
    with mp.Pool(6) as P:
        for k, nm, s, p in Q: r = np.array(P.map(one, [(k, s, p, z) for z in range(NS)])); J.append(dict(kind=k, spread=nm, sigma=s, par=p, sets_pass=float((r[:, 0] >= .95).mean()), all=float(r[:, 0].mean()), floor=float(r[:, 1].mean()), bottom=float(r[:, 2].mean()), mass=float(r[:, 3].mean()), lo=float(np.median(r[:, 4])))); print(f"({k}) places {nm:8s} (log {s:.2f}){'' if k == 'I' else f', target top {p}' if k == 'II' else f', strength at factor 1 = {p}'}: FLOOR {J[-1]['floor']:.2f}, BOTTOM {J[-1]['bottom']:.2f}, MASS {J[-1]['mass']:.2f}, all {J[-1]['all']:.2f} at lo {J[-1]['lo']:.2f} | sets that pass the 95 % rule: {J[-1]['sets_pass']:.2f}", flush=True)
    json.dump(dict(code=dial.m5(__file__), real=[net, raw], lines=J), open(OUT, 'w'), indent=1)
