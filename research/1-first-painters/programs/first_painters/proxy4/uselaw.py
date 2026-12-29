"""The painted strength and depth at USE: one code for the V2 gate and for every painted crop of A3 (the checker's condition 1 on the test rules). LAWS_V2.json holds every number. s = the letter's strength table s(k), k = -9..9, at base w (unit: pooled B's mean real ink).
draw() -> first shift k0, its factor f0, delivered shift k (None = letter not painted), its factor f, number of redraws."""
import zlib, numpy as np
def first(L, m, sc, place): c = L['depth'][f'{m} {sc}']; return shift(np.random.default_rng([3203, m, zlib.crc32(str(place).encode())]), c)
def shift(r, c): return int(np.floor(c['c'] + r.uniform(-c['a'], c['a']) + r.random()))
def draw(L, m, sc, s, k0, seed):
    """seed = list that names this crop. Target strength log-uniform on [lo, hi], factor cut to the valid range; a shift that leaves the ink below the floor even at the top factor is redrawn from the same depth law, at most 'tries' times, else the letter is not painted"""
    w, fl, R, r = L['strength'][f'{m} {sc}'], L['floor'][sc], L['redraw'], np.random.default_rng(seed); t = float(np.exp(r.uniform(np.log(w['lo']), np.log(w['hi'])))); fac = lambda k: float(np.clip(t / max(s[k + 9], 1e-3), *w['f'])); bad = lambda k: w['f'][1] * s[k + 9] < fl; k = k0; n = 0
    while bad(k) and n < R['tries']: k = shift(r, L['depth'][f'{m} {sc}']); n += 1
    return k0, fac(k0), None if bad(k) else k, fac(k), n
# ---------------------------------------------------------------- the test rules: stratified targets, weights, bars; the same functions for the law pre-check and for the V2 gate
def strat(n, rng): return (rng.permutation(n) + rng.random(n)) / n                                   # u_i = (i - 1 + U_i) / n, shuffled across the letters
def target(u, lo, hi): return lo * (hi / lo) ** u                                                      # log-uniform on [lo, hi]
def place(L, m, sc, s, k0, u, seed):
    """as draw(), with the target's quantile u given: -> k0, f0, k (None = not painted), f, redraws"""
    w, fl, r = L['strength'][f'{m} {sc}'], L['floor'][sc], np.random.default_rng(seed); t = target(u, w['lo'], w['hi']); fac = lambda k: float(np.clip(t / max(s[k + 9], 1e-3), *w['f'])); bad = lambda k: w['f'][1] * s[k + 9] < fl; k = k0; n = 0
    while bad(k) and n < L['redraw']['tries']: k = shift(r, L['depth'][f'{m} {sc}']); n += 1
    return k0, fac(k0), None if bad(k) else k, fac(k), n
def weights(b, mix):
    """b = class 0 / 1 / 2 of each letter, mix = shares of the classes in A3's training -> weights that sum to 1; a class without letters is left out"""
    n = np.bincount(b, minlength=3); q = np.where(n > 0, mix, 0.); q = q / q.sum(); return q[b] / n[b]
def wpct(x, w, p): i = np.argsort(x); c = np.cumsum(w[i]) - w[i] / 2; return np.interp(np.asarray(p) / 100, c / w.sum(), x[i])
def bars(x, w, band):
    """band = bottom, floor, top-of-mass -> FLOOR, BOTTOM, MASS met; P5, P10, P50, P90, share in band"""
    p5, p10, p50, p90 = wpct(x, w, (5, 10, 50, 90)); ms = float(w[(x >= band[0]) & (x <= band[2])].sum() / w.sum()); return bool(p5 >= band[1]), bool(p10 <= band[0]), ms >= 1 / 3, float(p5), float(p10), float(p50), float(p90), ms
