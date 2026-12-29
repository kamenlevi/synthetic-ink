"""lab p4tune: THE PER-LETTER BRIGHTNESS DIAL ((259) 2fb9a889 C6SD; (266) 74ff1c4c's band / log-uniform / step switch; the lead 22:3x: one value / band / weighted draw). New file; nothing frozen is edited.
HOW: FE3's brightness is linear in F_FE3 (train3arms15.fe3: k = F_FE3 x ...). Each painted letter's F is F_base x factor(item, phase). The dial wraps train3arms15.fe2x (module attribute; duo_fe2 calls it once for
  view a = item i's outline Ka, then once for view b = partner j's moved outline Kb) and ink.use (instance attribute; records every drawn item). View a = the first fe2x call after an ink.use call, view b = the second
  with no ink.use between. Item of view a = the latest recorded item (before the last) whose outline (ink.lab == 1) is byte-equal to Ka; item of view b = the last recorded item (the accepted partner).
  The factor is keyed by the item's CANONICAL index (the smallest item index with a byte-equal outline), so identical outlines can never be told apart wrongly.
  For each call, F_FE3 is set to F_base x factor, the original fe2x is called, and F_FE3 is restored. No random draw of the trainer is touched: the factor comes from its own generator.
DRAW: per='item' (default): a pure function of (seed, canonical item, phase): u = default_rng([seed, 7171, canon, phase]).random() (lognorm: .standard_normal()).
  per='use' (lab p4tune ADD1, for (266)'s bands; needs the judge's word): a pure function of (seed, batch k, n = the n-th FE3 view call in batch k, phase): default_rng([seed, 7272, k, n, phase]);
  n is reset by Phased.at(k) (C.Ahead's helpers are forked processes, each calling at(k) in order, so n is per batch in every process). Logged per view (k, n, view, item, factor). Modes (factor units = multiples of F_base):
  const v | band lo hi (uniform) | logu lo hi (log-uniform) | lognorm s (exp(s N - s^2 / 2), mean 1) | emp v1,v2,... [w1,w2,...] (inverse-cdf pick of one listed value).
  IDENTITY: const 1 -> the wrapper is a pass-through (F_FE3 is not touched), so the batch stream is byte-equal by construction; check_bright's IDENTITY run proves it over 200 batches.
STEP SWITCH ((266) b): phase = 0 for batch k < SWITCH, else 1; each phase has its own mode. The batch source is wrapped (Phased.at(k) sets the phase, then calls the inner at(k)).
LOG: table() = every canonical item's factor in each phase (pure function, so this IS the per-item log); uses() = (k, view, item, canon, factor) of the first LOG draws.
"""
import os, sys, json, hashlib
import numpy as np
def parse(spec):
    """'const 1' | 'band 0.8 1.2' | 'logu 0.5 2' | 'lognorm 0.3' | 'emp 0.5,1,1.5 [1,2,1]' -> (mode, params)"""
    p = spec.split(); m = p[0]
    if m == 'const': return ('const', float(p[1]))
    if m in ('band', 'logu'): lo, hi = float(p[1]), float(p[2]); 0 < lo <= hi or sys.exit(f'REFUSED: {spec}'); return (m, lo, hi)
    if m == 'lognorm': return ('lognorm', float(p[1]))
    if m == 'emp': v = [float(x) for x in p[1].split(',')]; w = [float(x) for x in p[2].split(',')] if len(p) > 2 else [1.0] * len(v); len(w) == len(v) and min(v) > 0 or sys.exit(f'REFUSED: {spec}'); return ('emp', v, w)
    sys.exit(f'REFUSED: unknown dial mode {spec}')
def factor(mode, seed, canon, phase, use=None):
    """per item: rng [seed, 7171, canon, phase]; per use (use = (k, n)): rng [seed, 7272, k, n, phase]"""
    m = mode[0]
    if m == 'const': return float(mode[1])
    r = np.random.default_rng([int(seed), 7171, int(canon), int(phase)] if use is None else [int(seed), 7272, int(use[0]), int(use[1]), int(phase)])
    if m == 'band': return float(mode[1] + (mode[2] - mode[1]) * r.random())
    if m == 'logu': return float(np.exp(np.log(mode[1]) + (np.log(mode[2]) - np.log(mode[1])) * r.random()))
    if m == 'lognorm': return float(np.exp(mode[1] * r.standard_normal() - mode[1] ** 2 / 2))
    v, w = np.asarray(mode[1]), np.cumsum(mode[2]) / np.sum(mode[2]); return float(v[min(int(np.searchsorted(w, r.random(), 'right')), len(v) - 1)])
class Phased:
    """batch source wrapper: sets the dial's phase from k, then the inner at(k); batch(rng) as MixB"""
    def __init__(s, z, dial): s.z, s.d, s.k = z, dial, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k): s.d.k = k; s.d.n = 0; s.d.phase = 0 if k < s.d.switch else 1; return s.z.at(k)
class Dial:
    def __init__(s, X15, ink, F_base, seed, modes, switch=None, log=200, per='item', force=False):
        s.X, s.ink, s.F, s.seed, s.modes = X15, ink, float(F_base), int(seed), [parse(m) if isinstance(m, str) else tuple(m) for m in modes]
        len(s.modes) in (1, 2) or sys.exit('REFUSED: one mode, or two with a switch'); s.switch = (10 ** 12 if len(s.modes) == 1 else int(switch)); s.k, s.phase, s.log = 0, 0, log
        s.ident = len(s.modes) == 1 and s.modes[0] == ('const', 1.0) and not force; per in ('item', 'use') or sys.exit('REFUSED: per'); s.per, s.n = per, 0
        s.ident and float(X15.F_FE3) != s.F and sys.exit('REFUSED: identity (const 1) needs F_base == X15.F_FE3')
        H = [hashlib.md5(np.packbits(np.asarray(ink.lab[i]) == 1).tobytes()).hexdigest() for i in range(len(ink.lab))]; first = {}
        for i, h in enumerate(H): first.setdefault(h, i)
        s.hash, s.canon = H, [first[h] for h in H]; s.hist, s.state, s.rows, s.n_dup = [], None, [], len(H) - len(first)
    def table(s):
        cs = sorted(set(s.canon)); return {str(c): [factor(m, s.seed, c, ph) for ph, m in enumerate(s.modes)] for c in cs}
    def install(s, z):
        X, D = s.X, s; s._fe2x, s._use = X.fe2x, s.ink.use
        def use(*a, **k): o = D._use(*a, **k); D.hist.append(int(o[0])); D.state = 'drawn'; return o
        def fe2x(B, E, m, s_, K):
            if D.state == 'drawn':
                hk = hashlib.md5(np.packbits(np.asarray(K, bool)).tobytes()).hexdigest(); it = next((i for i in reversed(D.hist[:-1]) if D.hash[i] == hk), None)
                it is not None or sys.exit('DIAL: view a outline not among the drawn items'); view = 'a'; D.state = 'a'
            elif D.state == 'a': it = D.hist[-1]; int(np.asarray(K, bool).sum()) == int((np.asarray(D.ink.lab[it]) == 1).sum()) or sys.exit('DIAL: view b area differs from the partner'); view = 'b'; D.state = None
            else: sys.exit('DIAL: fe2x call out of order')
            c = D.canon[it]; u = (D.k, D.n) if D.per == 'use' else None; D.n += 1; f = factor(D.modes[D.phase], D.seed, c, D.phase, u)
            if len(D.rows) < D.log * 4: D.rows.append(dict(k=D.k, n=D.n - 1, view=view, item=int(it), canon=int(c), phase=D.phase, factor=f))
            if D.ident: return D._fe2x(B, E, m, s_, K)
            F0 = X.F_FE3; X.F_FE3 = D.F * f
            try: return D._fe2x(B, E, m, s_, K)
            finally: X.F_FE3 = F0
        X.fe2x = fe2x; s.ink.use = use; return Phased(z, s)
    def uninstall(s): s.X.fe2x = s._fe2x; del s.ink.use
    def info(s): return dict(per=s.per, F_base=s.F, seed=s.seed, modes=[list(m) for m in s.modes], switch=None if len(s.modes) == 1 else s.switch, identity=s.ident, items=len(s.canon), duplicate_outlines=s.n_dup, rule='factor = f(seed, canonical item, phase), rng [seed, 7171, canon, phase]')
