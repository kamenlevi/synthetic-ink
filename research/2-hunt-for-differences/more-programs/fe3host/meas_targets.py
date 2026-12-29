"""lab fe3host: FE3's four real-ink targets from one targets.py output (T_*.json), by the filed estimators:
  G5 K area: basics analyze's est = tratio.est (decf15d2; place means, sqrt(n) weights, 4000 place draws, seed 59) of shape[0];        filed 1380.511 [1152.231, 1628.092] (99 %)
  G6 context: share of letters whose K + 24 px canvas holds other labelled ink (d_K_other_ink finite), BASICS' real definition;          filed .44 = 198 / 449
  G8 core dose: tratio.est of dose;                                                                                                     filed +.110 [.063, .159] (99 %)
  
Intervals: 99 % (as filed) and 95 % ((237) 6's success test), both 4000 place draws. G6's interval: places resampled (same Pool draws), letter-pooled share.
"""
import os, sys, json
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import numpy as np
NB = 4000; OFF = np.arange(-6, 7); G9O = (-1, 0, 1, 2)
def _tr():
    import tratio as TR; return TR
class Pool:
    """"""
    def __init__(self, place, nb=NB, seed=59):
        self.pl, self.g = np.unique(np.asarray(place), return_inverse=True); self.n = np.bincount(self.g, minlength=len(self.pl)).astype(float); rng = np.random.default_rng(seed)
        self.C = np.stack([np.bincount(rng.integers(0, len(self.pl), len(self.pl)), minlength=len(self.pl)).astype(float) for _ in range(nb)])
    def __call__(self, M, sub=None):
        M = np.asarray(M, float); M = M[:, None] if M.ndim == 1 else M
        if sub is not None: M = np.where(np.asarray(sub)[:, None], M, np.nan)
        PM = np.stack([np.nanmean(M[self.g == i], 0) if np.isfinite(M[self.g == i]).any() else np.full(M.shape[1], np.nan) for i in range(len(self.pl))]); fin = np.isfinite(PM); PMz = np.where(fin, PM, 0.)
        def f(c): wt = (np.sqrt(self.n) * c)[:, None] * fin; return (wt * PMz).sum(0) / np.where(wt.sum(0) > 0, wt.sum(0), np.nan)
        return f(np.ones(len(self.pl))), np.stack([f(c) for c in self.C])
def q(x, pc): x = np.asarray(x, float); x = x[np.isfinite(x)]; return (float(np.percentile(x, pc[0])), float(np.percentile(x, pc[1]))) if len(x) else (np.nan, np.nan)
def aligned(s, P):
    A = np.full((len(P), len(OFF)), np.nan)
    for i in range(len(P)):
        if not np.isfinite(s[i]): continue
        zz = int(np.rint(s[i])) + OFF; okz = (zz >= 0) & (zz < 17); A[i, okz] = P[i, zz[okz]]
    return A
def targets(J, scrolls=None):
    TR = _tr(); Rb, Rd = J['basics'], J['depth']
    if scrolls:
        sc = {}          # scroll per place from the cell table (basics / depth rows carry place; basics rows carry scroll)
        for o in Rb: sc[o['place']] = o['scroll']
        Rb = [o for o in Rb if o['scroll'] in scrolls]; Rd = [o for o in Rd if sc.get(o['place']) in scrolls]
    out = dict(n_letters=len(Rb), n_places=len({o['place'] for o in Rb}), n_letters_depth=len(Rd))
    if len(Rb) == 0: return out
    pb = np.array([o['place'] for o in Rb])
    for key, nm, ix in (('G5', 'shape', 0), ('G8', 'dose', None)):
        v = np.array([(o[nm][ix] if ix is not None else o[nm]) if o.get(nm) is not None else np.nan for o in Rb], float); ok = np.isfinite(v)
        e99 = TR.est(v[ok][None], pb[ok]); e95 = TR.est(v[ok][None], pb[ok], pc=(2.5, 97.5)); out[key] = dict(v=e99[0], ci99=[e99[1], e99[2]], ci95=[e95[1], e95[2]], places=e99[3], letters=int(ok.sum()))
    c = np.array([o.get('d_K_other_ink') is not None and np.isfinite(float(o['d_K_other_ink'])) for o in Rb], float); PO = Pool(pb)
    nl = np.bincount(PO.g, minlength=len(PO.pl)).astype(float); hit = np.bincount(PO.g, c, minlength=len(PO.pl)); B = (PO.C * hit).sum(1) / (PO.C * nl).sum(1)
    out['G6'] = dict(v=float(c.mean()), hits=int(c.sum()), letters=len(c), ci99=list(q(B, (.5, 99.5))), ci95=list(q(B, (2.5, 97.5))), places=len(PO.pl))
    pdp = np.array([o['place'] for o in Rd]); PD = Pool(pdp); P = np.array([o['prof'] for o in Rd], float); s4 = np.array([o['E4'] if o.get('E4') is not None else np.nan for o in Rd], float)
    v, Bd = PD(aligned(s4, P)); OI = list(OFF); out['G9'] = {f'{o:+d}': dict(v=float(v[OI.index(o)]), ci99=list(q(Bd[:, OI.index(o)], (.5, 99.5))), ci95=list(q(Bd[:, OI.index(o)], (2.5, 97.5)))) for o in G9O}
    out['G9']['sum'] = dict(v=float(sum(v[OI.index(o)] for o in G9O)), ci95=list(q(sum(Bd[:, OI.index(o)] for o in G9O), (2.5, 97.5)))); out['G9']['peak_off'] = int(OFF[int(np.nanargmax(v))]); out['G9']['prof'] = v.tolist(); out['G9']['n_E4'] = int(np.isfinite(s4).sum())
    return out
def fmt(T):
    if 'G5' not in T: return f'{T["n_letters"]} letters'
    g9 = ' '.join(f'{T["G9"][k]["v"]:+.3f} [{T["G9"][k]["ci95"][0]:+.3f}, {T["G9"][k]["ci95"][1]:+.3f}]' for k in ('-1', '+0', '+1', '+2'))
    return (f'{T["n_letters"]} letters / {T["n_places"]} places | G5 area {T["G5"]["v"]:.1f} 95 % [{T["G5"]["ci95"][0]:.1f}, {T["G5"]["ci95"][1]:.1f}] | G6 context {T["G6"]["v"]:.3f} ({T["G6"]["hits"]} / {T["G6"]["letters"]}) 95 % [{T["G6"]["ci95"][0]:.3f}, {T["G6"]["ci95"][1]:.3f}]'
            f' | G8 dose {T["G8"]["v"]:+.3f} 95 % [{T["G8"]["ci95"][0]:+.3f}, {T["G8"]["ci95"][1]:+.3f}] | G9 E4 o-1..+2 (95 %) {g9}; sum {T["G9"]["sum"]["v"]:+.3f}; peak at {T["G9"]["peak_off"]:+d}')
if __name__ == '__main__':
    J = json.load(open(sys.argv[1])); T = targets(J, sys.argv[2:] or None); print(fmt(T)); print(json.dumps(T))
