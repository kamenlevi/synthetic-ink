"""
Two scores: AUC (letters mixed) and PAIR = share of letters whose own real crop beats its own counterpart (same outline). DEEP = px 6 or more inside, no distance means: no border can help.
'paint' runs only if 'cal' wrote PASS."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json; mode = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else 'C'; SETS = (sys.argv[3],) if len(sys.argv) > 3 else ('ALL', 'DEEP'); sys.argv = [sys.argv[0], pre]; sys.path.insert(0, 'LABS/fine/code'); import read_clear as RC; from judge import *; ARM = ['letter', 'near', 'far1', 'far2', 'flat', 'today', 'plant5', 'plantskew']
Z = [RC.load(s) for s in 'AB']; place = np.concatenate([z['place'] for z in Z]); deep = np.concatenate([z['deep'] for z in Z]); X = {k: np.concatenate([z[k] for z in Z]) for k in ('ALL', 'DEEP')}; N = {'ALL': np.arange(len(place)), 'DEEP': np.flatnonzero(deep)}
def duel(a, b, k='ALL', ia=None, ib=None, nb=600, nswap=40):
    """paired (same letters): the interval is the wider of the bootstrap and 1.96 x the spread under the null, made by swapping a and b in whole random places; unpaired: places get random labels"""
    ia = N[k] if ia is None else ia; ib = N[k] if ib is None else ib; A, B = X[k][ia, ARM.index(a)], X[k][ib, ARM.index(b)]; pa, pb = place[ia], place[ib]; pair = len(ia) == len(ib) and (ia == ib).all(); r = judge(A, B, pa, pb, nb=nb); g = np.random.default_rng(893600); u = np.unique(np.r_[pa, pb]); NU = []
    pr = lambda r: float(((r[3] > r[4]) + .5 * (r[3] == r[4])).mean())
    for _ in range(nswap):
        f = set(u[g.random(len(u)) < .5])
        if pair: m = np.array([p in f for p in pa])[:, None]; q = judge(np.where(m, B, A), np.where(m, A, B), pa, pb, nb=1); NU.append((q[0], pr(q)))
        else: XX = np.concatenate([A, B]); pp = np.r_[pa, pb]; m = np.array([p in f for p in pp]); q = judge(XX[m], XX[~m], pp[m], pp[~m], nb=1); NU.append((q[0], .5))
    NU = np.array(NU); wide = lambda v, lo, hi, j: [float(v), float(min(lo, v - 1.96 * NU[:, j].std())), float(max(hi, v + 1.96 * NU[:, j].std()))]; o = dict(auc=wide(*r[:3], 0), n=len(ia), null_mean=NU.mean(0).tolist(), null_sd=NU.std(0).tolist())
    if pair: w = (r[3] > r[4]) + .5 * (r[3] == r[4]); _, ix = np.unique(pa, return_inverse=True); c, s = np.bincount(ix), np.bincount(ix, w); q = g.integers(0, len(c), (2000, len(c))); b_ = s[q].sum(1) / c[q].sum(1); o['pair'] = wide(w.mean(), np.quantile(b_, .025), np.quantile(b_, .975), 1)
    return o
say = lambda t, o: print(f"{t:66s} n {o['n']:5d}  AUC {o['auc'][0]:.3f} [{o['auc'][1]:.3f}, {o['auc'][2]:.3f}]" + (f"  PAIR {o['pair'][0]:.3f} [{o['pair'][1]:.3f}, {o['pair'][2]:.3f}]" if 'pair' in o else ''), flush=True)
def cal():
    J = {}
    for k in SETS:
        u = np.unique(place[N[k]]); v, miss = [], 0
        for s in range(40): g = np.random.default_rng([894100, s]); h = set(u[g.permutation(len(u))[:len(u) // 2]]) if s % 2 else None; m = np.array([p in h for p in place[N[k]]]) if h else g.random(len(N[k])) < .5; r = duel('letter', 'letter', k, N[k][m], N[k][~m], nb=200, nswap=12)['auc']; v.append(r[0]); miss += not r[1] <= .5 <= r[2]
        J[k] = dict(null_mean=float(np.mean(v)), null_sd=float(np.std(v)), null_miss=miss); print(f'{k}: real against real, 40 splits (half by letter, half by place): mean {np.mean(v):.3f}, sd {np.std(v):.3f}, intervals that miss .50: {miss} of 40')
        g = np.random.default_rng(894200); m = g.random(len(N[k])) < .5
        for a, b, t in (('letter', 'plant5', 'planted: FINE + 5 %'), ('letter', 'plantskew', 'planted: other pattern, same strength'), ('near', 'far1', 'near bare against far bare'), ('far1', 'far2', 'far bare against far bare'), ('letter', 'near', 'POWER: clear ink against near bare'), ('letter', 'flat', 'clear ink against near bare + its flat mean change'), ('near', 'flat', 'near bare against the same + flat change (border and strength only)')): J[k][f'{a}|{b}'] = o = duel(a, b, k); say(f'{k} {t}', o)
        for b in ('plant5', 'plantskew'): J[k][f'letter|{b}|unpaired'] = o = duel('letter', b, k, N[k][m], N[k][~m]); say(f'{k} {b}, other letters (unpaired)', o)
    for k in J: a = J[k]; J[k]['PASS'] = bool(.47 <= a['null_mean'] <= .53 and a['null_miss'] <= 6 and a['letter|plant5']['pair'][1] > .5 and a['letter|plantskew']['pair'][1] > .5); J[k]['HAS_POWER'] = bool(a['letter|near']['pair'][1] > .5 and a['letter|flat']['pair'][1] > .5); print(k, 'calibration', 'PASS' if J[k]['PASS'] else 'FAIL', '| ink beyond a flat change is', 'seen' if J[k]['HAS_POWER'] else 'NOT seen: no word on paint')
    json.dump(J, open(f'{O}/{pre}_JUDGE_CAL_{"_".join(SETS)}.json', 'w'), indent=1)
def paint():
    J = json.load(open(f'{O}/{pre}_JUDGE_CAL_{"_".join(SETS)}.json')); R = {}
    for k in SETS:
        if not (J[k]['PASS'] and J[k]['HAS_POWER']): print(k, 'NO WORD: calibration or power missing'); continue
        for a, b, t in (('letter', 'today', "clear ink against today's paint (same outline, on the near spot)"), ('near', 'today', "bare against today's paint on it")): R[f'{k}|{a}|{b}'] = o = duel(a, b, k); say(f'{k} {t}', o)
    json.dump(R, open(f'{O}/{pre}_JUDGE_PAINT_{"_".join(SETS)}.json', 'w'), indent=1)
if __name__ == '__main__': dict(cal=cal, paint=paint)[mode]()
