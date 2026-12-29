"""Payoff proxy, reading (rules: RECIPE.md). analyze.py stage1 DIR READER | pilot DIR READER | batch DIR NAME READER"""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px
import numpy as np
NB, GMIN = 4000, .05; GR = sorted(px.GROUPS); GI = {g: i for i, g in enumerate(GR)}; NAME = dict(u_auc='unit AUC', u_r05='recovery at 5 % FPR', u_leg='LEG70 at 5 % FPR', u_rx='recovery, threshold from other groups')
def load(P, name):
    R = {}; code = None
    for p in sorted(glob.glob(f"{P['dir']}/runs/{name}/*__s*.npz")):
        if p.endswith('.tmp.npz'): continue
        z = np.load(p); m = json.loads(str(z['meta'])); code = code or m['code']; assert m['filed'] and m['plan'] == P['md5'] and m['code'] == code, f'{p}: other recipe, code or plan'; R[m['arm'], m['cell'], m['amount'], m['seed']] = {k: z[k] for k in z.files if k != 'meta'}
    return R
def tab(R, arm, n, s, cells, what):
    """group x bin means and counts; every group is tested in exactly one cell"""
    M = np.zeros((len(GR), 3)); N = np.zeros((len(GR), 3))
    for c in cells:
        r = R[arm, c, n, s]; g = np.array([GI[x] for x in r['groups']])
        if what[0] == 'w': v, gi = r[what], g[r['w_g']]; b = np.zeros(len(v), int)
        elif what[0] == 'e': f, k = what[2:].rsplit('_', 1); v = r[f'e_{f}_{k}']; gi, b = g[r[f'e_{f}_g']], r[f'e_{f}_s']
        else: v = (r[dict(u_leg='u_r05', u_leg0='u_r0')[what]] >= .7).astype(float) if what[:5] == 'u_leg' else r[what]; gi = g[r['u_g']]; b = (r['u_tmed'] >= px.CUTS[0]).astype(int) + (r['u_tmed'] >= px.CUTS[1])
        np.add.at(M, (gi, b), v); np.add.at(N, (gi, b), 1)
    return M / np.maximum(N, 1), N
def level(M, N, C, bins):
    """group weight sqrt(units), then the bins mixed .45 / .35 / .20 (only `bins`). C (B, groups) = multiplicities, row 0 = the data"""
    w = np.sqrt(N); d = C @ w; l = (C @ (w * M)) / np.maximum(d, 1e-9); mx = px.MIX[None] * (d > 0) * np.isin(np.arange(3), bins); return (l * mx).sum(1) / np.maximum(mx.sum(1), 1e-9)
def counts(P, cells, B=NB):
    """overlap groups resampled within each cell's test half"""
    rng = np.random.default_rng(5); C = np.zeros((B + 1, len(GR)))
    for c in cells: te = np.array(sorted({GI[px.GROUP[s]] for s in P['split']['cells'][c]['test_segs']})); C[0, te] = 1; np.add.at(C, (np.arange(1, B + 1)[:, None], te[rng.integers(0, len(te), (B, len(te)))]), 1)
    return C
class Read:
    """E(arm, what, amount, bins) -> vector [one value per seed | point | NB bootstrap values]. Sums and differences of such vectors keep all pairing (same groups, same seeds)."""
    def __init__(s, P, R):
        s.R = R; s.cells = list(P['cells']); s.A = sorted({k[2] for k in R if k[0] != 'STEP0'}); s.seeds = sorted({k[3] for k in R if k[0] != 'STEP0'}); s.C = counts(P, s.cells); k = s.k = len(s.seeds); rng = np.random.default_rng(6); s.ix = {n: rng.integers(0, k, (NB, k)) for n in s.A}; s.c = {}
    def __call__(s, arm, w, n, b):
        key = arm, w, n, b
        if key not in s.c:
            x = np.stack([level(*tab(s.R, arm, n if arm != 'STEP0' else 0, z if arm != 'STEP0' else 0, s.cells, w), s.C, b) for z in s.seeds]); m = x.mean(0); j = np.arange(1, NB + 1)
            d = np.take_along_axis(x[:, 1:], s.ix[n].T, 0).mean(0) - m[1:]; s.c[key] = np.concatenate([x[:, 0], m[:1], m[1:] + d * np.sqrt(s.k / (s.k - 1))])           # seeds resampled within the amount; the factor removes the bootstrap's bias at 3 seeds
        return s.c[key]
    def gain(s, arm, n, b, w='u_auc'): return s(arm, w, n, b) - s(arm, dict(u_auc='u_auc0', u_r05='u_r0', u_leg='u_leg0', u_rx='u_r0')[w], n, b)                          # over MEASURED chance
    def slope(s, f): x = np.log2(s.A) - np.mean(np.log2(s.A)); return sum(a * f(n) for a, n in zip(x, s.A)) / (x ** 2).sum()                                          # least squares on log2(amount), three amounts, never 0
    def ci(s, v): z = v[s.k + 1:]; q = np.percentile(z, [2.5, 5, 95, 97.5]); return dict(v=float(v[s.k]), lo=q[0], lb=q[1], ub=q[2], hi=q[3], sd=float(v[:s.k].std(ddof=1)), se=float(z.std()))
fm = lambda d: f"{d['v']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] seed sd {d['sd']:.3f}"
def need(d): return 2.49 * d['se']
def stage1(P, rd):
    """rules (a) and (b) at the largest amount, REAL and NULL_tp only"""
    R = {k: v for k, v in load(P, f'ladder_{rd}').items() if k[2] in (P['N4'], 0)}; arms = {k[0] for k in R} - {'STEP0'}; st0 = any(k[0] == 'STEP0' for k in R); assert arms == {'REAL', 'NULL_tp'}, 'stage 1 holds REAL and NULL_tp only'
    E = Read(P, R); n = P['N4']; assert E.k == 3 and len(R) == 2 * len(E.cells) * 3 + st0 * len(E.cells), 'incomplete'; ci = E.ci; ok = []; print(f'STAGE 1, reader {rd}, {n} crops per cell. Nothing here is on synthetic ink.')
    for b in range(3):
        B = (b,); g, u, d = ci(E.gain('REAL', n, B)), ci(E.gain('NULL_tp', n, B)), ci(E.gain('REAL', n, B) - E.gain('NULL_tp', n, B)); t = ci(E('NULL_tp', 'e_tp_after', n, B) - .5); a_, b_ = bool(g['lb'] > GMIN), bool(u['ub'] < g['v'] / 3); ok += [px.BINS[b]] * (a_ and b_); print(f'== {px.BINS[b]}')
        for a in ('REAL', 'NULL_tp') + (('STEP0',) if st0 else ()): print(f"   {a}: AUC {fm(ci(E(a, 'u_auc', n, B)))} | measured chance {E(a, 'u_auc0', n, B)[E.k]:.3f} | over chance {fm(ci(E.gain(a, n, B)))} | recovery at 5 % FPR {E(a, 'u_r05', n, B)[E.k]:.3f} (chance {E(a, 'u_r0', n, B)[E.k]:.3f}) | LEG70 {E(a, 'u_leg', n, B)[E.k]:.3f} (chance {E(a, 'u_leg0', n, B)[E.k]:.3f})")
        print(f"   (a) REAL lower bound {g['lb']:+.3f} > {GMIN}: {'MET' if a_ else 'NOT MET'} | (b) NULL upper bound {u['ub']:+.3f} < {g['v'] / 3:+.3f}: {'MET' if b_ else 'NOT MET'} | null learned its own task: {'yes' if t['lb'] > 0 else 'NOT SHOWN'} (planted blank, AUC over .5: {fm(t)}) | smallest gain seen with 80 % power {need(d):.3f}")
    json.dump({'reader': rd, 'pass': ok}, open(f"{P['dir']}/runs/STAGE1_{rd}.json", 'w')); print('bins that go on:', ok or f'none: reader {rd} has failed, go to the next one')
def pilot(P, rd):
    R = load(P, f'pilot_{rd}'); cells = sorted({k[1] for k in R}); C = counts(P, cells, 1); v = {n: np.mean([level(*tab(R, 'REAL', n, s, cells, 'u_auc'), C, (1, 2))[0] for s in (91, 92)]) for n in (40, 80, 160, 320)}; print('REAL, mid + strong:', {k: round(float(x), 3) for k, x in v.items()}); s1 = 80 if v[320] - v[80] >= .02 else 40; json.dump(dict(reader=rd, s1=s1), open(f"{P['dir']}/runs/PILOT_{rd}.json", 'w')); print('1x =', s1)
def batch(P, name, rd):
    s1 = json.load(open(f"{P['dir']}/runs/PILOT_{rd}.json"))['s1']; R = {k: v for k, v in load(P, f'{name}_{rd}').items() if k[2] in (0, s1, 2 * s1, 4 * s1)}; E = Read(P, R); A = E.A; st0 = any(k[0] == 'STEP0' for k in R); arms = sorted({k[0] for k in R} - {'STEP0'}); fams = sorted({a.split('_', 1)[1] for a in arms if '_' in a}); ci = E.ci
    assert len(A) == 3 and A[1] == 2 * A[0] and A[2] == 4 * A[0] and E.k >= 3 and 'REAL' in arms and fams and len(R) == len(arms) * len(E.cells) * 3 * E.k + st0 * len(E.cells), 'incomplete batch'
    for b in range(3):
        for w in NAME:
            for a in arms: print(f'{px.BINS[b]:6s} {NAME[w]}, {a}: chance {E(a, dict(u_auc="u_auc0", u_r05="u_r0", u_leg="u_leg0", u_rx="u_r0")[w], A[2], (b,))[E.k]:.3f} |', ' | '.join(f'n{n} {E(a, w, n, (b,))[E.k]:.3f}, over chance {fm(ci(E.gain(a, n, (b,), w)))}' for n in A))
    if st0:                                                                          # readers B and C start from argus3: what was there before any training
        for b in range(3):
            z = E.gain('STEP0', A[2], (b,)); print(f"{px.BINS[b]} STEP 0 (untouched argus3) over chance {fm(ci(z))} | change by training at 4x: " + ', '.join(f"{a} {fm(ci(E.gain(a, A[2], (b,)) - z))}" for a in arms))
    for f in fams:
        nu, sy = f'NULL_{f}', f'SYN_{f}'; print(f'\n== family {f}'); cnt = []
        for b in range(3):
            g = ci(E.gain('REAL', A[2], (b,))); u = ci(E.gain(nu, A[2], (b,))); s = ci(E.slope(lambda n: E.gain('REAL', n, (b,)))); d = ci(E.gain('REAL', A[2], (b,)) - E.gain(nu, A[2], (b,))); ds = ci(E.slope(lambda n: E.gain('REAL', n, (b,)) - E.gain(nu, n, (b,))))
            t = dict(a=bool(g['lb'] > GMIN), b=bool(u['ub'] < g['v'] / 3), c=bool(s['lb'] > 0)); cnt += [b] * all(t.values()); print(f"{px.BINS[b]}: {'COUNTS' if all(t.values()) else 'DOES NOT COUNT -> rank by D3 in this bin'} {t} | REAL over chance {fm(g)} | NULL over chance {fm(u)} | REAL per doubling {fm(s)} | smallest SYN - NULL seen with 80 % power: level {need(d):.3f}, per doubling {need(ds):.3f}")
        hit = [px.BINS[b] for b in range(3) if any(ci(E.gain(nu, n, (b,)))['lb'] > 0 for n in A)]; t = ci(E(nu, f'e_{f}_after', A[2], (0, 1, 2)) - .5); print(' FLAG null-trained detector reads real ink above chance in:', hit or 'no bin', '| null arm learned its own task:', t['lb'] > 0)
        if not cnt: print(' no bin counts: this family is ranked by D3, not by the proxy')
        if sy not in arms or not cnt: continue
        for b in [(x,) for x in cnt] + ([tuple(cnt)] if len(cnt) > 1 else []):
            sc = lambda n: E.gain(sy, n, b) - E.gain(nu, n, b); print(' SCORE (SYN - NULL)', '+'.join(px.BINS[x] for x in b), ' | '.join(f'n{n} {fm(ci(sc(n)))}' for n in A), '| per doubling', fm(ci(E.slope(sc))), '(development number, not a pass rule)')
        b = tuple(cnt); h = ci(E(sy, 'u_auc', A[2], b) - E(sy, f'e_{f}_after', A[2], b)); fa = {n: E(sy, 'w_blob', n, (0,))[E.k] / max(E('REAL', 'w_blob', n, (0,))[E.k], 1e-9) for n in A}; print(' real ink minus its own null planted on held-out windows', fm(h), '| letter-size false blobs on blank, ratio to REAL', {n: round(float(x), 2) for n, x in fa.items()}, 'FLAG > 1.5' if fa[A[2]] > 1.5 else '')
    for a in arms: w = np.concatenate([R[a, c, A[2], s]['w_fx'] for c in E.cells for s in E.seeds]); print(f'false-positive area on blank, threshold from other groups (nominal .05), {a}: mean {w.mean():.3f}, 90th pct {np.percentile(w, 90):.3f}, worst window {w.max():.3f}')
if __name__ == '__main__':
    q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['stage1', 'pilot', 'batch']); q.add_argument('dir'); q.add_argument('name', nargs='+'); q = q.parse_args(); px.guards(); P = px.load_plan(q.dir); assert q.name[-1] in 'ABC'; dict(stage1=stage1, pilot=pilot, batch=batch)[q.cmd](P, *q.name)
