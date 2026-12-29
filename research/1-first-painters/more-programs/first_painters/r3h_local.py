"""DIAGNOSTIC ONLY (coordinator follow-up): R3 depth of max re-expressed relative to each crop's OWN measured surface h (label-free).
h = r3pub.hstats / shell_op.surface_h (sigma-1 3-D smoothed render, half-max rising edge from the air side, sigma-2 in-plane), s0 = 11, air side
from data. Real: R3v2 result's real crops (T16, 384 x 384, read-only render). Synthetic: the result's mix_synth crops (T20-22 backgrounds,
unplanted). Stroke-local h = median h within R px of the stroke centroid (same rule both sides). rel = l* - h_local, l* = depth + 11.
Writes logs/r3h_local_<tag>.json only."""
import sys, os, json
sys.dont_write_bytecode = True; os.environ.setdefault('OMP_NUM_THREADS', '6')
import numpy as np, zarr
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3, shell_op as SO
REND = r3.REND; S = 384; MG = 48; RAD = 24; LOG = 'LABS/first_painters/logs'
def hcrop(T, y0, x0):
    bg = np.asarray(zarr.open_group(f'{REND}/{T}.zarr', mode='r')['0'][:, y0:y0 + S, x0:x0 + S]); svf = bg.astype(np.float32)
    ok = np.ones((S, S), bool); ok[:8] = ok[-8:] = False; ok[:, :8] = ok[:, -8:] = False
    sgn, _ = SO.air_side(svf, ok, 11.0); p = SO.smooth3(svf, 1.0); h, v = SO.surface_h(p, sgn, 11.0); return h, sgn, v
def local(h, y, x):
    yy, xx = np.ogrid[:S, :S]; m = (yy - y) ** 2 + (xx - x) ** 2 <= RAD ** 2; return float(np.median(h[m]))
def ci(v, nb=4000, seed=0):
    rng = np.random.default_rng(seed); b = [np.median(rng.choice(v, len(v))) for _ in range(nb)]; return [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]
def main(path, tag):
    R = json.load(open(path)); out = dict(DIAGNOSTIC_ONLY=True, source=path)
    # real
    crops = R['real']['crops']; HR = []
    for (y, x) in crops: HR.append(hcrop('T16', y, x))
    hint = np.concatenate([h[MG:S - MG, MG:S - MG].ravel() for h, _, _ in HR])
    rr = []
    for s in R['real_strokes']:
        k = next((i for i, (y, x) in enumerate(crops) if y + MG <= s['y'] < y + S - MG and x + MG <= s['x'] < x + S - MG), None)
        if k is None: k = int(np.argmin([abs(s['y'] - y - S / 2) + abs(s['x'] - x - S / 2) for y, x in crops]))
        y, x = crops[k]; hl = local(HR[k][0], min(max(s['y'] - y, 0), S - 1), min(max(s['x'] - x, 0), S - 1)); ls = s['depth'] + 11
        rr.append(dict(ls=ls, h=hl, rel=ls - hl, prof=s['prof']))
    # synthetic (full mix)
    sc = R['mix_synth']['crops']; cache = {}; sr = []
    for s in R['mix_strokes']:
        c = sc[s['crop']]; assert c['turn'] == s['turn']
        if s['crop'] not in cache: cache[s['crop']] = hcrop(c['turn'], c['y0'], c['x0'])
        hl = local(cache[s['crop']][0], s['y'], s['x']); ls = s['depth'] + 11; sr.append(dict(ls=ls, h=hl, rel=ls - hl, prof=s['prof']))
    hs = np.concatenate([h[MG:S - MG, MG:S - MG].ravel() for h, _, _ in cache.values()])
    q = lambda v: np.round(np.percentile(v, [25, 50, 75]), 2).tolist()
    out['h_real_T16'] = dict(n_crops=len(HR), air_high=int(sum(g > 0 for _, g, _ in HR)), q25_50_75=q(hint), crop_medians_q=q([np.median(h[MG:-MG, MG:-MG]) for h, _, _ in HR]))
    out['h_syn_crops'] = dict(n_crops=len(cache), air_high=int(sum(g > 0 for _, g, _ in cache.values())), q25_50_75=q(hs))
    for k in ('ls', 'h', 'rel'):
        a = np.array([r[k] for r in rr]); b = np.array([r[k] for r in sr]); t = stats.ks_2samp(a, b)
        out[k] = dict(real=q(a), real_med_ci=ci(a), syn=q(b), syn_med_ci=ci(b), KS_D=float(t.statistic), KS_p=float(t.pvalue), n=[len(a), len(b)])
    rg = np.arange(-8, 9)
    for nm, rows in (('real', rr), ('syn', sr)):
        P = np.array([np.interp(r['h'] + rg, np.arange(23), r['prof'], left=np.nan, right=np.nan) for r in rows])
        out[f'meanprof_rel_{nm}'] = dict(r=rg.tolist(), mean=np.round(np.nanmean(P, 0), 2).tolist(), argmax_r=int(rg[np.nanargmax(np.nanmean(P, 0))]),
                                          mean_abs=np.round(np.mean([r['prof'] for r in rows], 0), 2).tolist())
    json.dump(out, open(f'{LOG}/r3h_local_{tag}.json', 'w'), indent=1, default=float)
    print(tag, json.dumps({k: v for k, v in out.items() if not k.startswith('meanprof')}, default=float))
    for nm in ('real', 'syn'): print(nm, 'mean prof vs r (l - h):', out[f'meanprof_rel_{nm}']['mean'], 'argmax r', out[f'meanprof_rel_{nm}']['argmax_r'])
    print(nm, 'abs mean prof argmax layers: real', int(np.argmax(out['meanprof_rel_real']['mean_abs'])), 'syn', int(np.argmax(out['meanprof_rel_syn']['mean_abs'])))
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
