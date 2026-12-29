"""Report-only: numbers-only replay of gen_v07dev placements (no scoring, nothing written but OUT.json) for the bg_match diversity / deployment
checks. DOM 'pub': every 4th D1 TRAIN window of data/d1merged, allow = teacher-blank papyrus, scatter, 4 units per bin. DOM '0211': N crops of
factory.Sampler(256, seed 20261215) (fold-X render px, READ-ONLY; the sampler keeps every crop inside FOLDX and off LIST_070 / LIST_74c px; px are
unlabelled), allow = ones, x_scale = 1 / pitch, the config's own surf_dst and layout (DOM '0211s' = the same with layout 'scatter').
Per unit: source component / segment, share of FLOAT voxels on the planted ink mask x layers mapped onto 6..21 that are < 0 (LO), > the public real
q99.9 of the bin (HI: 205 / 202 / 198) and > the target crop's own q99.9 (HIt; 0211 has no real-ink reference), rms(B_s - B_t) over the halo.
"""
import sys, os, json, glob, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
from scipy import ndimage as ndi
import surf_hook, factory
g = surf_hook.load_hooked(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_v07dev.py'))
OUT, DOM, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); ROOT = 'LABS/first_painters/'; Q = dict(faint=205., mid=202., strong=198.); RES = {}
MAN = json.load(open(ROOT + 'data/cbank/v07tab/BS_MANIFEST.json')); ARMS = [(os.path.basename(c)[:-5], json.load(open(c))) for c in sys.argv[4:]]; BK = g.Bank(ARMS[0][1]['bank']); IX = {it['name']: i for i, it in enumerate(BK.items)}
def targets():
    if DOM == 'pub':
        for d in sorted(glob.glob(ROOT + 'data/d1merged/a8_*'))[::4][:N]:
            t = np.load(d + '/truth.npy'); pap = np.load(d + '/pap.npy').astype(bool); yield os.path.basename(d), np.load(d + '/sv.npy'), (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap, None
    else:
        s = factory.Sampler(256, 20261215)
        for i in range(N): T, y, x, bg, p = s.draw(); yield f'{T}_{y}_{x}', bg, np.ones(bg.shape[1:], bool), p
prof = []
for ti, (nm, bg, allow, pitch) in enumerate(targets()):
    for arm, c0 in ARMS:
        cfg = g.public_variant(c0) if DOM == 'pub' else dict(g.cfg_full(c0), x_scale=1. / pitch, **(dict(layout='scatter') if DOM == '0211s' else {}))
        off = cfg['surf_src'] - cfg['surf_dst'] - cfg['depth_shift']; jl = [l for l in range(bg.shape[0]) if 6 <= l + off < 22]; bank = g.Bank(cfg['bank'], exclude_wins={nm})
        if arm == ARMS[0][0]: qt = float(np.percentile(bg[jl][:, allow], 99.9)); prof.append(bg[:, allow].mean(1).round(1).tolist())
        for st in Q:
            _, _, U, _ = g.plant(bg, allow, bank, dict(cfg, strength_mix={st: 1.0}), np.random.default_rng([ti, len(st)]), None, n=4)
            assert len(U) == len(g.HK)
            for u, p in zip(U, g.HK):
                w = p['wv'] ; f = (p['blk'].astype(np.float32) + w * (p['Bt'].astype(np.float32) - p['blk']) + p['aR'])[jl][:, p['mk']]
                dl, hc, bs = g.bm_comp(BK, IX[u['src']], cfg, MAN, bg.shape[0], jl)
                RES.setdefault(arm, []).append(dict(t=nm, y0=u['y0'], x0=u['x0'], h=u['h'], w=u['w'], st=st, src=u['src'], seg=u['seg'], n=int(f.size), lo=int((f < 0).sum()), hi=int((f > Q[st]).sum()), hit=int((f > qt).sum()), rms=g.bm_rms(bg, jl, u['y0'], u['x0'], dl, hc, bs, 12.0), a=u['amp'], bm_n=u.get('bm_n')))
    if ti % 10 == 0: print(ti, nm, flush=True)
json.dump(dict(doc=__doc__, gen_md5=g.file_md5(g.__file__), dom=DOM, n_targets=ti + 1, target_profiles=prof, units=RES), open(OUT, 'w'))
eff = lambda x: 1 / sum((v / len(x)) ** 2 for v in __import__('collections').Counter(x).values())
rb = np.random.default_rng(0); print('DOM', DOM, 'targets', ti + 1)
def ci(U):   # target-block bootstrap
    T = sorted({u['t'] for u in U}); by = {t: [u for u in U if u['t'] == t] for t in T}; v = []
    for _ in range(1000): x = [u for t in rb.choice(T, len(T)) for u in by[t]]; v.append(sum(u['lo'] + u['hi'] for u in x) / sum(u['n'] for u in x))
    return np.percentile(v, [2.5, 97.5]).round(4).tolist()
for arm in RES:
    for st in (*Q, 'all'):
        U = [u for u in RES[arm] if st in ('all', u['st'])]
        if not U: continue
        n = sum(u['n'] for u in U); s = [u['src'] for u in U]; top = __import__('collections').Counter(s).most_common(1)[0][1]
        pool = [BK.items[i]['name'] for k in Q if st in ('all', k) for i in BK.by[k]]; e0 = np.mean([eff(list(rb.choice(pool, len(s)))) for _ in range(200)])
        print(f"{arm:16s} {st:6s} units {len(U):4d} LO {sum(u['lo'] for u in U) / n:.4f} HI {sum(u['hi'] for u in U) / n:.4f} sum {sum(u['lo'] + u['hi'] for u in U) / n:.4f} CI {ci(U)} HIt {sum(u['hit'] for u in U) / n:.4f} rms p10/50/90 {np.percentile([u['rms'] for u in U], [10, 50, 90]).round(1)} | a med {np.median([u['a'] for u in U]):.2f} | comps {len(set(s))} eff {eff(s):.0f} (uniform draw, same n: {e0:.0f}) top share {top / len(s):.2f} | segs {len({u['seg'] for u in U})} eff {eff([u['seg'] for u in U]):.1f}")
