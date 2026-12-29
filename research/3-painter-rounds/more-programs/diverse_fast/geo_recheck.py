"""re-computes two GEO_A grid points (Round 2 and the pick) with variety.py as CHECKED (b3888210) and compares with GEO_A.json 549ddc90 exactly (PF0_DIVERSE_A1 2)."""
import sys, json, hashlib, numpy as np
sys.argv = ['geo.py', 'A']; sys.path.insert(0, 'LABS/diverse_fast')
import geo as G
hashlib.md5(open(G.VA.__file__, 'rb').read()).hexdigest() == 'b3888210ec22b58d461194ad792f9143' or sys.exit('variety not b3888210')
J = json.load(open('out/GEO_A.json')); lab = np.asarray(np.load(G.SIDE['A']['hosts'][0])['lab']); bins_ = np.load(G.ITEMS[0])['items'][:, 0]; faint = np.flatnonzero(bins_ == 0)
ok = G.dv.usable(lab, G.MIN); cum, _ = G.dv.pool_weights(lab, ok, J['area_bins']); Mz = lambda it: np.zeros((160, 160), bool); out = []
for SP, SS, SR, SW in ((False, 0.0, 0.0, 0.0), (True, 0.1, 30.0, 0.0)):
    D = dict(G.dv.OFF, SP=J['area_bins'] if SP else False, SS=SS, SR=SR, SW=SW); rg = np.random.default_rng([G.GSEED, int(SP), int(SS * 100), int(SR), int(SW * 10)]); S, C = [], []
    while len(S) < J['n']:
        i0 = int(faint[rg.integers(len(faint))])
        if (lab[i0] == 1).sum() < 2 * G.MIN: continue
        g = G.dv.draw_shape(rg, D, lab, Mz, cum, i0, G.MIN) if G.dv.shape_on(D) else (i0, None)
        if g is None: continue
        K = (lab[i0] == 1) if g[1] is None else g[1]; Ko = G.dv.own_comp(K); S.append(G.BA.shape_stats(Ko)); C.append(G.VA.canon(np.pad(Ko, 20)))
    S = np.array(S, float); C = np.stack(C)
    if not G.dv.shape_on(D): hs = [hashlib.md5(c.tobytes()).hexdigest() for c in C]; uh = {}; ids = np.array([uh.setdefault(h, len(uh)) for h in hs]); U = np.stack([C[np.flatnonzero(ids == u)[0]] for u in range(len(uh))])
    else: U, ids = C, np.arange(len(C))
    dvs = G.VA.diversity(U, ids); v = [G.VA.w90(S[:, 0]), G.VA.w90(S[:, 1]), G.VA.w90(S[:, 2]), G.VA.w90(S[:, 5]), G.VA.axsd(S[:, 4]), float(np.median(dvs['near_copy'])), float(np.median(dvs['nn_median']))]
    r = [x for x in J['results'] if (x['SP'], x['SS'], x['SR'], x['SW']) == (SP, SS, SR, SW)][0]; old = list(r['vals'].values()); same = all(abs(a - b) < 1e-9 for a, b in zip(v, old)); out.append(same); print(SP, SS, SR, SW, 'SAME' if same else f'DIFF {v} vs {old}', flush=True)
print('RECHECK', 'PASS' if all(out) else 'FAIL')
