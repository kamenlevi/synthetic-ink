"""lab inkphys framecheck.py: is inkphys surface_map usable on P4A SVs? flip share and the strong-vs-faint positive control in two frames:
'own' = per-pixel surface_map of the crop (smoothed 4 px), offsets toward larger layer index; 'esurf_group' = diff2's frame (per-window median of efree.surface of far bare papyrus).
"""
import sys, os, json, hashlib, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import inkphys_dials as IP, diff2 as D2
def run(p):
    D = D2.load(p, 'win'); n = len(D['X']); zo = np.array([D2.zc_crop(D['X'][i], D['K'][i], D['bare'][i], D['other'][i], D['valid'][i]) for i in range(n)])
    zg = {g: np.nanmedian(zo[D['g'] == g]) for g in np.unique(D['g'])}; fl, own, grp, farprof = [], [], [], []
    for i in range(n):
        Xf, K, sd, M = D2.prep(D['X'][i], D['K'][i], D['bare'][i], D['other'][i], D['valid'][i]); ring = M['ring']
        if ring.sum() < 150 or M['far'].sum() < 100: continue
        s, f = IP.surface_map(D['X'][i]); fl.append(f); fin = np.isfinite(s)
        if fin.mean() > .05:
            s = cv2.GaussianBlur(np.where(fin, s, np.median(s[fin])).astype(np.float32), (0, 0), 4.0); z = np.clip(s + 1, 0, 15.999); i0 = np.floor(z).astype(int); w = z - i0
            L = np.take_along_axis(Xf, i0[None], 0)[0] * (1 - w) + np.take_along_axis(Xf, (i0 + 1)[None], 0)[0] * w; own.append(L[K].mean() - L[ring].mean())
        st = D2.stack(Xf, zg[D['g'][i]]); grp.append(st[4][K].mean() - st[4][ring].mean()); farprof.append(Xf[:, M['far']].mean(1))
    q = lambda x: dict(mean=float(np.mean(x)), se=float(np.std(x) / np.sqrt(len(x))), n=len(x))
    return dict(flip_share=float(np.mean(fl)), own_frame_con_o1=q(own), esurf_group_con_o1=q(grp), far_profile_mean=np.round(np.mean(farprof, 0), 1).tolist())
out = dict(faint=run(sys.argv[1]), strong=run(sys.argv[2]), code=hashlib.md5(open(__file__, 'rb').read()).hexdigest(), inputs=[sys.argv[1], hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest(), sys.argv[2], hashlib.md5(open(sys.argv[2], 'rb').read()).hexdigest()])
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out))
