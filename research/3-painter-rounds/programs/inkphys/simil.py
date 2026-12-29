"""lab inkphys simil.py: outline similarity, real vs fake (P4A): nearest-neighbour shape distance (inkphys_dials.shape_dist = 1 - soft IoU on canon24) within each set and fake -> real,
"""
import sys, os, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import inkphys_dials as IP, diff
R, F = np.load(sys.argv[1]), np.load(sys.argv[2]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 500; rng = np.random.default_rng(3)
def canon(D):
    K = D['K']; ok = list(range(len(K)))          # padding never touches K: no crop is dropped (no size selection)
    ok = rng.choice(ok, min(N, len(ok)), replace=False); return np.stack([IP.canon24(diff.own_comp(K[i])).astype(np.float32) for i in ok])
cr, cf = canon(R), canon(F)
def D(a, b):          # = 1 - sum(min) / sum(max), as inkphys_dials.shape_dist; chunked (memory)
    out = np.empty((len(a), len(b)), np.float32)
    for i in range(0, len(a), 25):
        x = a[i:i + 25, None]; out[i:i + 25] = 1 - np.minimum(x, b[None]).sum(-1) / np.maximum(np.maximum(x, b[None]).sum(-1), 1e-9)
    return out
drr = D(cr, cr); np.fill_diagonal(drr, 9); dff = D(cf, cf); np.fill_diagonal(dff, 9); dfr = D(cf, cr)
q = lambda x: dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)), share_below_010=float((x < .10).mean()))
out = dict(n=[len(cr), len(cf)], nn_real_within=q(drr.min(1)), nn_fake_within=q(dff.min(1)), nn_fake_to_real=q(dfr.min(1)), nn_real_to_fake=q(dfr.min(0)),
           code=hashlib.md5(open(__file__, 'rb').read()).hexdigest())
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out))
