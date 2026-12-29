"""Signature: real ink vs matched blank, per bin; segment bootstrap CI; NULL = blank1 vs blank2 under the same masks. Split A only."""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
from common import *; import torch, time; from feats import *
torch.set_num_threads(6); O = f'{ROOT}/data/A'; J = json.load(open(f'{O}/rec.json')); rec = J['rec']; assert J['split'] == 'A'
sv = np.load(f'{O}/sv.npy', mmap_mode='r'); own = np.load(f'{O}/own.npy'); t = np.load(f'{O}/t.npy'); c = slice(64, 192); t0 = time.time(); FT = []
flip = np.array([r['seg'] == 'PLACE' for r in rec])
for k in range(4):
    R = []
    for i in range(0, len(rec), 20):
        x = torch.from_numpy(np.array(sv[i:i + 20, k][..., c, c])); fl = torch.from_numpy(flip[i:i + 20]); x[fl] = x[fl].flip(1)
        R.append(feats(x, torch.from_numpy(own[i:i + 20][:, c, c] >= 128), torch.from_numpy(t[i:i + 20][:, c, c] >= 128)).numpy())
    FT.append(np.concatenate(R))
FT = np.stack(FT, 1); np.save(f'{O}/feat.npy', FT); print('feat', FT.shape, round(time.time() - t0, 1), 's', 'nan', np.isnan(FT).sum())
ST = np.array([r['st'] for r in rec]); SG = np.array([r['seg'] for r in rec]); segs = sorted(set(SG)); rng = np.random.default_rng(1215); D = [rng.integers(len(segs), size=len(segs)) for _ in range(1000)]
def boot(d, sg):
    S = np.stack([np.nansum(d[sg == s], 0) for s in segs]); n = np.array([(sg == s).sum() for s in segs]); b = np.stack([S[q].sum(0) / max(n[q].sum(), 1) for q in D]); return np.percentile(b, [2.5, 97.5], axis=0)
out = {}
for st in BINS:
    q = ST == st; F0 = FT[q]; sc = F0[:, 1:].reshape(-1, FT.shape[2]).std(0); d = (F0[:, 0] - F0[:, 1:].mean(1)) / sc; nl = (F0[:, 1] - F0[:, 2:].mean(1)) / sc
    c1, c2 = boot(d, SG[q]), boot(nl, SG[q]); out[st] = {n: dict(eff=float(d[:, i].mean()), ci=c1[:, i].tolist(), null=float(nl[:, i].mean()), null_ci=c2[:, i].tolist(), sd_blank=float(sc[i]), sd_ratio=float(F0[:, 0, i].std() / sc[i])) for i, n in enumerate(NAMES)}
    sig = [n for n in NAMES if out[st][n]['ci'][0] * out[st][n]['ci'][1] > 0]; ns = [n for n in NAMES if out[st][n]['null_ci'][0] * out[st][n]['null_ci'][1] > 0]
    print(f'== {st} n {q.sum()} crops, {len(set(SG[q]))} segs; CI excludes 0: {len(sig)}/{len(NAMES)} (null {len(ns)})')
    for n in sorted(NAMES, key=lambda n: -abs(out[st][n]['eff']))[:22]: o = out[st][n]; print(f"  {n:14s} {o['eff']:+.2f} [{o['ci'][0]:+.2f},{o['ci'][1]:+.2f}] null {o['null']:+.2f} [{o['null_ci'][0]:+.2f},{o['null_ci'][1]:+.2f}] sdr {o['sd_ratio']:.2f}")
json.dump(out, open(f'{ROOT}/data/SIGNATURE_A.json', 'w'), indent=1)
