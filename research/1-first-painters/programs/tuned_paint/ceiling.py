"""Can T_theta reach argus3's ink cue at all? CMA-ES per bin on A1 crops (probe fitted on A2 real / blank) minimising W1(synth logits, real logits); then A2 crops (probe fitted on A1): AUC synth vs blank, real vs
"""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
from judge import *; import family2 as T, time
st, LA, GE, SD = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); dev = 'mps'; A3.load(dev, 4); O = f'{ROOT}/data/A'; os.makedirs(f'{ROOT}/data/ceiling', exist_ok=True)
rec = json.load(open(f'{O}/rec.json'))['rec']; sv = np.load(f'{O}/sv.npy', mmap_mode='r'); own = np.load(f'{O}/own.npy'); SG = np.array([r['seg'] for r in rec]); ST = np.array([r['st'] for r in rec]); segs = sorted(set(SG)); random.Random('TUNERS-A12').shuffle(segs); h1 = np.isin(SG, segs[::2])
z = np.load(f'{ROOT}/data/diag0_feats.npz'); PF, NF = z['none_p'], z['none_n']; w = np.array([1 / (ST == s).sum() for s in ST])
fit = lambda q: fit_lr(np.r_[PF[q], NF[q]], np.r_[w[q], w[q]], np.r_[np.ones(q.sum()), np.zeros(q.sum())], 1. / len(PF)); PRB = {1: fit(~h1), 2: fit(h1)}; c = slice(48, 208); rng = np.random.default_rng([SD, zlib.crc32(st.encode())])
cm = np.zeros((256, 256), bool); cm[60:196, 60:196] = 1
def synth(ix, Th, k, seed, strength=1., ch=16):
    """planted copies of blank k: returns features, rms (layers 6-21, on the mask)"""
    F_, R = [], []
    for i in range(0, len(ix), ch):
        j = ix[i:i + ch]; x = torch.from_numpy(np.stack([np.array(sv[q, k]) for q in j])).to(dev).float(); tv = torch.from_numpy(own[j] * cm).to(dev)[:, c, c]; s_ = strength[i:i + ch] if isinstance(strength, np.ndarray) else strength
        y = T.apply(T.prep(x[..., c, c]), tv, torch.from_numpy(np.repeat(Th[None], len(j), 0)).float().to(dev), seed + i, strength=s_); m = (tv >= 128)[:, None].float(); R.append(torch.sqrt((((y - x[..., c, c]) ** 2)[:, 6:22] * m).sum((1, 2, 3)) / (16 * m.sum((1, 2, 3)))).cpu().numpy()); x[..., c, c] = y; F_.append(a3feat(x))
    return np.concatenate(F_), np.concatenate(R)
i1, i2 = np.nonzero((ST == st) & h1)[0], np.nonzero((ST == st) & ~h1)[0]; L1, L2 = PRB[1], PRB[2]; r1 = L1(PF[i1]); lim = np.percentile(np.r_[r1, L1(NF[i1])], [1, 99]); t0 = time.time()
def obj(Th, q, seed):
    f, rm = synth(i1[q], Th, 1 + seed % 3, seed); s = np.clip(L1(f), *lim); return float(np.abs(np.sort(s) - np.sort(np.clip(r1[q], *lim))).mean()), float(s.mean()), float(rm.mean())
d = T.D; enc = lambda th: (th - T.LO) / (T.HI - T.LO); dec = lambda u: T.LO + np.clip(u, 0, 1) * (T.HI - T.LO); m, sg = enc(T.NEUTRAL) * .8 + .1, .25; mu = LA // 2; W = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); W /= W.sum(); me = 1 / (W ** 2).sum()
cc, cs = 4 / (d + 4), (me + 2) / (d + me + 5); c1, cmu = 2 / ((d + 1.3) ** 2 + me), min(.5, 2 * (me - 2 + 1 / me) / ((d + 2) ** 2 + me)); sep = (d + 2) / 3; c1, cmu = min(1, c1 * sep), min(1 - c1, cmu * sep); ds = 1 + cs; C_ = np.ones(d); ps = pc = np.zeros(d); chi = np.sqrt(d) * (1 - 1 / (4 * d)); hist = []
n = min(32, len(i1)); q0 = rng.permutation(len(i1))[:n]; print(st, 'A1', len(i1), 'A2', len(i2), 'identity W1', round(float(np.abs(np.sort(L1(NF[i1])) - np.sort(r1)).mean()), 3), 'real mean', round(r1.mean(), 2), 'blank mean', round(L1(NF[i1]).mean(), 2), flush=True)
for g in range(GE):
    q = rng.permutation(len(i1))[:n]; Z = rng.normal(size=(LA, d)); X = m + sg * np.sqrt(C_) * Z; v = [obj(dec(x), q, 1000 * SD + g) for x in X]; pen = ((X - np.clip(X, 0, 1)) ** 2).sum(1); f = np.array([a[0] for a in v]) + pen; o = np.argsort(f)[:mu]; m0 = m; m = W @ X[o]; y = (m - m0) / sg
    ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * y / np.sqrt(C_); pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * me) * y; C_ = (1 - c1 - cmu) * C_ + c1 * pc ** 2 + cmu * (W @ ((X[o] - m0) / sg) ** 2); sg = min(.5, sg * np.exp(cs / ds * (np.linalg.norm(ps) / chi - 1)))
    hist += [np.r_[dec(x), a] for x, a in zip(X, v)]
    if g % 5 == 4: print(g + 1, round(time.time() - t0), 's W1 best / median', round(f.min(), 3), round(np.median(f), 3), 'mean logit', round(np.mean([a[1] for a in v]), 2), 'rms', round(np.mean([a[2] for a in v]), 1), 'sg', round(sg, 3), flush=True)
th = dec(m); out = {}
for nm, ix, L in (('A1', i1, L1), ('A2', i2, L2)):
    f, rm = synth(ix, th, 1, 77); s = L(f); b = L(np.concatenate([NF[ix]])); r = L(PF[ix]); sh = []
    for k in range(4):      # rms-matched sham: random theta, scaled per crop to the winner's rms change
        t = dec(rng.random(d)); _, r0 = synth(ix, t, 1, 99 + k); lam = torch.from_numpy(np.clip(rm / np.maximum(r0, 1e-3), 0, 3)).float().to(dev).view(-1, 1, 1).cpu().numpy(); fs = []
        for i in range(0, len(ix), 16): fs.append(synth(ix[i:i + 16], t, 1, 99 + k, strength=torch.from_numpy(lam[i:i + 16]).to(dev))[0])
        sh.append(bauc(L(np.concatenate(fs)), b, SG[ix]))
    out[nm] = dict(pc=bauc(r, b, SG[ix]), synth_vs_blank=bauc(s, b, SG[ix]), real_vs_synth=bauc(r, s, SG[ix]), sham_vs_blank=sh, rms=float(rm.mean())); print(nm, json.dumps(out[nm]), flush=True)
print('theta', {n_: round(float(v), 2) for n_, v in zip(T.NAMES, th)}); np.savez(f'{ROOT}/data/ceiling/{st}_s{SD}.npz', theta=th, hist=np.array(hist)); json.dump(out, open(f'{ROOT}/data/ceiling/{st}_s{SD}.json', 'w')); open(f'{ROOT}/logs/TRIES.tsv', 'a').write(f'ceiling_argus3_A\t{st}\t{LA * GE}\n')
