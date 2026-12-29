"""Main funnel, stages 1 + 2 joined: per generation NC candidates are scored on signature + 6 raw cues (stage 1, no judge), the best NA of them (with a ridge surrogate of the argus3 term) go to argus3 (stage 2). CMA-ES, half A1.
"""
import sys; BIN, WA, WS, WK, GEN_, SEED_ = sys.argv[1], *map(float, sys.argv[2:5]), int(sys.argv[5]), int(sys.argv[6]); sys.argv = ['x', BIN, '16', '1', str(SEED_)]
src = open('LABS/TUNERS/code/ceiling.py').read(); exec(src.split("d = T.D; enc")[0]); import feats as FE; from cues import *; from place import *
from concurrent.futures import ThreadPoolExecutor
NC, NA, NB = 64, 16, 32; WR, RMAX = 1., 12.; OUTD = f'{ROOT}/data/search2'; os.makedirs(OUTD, exist_ok=True); cr = slice(96, 160); M = own >= 128; d = T.D; TAG = f'{BIN}_a{WA:g}s{WS:g}k{WK:g}_s{SEED_}'
def fe(x, ix): return np.concatenate([FE.feats(x[i:i + 16][..., 72:184, 72:184], torch.from_numpy(M[ix[i:i + 16]][:, 72:184, 72:184]).to(dev)).float().cpu().numpy() for i in range(0, len(x), 16)])
X0 = {k: np.stack([np.array(sv[q, k]) for q in i1]) for k in range(4)}; tod = lambda k, q: torch.from_numpy(X0[k][q]).to(dev).float()
SR = fe(torch.from_numpy(X0[0]).float().to(dev), i1) if len(i1) <= 0 else np.concatenate([fe(tod(0, np.arange(i, min(i + 16, len(i1)))), i1[i:i + 16]) for i in range(0, len(i1), 16)])
SB = np.concatenate([fe(tod(k, np.arange(i, min(i + 16, len(i1)))), i1[i:i + 16]) for k in (1, 2, 3) for i in range(0, len(i1), 16)]); CRl = np.array([cue_row(X0[0][j][:, cr, cr], M[i][cr, cr]) for j, i in enumerate(i1)])
mu_, sd_ = SB.mean(0), SB.std(0) + 1e-3; Zb = (SB - mu_) / sd_; ev, V = np.linalg.eigh(.7 * np.cov(Zb.T) + .3 * np.eye(Zb.shape[1])); Wm = V / np.sqrt(ev)
GEO = [geo(own[i][64:192, 64:192] >= 128) for i in i1]; MK = [own[i][64:192, 64:192] >= 128 for i in i1]
def plc(P_, idx, thr): return np.array([place(P_[e], MK[j], GEO[j], thr) for e, j in enumerate(idx)])
RP, RC, BP, BC = [], [], [], []
for k, (p_, c_) in enumerate(((RP, RC), (BP, BC))):
    for i in range(0, len(i1), 16): x_ = tod(k, np.arange(i, min(i + 16, len(i1)))); a3feat(x_); p_.append(torch.cat(LASTP).numpy()); c_.append(ctfield(x_))
RP, RC, BP, BC = map(np.concatenate, (RP, RC, BP, BC)); _th = np.linspace(.1, .9, 17); THR = _th[np.argmax([np.mean([(RP[e][GEO[e][0]] > t_).mean() - (RP[e][GEO[e][1]] > t_).mean() for e in range(len(i1)) if GEO[e][0].sum() > 30 and GEO[e][1].sum() > 30]) for t_ in _th])]; CTH = float(np.median(RC)); al = np.arange(len(i1))
PR_, PB_, CR_, CB_ = plc(RP, al, THR), plc(BP, al, THR), plc(RC, al, CTH), plc(BC, al, CTH)
def w1(a, b): ok = ~(np.isnan(a) | np.isnan(b)); return np.abs(np.sort(a[ok]) - np.sort(b[ok])).mean()
def pl_loss(Y, R, B): return float(np.mean([w1(Y[:, k], R[:, k]) / max(w1(B[:, k], R[:, k]), .25 * np.nanstd(R[:, k])) for k in range(4)]))
def Jsig(Y, R):
    D_ = ((Y - R) / sd_) @ Wm; n_ = len(D_); return float((D_.mean(0) ** 2).sum() - D_.var(0, ddof=1).sum() / n_) + float(((np.log((Y / sd_).std(0) + .05) - np.log((R / sd_).std(0) + .05)) ** 2).mean())
nb = len(i1); Jb = np.mean([Jsig(SB[k * nb:(k + 1) * nb], SR) for k in range(3)]); pool = ThreadPoolExecutor(4)
enc = lambda th: (th - T.LO) / (T.HI - T.LO); dec = lambda u: T.LO + np.clip(u, 0, 1) * (T.HI - T.LO); m, sg = enc(T.NEUTRAL) * .8 + .1, .2; LA = NA; mu = LA // 2; W = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); W /= W.sum(); me = 1 / (W ** 2).sum()
cc, cs = 4 / (d + 4), (me + 2) / (d + me + 5); c1, cmu = 2 / ((d + 1.3) ** 2 + me), min(.5, 2 * (me - 2 + 1 / me) / ((d + 2) ** 2 + me)); sep = (d + 2) / 3; c1, cmu = min(1, c1 * sep), min(1 - c1, cmu * sep); ds = 1 + cs; C_ = np.ones(d); ps = pc = np.zeros(d); chi = np.sqrt(d) * (1 - 1 / (4 * d)); H1, H2 = [], []; HX, HY = [], []
idW = float(np.abs(np.sort(L1(NF[i1])) - np.sort(r1)).mean()); print('map threshold', THR, 'placement medians real / blank: map', np.round(np.nanmedian(PR_, 0), 2), np.round(np.nanmedian(PB_, 0), 2), 'CT', np.round(np.nanmedian(CR_, 0), 2), np.round(np.nanmedian(CB_, 0), 2)); print(TAG, 'A1', nb, 'J blank', round(Jb, 3), 'W1 blank', round(idW, 3), flush=True); t0 = time.time()
for g in range(GEN_):
    q = np.sort(rng.permutation(nb)[:NB]); kb = 1 + g % 3; x = tod(kb, q); P = [T.prep(x[i:i + 16][..., c, c]) for i in range(0, len(q), 16)]; tv = torch.from_numpy(own[i1[q]] * cm).to(dev)[:, c, c]; Z = rng.normal(size=(NC, d)); U_ = m + sg * np.sqrt(C_) * Z; TH = dec(U_); st1 = np.zeros((NC, 2 + 6 + 2))
    def syn(th, s):
        y = x.clone(); Th_ = torch.from_numpy(np.repeat(th[None], 16, 0)).float().to(dev)
        for k, p in enumerate(P): n_ = len(p['x']); y[k * 16:k * 16 + n_][..., c, c] = T.apply(p, tv[k * 16:k * 16 + n_], Th_[:n_], s + k)
        return y
    for j in range(NC):
        y = syn(TH[j], 1000 * SEED_ + g); J_ = Jsig(fe(y, i1[q]), SR[q]); yb = y[..., cr, cr].byte().cpu().numpy(); cv = np.array(list(pool.map(lambda e: cue_row(yb[e], M[i1[q[e]]][cr, cr]), range(len(q)))))
        a = [abs(auc(cv[:, k][~np.isnan(cv[:, k])], CRl[q][:, k][~np.isnan(CRl[q][:, k])]) - .5) for k in range(6)]; st1[j] = [J_, sum(max(0, v - .06) for v in a) / .1, *a, pl_loss(plc(ctfield(y), q, CTH), CR_[q], CB_[q]), float(torch.sqrt(((y - x)[:, 6:22, 96:160, 96:160] ** 2).mean()))]
    S_ = WS * np.maximum(0, st1[:, 0] - Jb) + WK * (st1[:, 1] + np.maximum(0, st1[:, 8] - 1)) + WR * np.maximum(0, st1[:, 9] - RMAX) / 5; pred = 0
    if len(HX) >= 96:
        fX = lambda u: np.c_[u - .5, (u - .5) ** 2]; A_ = fX(np.array(HX)); am, ys = A_.mean(0), np.array(HY); b_ = np.linalg.solve((A_ - am).T @ (A_ - am) + 1. * np.eye(A_.shape[1]), (A_ - am).T @ (ys - ys.mean())); pred = WA * ((fX(np.clip(U_, 0, 1)) - am) @ b_)
    sel = np.argsort(S_ + pred)[:NA]; L_ = []
    for j in sel:
        f = a3feat(syn(TH[j], 1000 * SEED_ + g)); pa = pl_loss(plc(torch.cat(LASTP).numpy(), q, THR), PR_[q], PB_[q]); s = np.clip(L1(f), *lim); a = float(np.abs(np.sort(s) - np.sort(np.clip(r1[q], *lim))).mean()) / idW; a0 = a; a = .5 * a + .5 * pa; L_.append(WA * a + S_[j]); HX.append(np.clip(U_[j], 0, 1)); HY.append(a); H2.append(np.r_[TH[j], a0, st1[j], pa, g])
    H1 += [np.r_[a_, b] for a_, b in zip(TH, st1)]; L_ = np.array(L_) + ((U_[sel] - np.clip(U_[sel], 0, 1)) ** 2).sum(1); o = sel[np.argsort(L_)[:mu]]; m0 = m; m = W @ U_[o]; y_ = (m - m0) / sg
    ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * y_ / np.sqrt(C_); pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * me) * y_; C_ = (1 - c1 - cmu) * C_ + c1 * pc ** 2 + cmu * (W @ ((U_[o] - m0) / sg) ** 2); sg = min(.5, sg * np.exp(min(1, cs / ds * (np.linalg.norm(ps) / chi - 1))))
    if g % 4 == 3 or g == GEN_ - 1:
        e = np.array(H2)[-NA:]; print(g + 1, round(time.time() - t0), f's loss best {L_.min():.2f} med {np.median(L_):.2f} | argus W1/blank {np.median(e[:, d]):.2f} J {np.median(e[:, d + 1]):.2f} cue-excess {np.median(e[:, d + 2]):.2f} CT-place {np.median(e[:, d + 9]):.2f} map-place {np.median(e[:, -2]):.2f} rms {np.median(e[:, d + 10]):.1f} sg {sg:.3f}', flush=True); np.savez(f'{OUTD}/{TAG}.npz', theta=dec(m), h1=np.array(H1).astype(np.float32), h2=np.array(H2).astype(np.float32))
open(f'{ROOT}/logs/TRIES.tsv', 'a').write(f'search2_stage1_A\t{BIN}\t{len(H1)}\t{TAG}\nsearch2_argus3_A\t{BIN}\t{len(H2)}\t{TAG}\n'); print('rc-done')
