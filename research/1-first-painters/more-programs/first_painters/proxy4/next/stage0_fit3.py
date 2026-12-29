"""A3 DRAFT: stage0_fit 0008f796 + tau (patchiness).: a fuller STAGE-0 start for G, from the measured moments of the teaching letters alone (T), before any critic round.
As filed, stage 0 sets only p (the mean rise per layer inside K); the edge starts as a hard step and sigma_k at .3, and the made-up dries show the critic rounds do not move them.
fit0(D) measures:
  TABLE[l, d] = sum real / sum NEAR 1 - 1 over px of M at signed distance d (d = -2, -1, 1..8), layer l (letters with the layer in the volume at both sites)
  p, e(d)     = the best rank-1 fit p_l e(d) of TABLE (px-count weighted), e normalised to 1 at the deepest d seen and held flat beyond; e made monotone (running max)
  sigma_k     = sqrt(log(1 + CV^2)), CV^2 = (var r_i - var n_i) / (mean r_i - mean n_i)^2, r_i = the letter's core (d >= 1) rise at s+1..s+4 over NEAR 1, n_i = NEAR 2 over NEAR 1 (noise)
and returns the start (p / exp(sigma^2 / 2), q, log sigma) for G's parameters. Made-up test: compare with the planted values (a1_judge's TABLE metric)."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_g3 as IG
DS = [-2, -1] + list(range(1, IG.DMAX + 1))
def fit0(D):
    ok = (D.layr > 0) & (D.layh[:, 0] > 0); dd = np.rint(D.d); L = IG.L; T = np.full((L, len(DS)), np.nan); W = np.zeros((L, len(DS)))
    for j, d in enumerate(DS):
        m = (dd == d) & D.M
        if m.sum() == 0: continue
        for l in range(L):
            i = ok[:, l]; num = (D.real[i, l] * m[i]).sum(); den = (D.host[i, 0, l] * m[i]).sum()
            if den > 0 and m[i].sum() >= 2000: T[l, j] = num / den - 1; W[l, j] = m[i].sum()
    seen = ~np.isnan(T).any(0); Ts, Ws = np.nan_to_num(T[:, seen]), W[:, seen]
    p = Ts.max(1); e = np.ones(seen.sum())
    for _ in range(50):      # weighted alternating least squares for the rank-1 fit
        e = (Ws * Ts * p[:, None]).sum(0) / np.maximum((Ws * p[:, None] ** 2).sum(0), 1e-12); p = (Ws * Ts * e[None]).sum(1) / np.maximum((Ws * e[None] ** 2).sum(1), 1e-12)
    if p.sum() < 0: p, e = -p, -e      # the rank-1 sign is free
    e = np.maximum.accumulate(np.clip(e, 1e-3, None)); s_ = e.max(); e, p = e / s_, p * s_      # monotone, 1 at the deepest d with >= 2000 px per layer
    ds_seen = np.array(DS)[seen]; full = np.interp(DS, ds_seen, e)      # the checker fix: e mapped by its own column's d (unseen columns interpolated, held flat beyond the ends)
    eg = np.interp(np.arange(IG.DMIN, IG.DMAX + 1), DS, full); eg = eg / eg[-1]      # G's grid d = -2..8 (d = 0 by interpolation)
    two = D.nh >= 2; core = (dd >= 1) & D.K; lay = slice(2, 6)      # s+1..s+4 = rows 2..5 of s-1..s+8
    def rise(a, b): return np.array([(a[i, lay] * core[i]).sum() / max((b[i, lay] * core[i]).sum(), 1e-6) - 1 for i in np.where(two)[0]])
    r, n = rise(D.real, D.host[:, 0]), rise(D.host[:, 1], D.host[:, 0]); cv2_ = max(r.var() - n.var(), 0) / max((r.mean() - n.mean()) ** 2, 1e-12); sig = float(np.sqrt(np.log1p(cv2_)))
    # A3 (draft): PATCHINESS tau of the ink at s+2 from T: within-letter spatial variance of the residual real / NEAR 1 rise on the core, minus the same for NEAR 2 / NEAR 1 (noise),
    # divided by the within-core variance of G's own noise field (sigma 3 px) on the same outlines, over the squared mean ink rise there
    l2, eK = 3, np.interp(np.clip(dd, IG.DMIN, IG.DMAX), np.arange(IG.DMIN, IG.DMAX + 1), eg); vr, vn, mr, cf = [], [], [], []; rng = np.random.default_rng(0)
    for i in np.where(two & ok[:, l2] & (D.layh[:, 1, l2] > 0))[0]:
        c = core[i]
        if c.sum() < 30: continue
        rr = D.real[i, l2][c] / np.maximum(D.host[i, 0, l2][c], 1e-6) - 1; nn = D.host[i, 1, l2][c] / np.maximum(D.host[i, 0, l2][c], 1e-6) - 1; ec = eK[i][c]
        fit = lambda y: y - ec * (y * ec).sum() / max((ec * ec).sum(), 1e-12); vr.append(fit(rr).var()); vn.append(fit(nn).var()); mr.append(rr.mean() - nn.mean())
        f = IG.noise_field(rng, 1, D.K.shape[-1])[0]; cf.append(f[c].var())
    exc = max(np.mean(vr) - np.mean(vn), 0.); tau = float(np.sqrt(exc / max(np.mean(cf), 1e-6) / max(np.mean(np.square(mr)) , 1e-12))) if mr else 0.      # per-letter m_i^2: the strength spread scales each letter's variance
    inc = np.diff(np.concatenate([[0.], eg])); inc = np.maximum(inc, 1e-4); q = np.log(np.expm1(inc / inc.sum() * 10.))      # softplus(q) proportional to the increments (scale cancels in e = cumsum / last)
    return dict(tau=tau, n_letters_tau=len(mr), TABLE=T, p=(p / np.exp(sig ** 2 / 2)).astype(np.float32), e=eg.astype(np.float32), q=q.astype(np.float32), sigma_k=sig, n_letters_sigma=int(two.sum()), r_mean=float(r.mean()), n_mean=float(n.mean()))
if __name__ == '__main__':
    import ink_dry as D_, cv2
    let = D_.make(40, 10, 7); place = np.array([e['place'] for e in let]); H = D_.halves(place)
    Es = np.stack([cv2.GaussianBlur(e['K'].astype(np.float32), (0, 0), 1.5) for e in let]); ds = np.rint(np.stack([IG.sdist(e['K']) for e in let])); da = [-2, -1, 1, 2, 3, 4]
    Ed = np.array([Es[ds == d].mean() for d in da]); P_TAB = 1.02 * (1 + D_.RISE[:, None] * np.exp(.4 ** 2 / 2) * Ed[None]) - 1
    for h in (0, 1):
        tr = [e for e, pl in zip(let, place) if H[pl] == h]; up = sorted({e['place'] for e in tr}); vp = set(up[::5]); Dt = IG.Data([e for e in tr if e['place'] not in vp])
        f = fit0(Dt); s = f['sigma_k']; eo = {d: f['e'][d - IG.DMIN] for d in range(IG.DMIN, IG.DMAX + 1)}
        tab = f['p'][:, None] * np.array([eo[d] for d in da])[None] * np.exp(s ** 2 / 2); p_only = IG.moment_p(Dt)
        q0 = np.full(IG.DMAX - IG.DMIN + 1, -4.); q0[-IG.DMIN] = 3.; e0 = np.cumsum(np.log1p(np.exp(q0))); e0 /= e0[-1]; eo0 = {d: e0[d - IG.DMIN] for d in range(IG.DMIN, IG.DMAX + 1)}
        tab_filed0 = p_only[:, None] * np.array([eo0[d] for d in da])[None] * np.exp(.3 ** 2 / 2)
        print(f'half {h + 1}: {Dt.n} T letters. TABLE distance to planted: FULL STAGE 0 {np.linalg.norm(tab - P_TAB):.4f}; filed stage 0 (p only, step edge, sigma .3) {np.linalg.norm(tab_filed0 - P_TAB):.4f}  (planted norm {np.linalg.norm(P_TAB):.4f})')
        print(f'   sigma_k {s:.3f} (planted .4; {f["n_letters_sigma"]} letters); e(d=-2,-1,1..4) {np.round([eo[d] for d in da], 3).tolist()} vs planted shape {np.round(Ed / Ed[-1], 3).tolist()}')
        print(f'   p {np.round(f["p"], 4).tolist()}')
        print(f'   tau (patchiness) {f["tau"]:.3f} (planted .5 at sigma 3 px; {f["n_letters_tau"]} letters)')
