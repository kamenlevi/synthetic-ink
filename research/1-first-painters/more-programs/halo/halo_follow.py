"""lab halo follow-ups, report-only, on the per-letter numbers of halo_ctrl.py measure (no new input, no new pixels). Per cell, places redrawn (2,000 draws).
F1 does halo 2-8 at real letters move with the letter's own strength (ink spilling past the outline)? slope, correlation, variance it explains, against Delta = var REAL - var MOVED
F2 the real letter's own label fringe: teacher t >= 64 inside the 2-8 ring; halo against fringe size
F3 nearby ink: spread of MOVED / RANDOM halo by the labelled ink within 40 px (terciles)
F4 ring pixels: halo spread against the number of 2-8 ring pixels used
"""
import hashlib, json, os, sys
import numpy as np
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
HA, ST = 4, 7
def boot(keys, nb=2000, seed=7840):
    u, g = np.unique(keys, return_inverse=True); k = len(u); r = np.random.default_rng(seed); W = np.ones((nb + 1, len(keys)))
    for j in range(nb): W[j + 1] = np.bincount(r.integers(0, k, k), minlength=k)[g]
    return W
def wmv(W, x): s = W.sum(1); m = W @ x / s; return m, W @ x ** 2 / s - m ** 2
def wcov(W, x, y): s = W.sum(1); mx, my = W @ x / s, W @ y / s; return W @ (x * y) / s - mx * my
ci = lambda v: [round(float(v[0]), 4), round(float(np.nanpercentile(v[1:], 2.5)), 4), round(float(np.nanpercentile(v[1:], 97.5)), 4)]
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
def main(out, files):
    J = dict(code=md5f(os.path.abspath(__file__)), inputs={f: md5f(f) for f in files}, cells={}); T = []; P = lambda *a: (print(*a, flush=True), T.append(' '.join(map(str, a))))
    for f in files:
        Z = dict(np.load(f)); c = str(Z['cell']); hR, hB, sR = Z['REAL'][:, HA], Z['BLANK'][:, HA], Z['REAL'][:, ST]; hM = np.nanmean(Z['MOVED'][:, :, HA], 1)        # hM only for co-variation lines; spreads use single draws
        ok = ~np.isnan(hR) & ~np.isnan(hB) & ~np.isnan(sR) & ~np.isnan(Z['MOVED'][:, :, HA]).all(1); W = boot(Z['place'][ok]); C = J['cells'][c] = {}
        P(f'\n=== cell {c}: {ok.sum()} letters (REAL, BLANK, MOVED all there)')
        # F1: strength
        cov = wcov(W, hR[ok], sR[ok]); _, vs = wmv(W, sR[ok]); _, vh = wmv(W, hR[ok]); b = cov / vs; r = cov / np.sqrt(vs * vh); expl = b ** 2 * vs
        x = Z['MOVED'][ok][:, :, HA]; v = ~np.isnan(x); n = v.sum(1); a = np.where(v, x, 0).sum(1) / n; q = (np.where(v, x, 0) ** 2).sum(1) / n; s = W.sum(1); mM = W @ a / s; vM = W @ q / s - mM ** 2; dlt = vh - vM
        C['F1'] = dict(slope=ci(b), corr=ci(r), var_explained_by_strength=ci(expl), delta=ci(dlt), resid_var_minus_moved=ci(vh - expl - vM))
        P(f'  F1 REAL halo 2-8 on REAL strength: slope {g(ci(b))}, corr {g(ci(r))}; variance it explains {g(ci(expl))} | Delta (var REAL - var MOVED) {g(ci(dlt))} | REAL variance left after strength minus MOVED {g(ci(vh - expl - vM))}')
        sM = Z['MOVED'][ok][:, :, ST]; hm = Z['MOVED'][ok][:, :, HA]; vv = ~np.isnan(hm); cm = np.corrcoef(hm[vv], sM[vv])[0, 1]; cb = np.corrcoef(hB[ok], Z['BLANK'][ok, ST])[0, 1]
        P(f'     same at bare outlines (no ink, plain papyrus contrast): corr MOVED {cm:+.3f}, BLANK {cb:+.3f} (all draws, no interval)')
        C['F1']['corr_moved_all_draws'] = float(cm); C['F1']['corr_blank'] = float(cb)
        # F2: fringe
        fr = Z['fringe28_real'][ok].astype(float); cf = wcov(W, hR[ok], fr) / np.sqrt(wmv(W, fr)[1] * vh); C['F2'] = dict(corr_halo_fringe=ci(cf), fringe_median=float(np.median(fr)), share_with_fringe=float((fr > 0).mean()))
        t = np.quantile(fr, [1 / 3, 2 / 3]); grp = np.digitize(fr, t, right=True); C['F2']['halo_mean_sd_by_fringe_tercile'] = [[float(np.nanmean(hR[ok][grp == k])), float(np.nanstd(hR[ok][grp == k])), int((grp == k).sum())] for k in range(3)]
        P(f'  F2 own label fringe (t >= 64 in the 2-8 ring): median {np.median(fr):.0f} px, letters with any {100 * (fr > 0).mean():.0f} %; corr with REAL halo {g(ci(cf))}; REAL halo mean / sd by fringe tercile ' + ', '.join(f'{m:+.3f} / {s_:.3f} (n {k})' for m, s_, k in C['F2']['halo_mean_sd_by_fringe_tercile']))
        # F3: nearby ink for the controls
        for kind in ('MOVED', 'RANDOM'):
            x = Z[kind][:, :, HA].ravel(); d = Z[f'ink40_{kind.lower()}'].ravel().astype(float); m = ~np.isnan(x) & (d >= 0); qs = np.quantile(d[m], [1 / 3, 2 / 3]); gg = np.digitize(d[m], qs, right=True)
            C[f'F3_{kind}'] = [[float(np.median(d[m][gg == k])), float(np.std(x[m][gg == k])), int((gg == k).sum())] for k in range(3)]
            P(f'  F3 {kind}: halo sd by labelled ink within 40 px (terciles; median px, sd, draws): ' + ', '.join(f'{a_:.0f} px: {s_:.3f} ({k})' for a_, s_, k in C[f'F3_{kind}']))
        P(f'     for scale: REAL sd {np.nanstd(hR[ok]):.3f}, BLANK sd {np.nanstd(hB[ok]):.3f}; REAL other ink within 40 px median {np.median(Z["other_ink40_real"][ok]):.0f} px')
        # F4: ring pixels
        for kind, x, nn in (('REAL', hR[ok], Z['n_real'][ok][:, 0]), ('BLANK', hB[ok], Z['n_blank'][ok][:, 0]), ('MOVED', Z['MOVED'][ok][:, :, HA].ravel(), Z['n_moved'][ok][:, :, 0].ravel())):
            m = ~np.isnan(x) & (nn > 0); qs = np.quantile(nn[m], [1 / 3, 2 / 3]); gg = np.digitize(nn[m], qs, right=True); C[f'F4_{kind}'] = [[float(np.median(nn[m][gg == k])), float(np.std(x[m][gg == k])), int((gg == k).sum())] for k in range(3)]
            P(f'  F4 {kind}: halo sd by 2-8 ring pixels used (terciles; median px, sd, n): ' + ', '.join(f'{a_:.0f} px: {s_:.3f} ({k})' for a_, s_, k in C[f'F4_{kind}']))
        # F5: MOVED by how far the nearest bare place was (report-only)
        sh = np.hypot(Z['pos_moved'][..., 0] - Z['yx'][:, None, 0], Z['pos_moved'][..., 1] - Z['yx'][:, None, 1]); x = Z['MOVED'][:, :, HA]; m = ~np.isnan(x) & (Z['pos_moved'][..., 0] >= 0); C['F5'] = []
        for lo, hi in ((30, 60), (60, 120), (120, 999)):
            q = m & (sh >= lo) & (sh < hi); C['F5'].append([lo, hi, int(q.sum()), float(np.std(x[q])) if q.sum() > 5 else None, float(np.mean(x[q])) if q.sum() > 5 else None])
        P('  F5 MOVED halo by shift (px range: draws, sd, mean): ' + ', '.join(f'{a_}-{b_}: {n_}, ' + (f'{s_:.3f}, {m_:+.3f}' if s_ is not None else 'too few') for a_, b_, n_, s_, m_ in C['F5']) + f' | BLANK sd {np.nanstd(hB[ok]):.3f}')
        # F6: the most extreme REAL halos and what sits with them
        o = np.argsort(-np.abs(np.nan_to_num(hR)))[:8]; C['F6'] = [dict(item=int(Z['item'][j]), halo=float(hR[j]), strength=float(sR[j]), ring28=int(Z['n_real'][j, 0]), fringe28=int(Z['fringe28_real'][j]), other_ink40=int(Z['other_ink40_real'][j]), scroll=str(Z['scroll'][j]), moved=[None if np.isnan(v_) else round(float(v_), 3) for v_ in Z['MOVED'][j, :, HA]]) for j in o]
        P('  F6 most extreme REAL halos (halo, strength, ring px, own fringe px, other ink px, scroll | its MOVED draws): ' + '; '.join(f"{d['halo']:+.2f}, {d['strength']:+.2f}, {d['ring28']}, {d['fringe28']}, {d['other_ink40']}, {d['scroll'][-4:]} | {d['moved']}" for d in C['F6']))
        # F7 (POST HOC, report-only, added 17 Dec after 1A's analysis): the same-pixels control MSM, kept only where its rings keep >= 90 % of the real letter's ring pixels (2-8 and 16-34), so it is never noisier by having fewer pixels
        nr = Z['n_real'][:, None, :]; nm = Z['n_msm']; x = Z['MSM'][:, :, HA].copy(); keep = (nm[..., 0] >= .9 * nr[..., 0]) & (nm[..., 1] >= .9 * nr[..., 1]); x[~keep] = np.nan; okk = ok & ~np.isnan(x).all(1)
        if okk.sum() >= 10:
            W7 = boot(Z['place'][okk], seed=7847); v = ~np.isnan(x[okk]); n_ = v.sum(1); a = np.where(v, x[okk], 0).sum(1) / n_; q = (np.where(v, x[okk], 0) ** 2).sum(1) / n_; s7 = W7.sum(1); mS = W7 @ a / s7; vS = W7 @ q / s7 - mS ** 2; _, vR7 = wmv(W7, hR[okk]); _, vB7 = wmv(W7, hB[okk])
            ss = lambda d: np.sign(d) * np.sqrt(np.abs(d)); C['F7'] = dict(n=int(okk.sum()), draws=int(v.sum()), excess_REAL=ci(ss(vR7 - vB7)), excess_MSM90=ci(ss(vS - vB7)), delta=ci(vR7 - vS), s_ink=ci(ss(vR7 - vS)))
            P(f'  F7 POST HOC same-pixels control, rings >= 90 % of the real letter\'s pixels: n {okk.sum()} letters ({v.sum()} draws); spread beyond BLANK: REAL {g(C["F7"]["excess_REAL"])}, MSM90 {g(C["F7"]["excess_MSM90"])}; Delta {g(C["F7"]["delta"])}, s_ink {g(C["F7"]["s_ink"])}')
        else: P(f'  F7 POST HOC same-pixels control: too few letters ({okk.sum()})')
    json.dump(J, open(out, 'w'), indent=1); open(out[:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:])
