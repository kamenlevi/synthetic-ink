"""
Every value is arm minus the untouched near spot on the same px, except LINKNEAR and SIZE, which compare arm and host px by px."""
import sys, time; from arms import *
G_ = lambda x, s: cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT_101); GRP = dict(l0=(0, 4), l4=(4, 8), l8=(8, 11), l11=(11, 14), l14=(14, 17)); lg = lambda v: float(np.log(v + 1e-3))
def feats(x, k, host, axis):          # 'steps' looks in both directions (skeptic 09:33: only upright seams were seen)
    f = x - G_(x, 2.); m = G_(x, 2.) - G_(x, 4.); f7 = x - G_(x, .7); K = f[k]; Kz = K - K.mean(0); s = Kz.std(0) + 1e-3; Z = Kz / s; o = {}
    for n, (a, b) in GRP.items(): o[f'bright_{n}'] = float(x[k][:, a:b].mean()); o[f'fine_{n}'] = lg(np.sqrt((Kz[:, a:b] ** 2).mean())); o[f'mid_{n}'] = lg(np.sqrt((m[k][:, a:b] ** 2).mean()))
    o['finest_share'] = lg(np.sqrt((f7[k][:, 4:14] ** 2).mean())) - lg(np.sqrt((Kz[:, 4:14] ** 2).mean())); o['peaks'] = lg((Z[:, 7:12] ** 4).mean()); o['lean'] = float((Z[:, 7:12] ** 3).mean()); R = Z.T @ Z / len(Z)
    for d in (1, 2, 4, 8): o[f'link{d}'] = float(np.mean([R[l, l + d] for l in range(3, 14 - d if d < 8 else 8)]))
    mz = m[k][:, 3:14]; mz = (mz - mz.mean(0)) / (mz.std(0) + 1e-3); o['midlink1'] = float((mz[:, :-1] * mz[:, 1:]).mean()); y = f[..., 4:14].mean(-1); o['through'] = lg(y[k].std() / np.sqrt((Kz[:, 4:14] ** 2).mean()))
    a, b = np.gradient(G_(x[..., 4:14], 1.), axis=(0, 1)); A, B, C_ = (G_(z, 4.)[k].mean(1) for z in (a * a, b * b, a * b)); o['fibres_run'] = float((np.sqrt((A - B) ** 2 + 4 * C_ ** 2) / (A + B + 1e-3)).mean()); th = .5 * np.arctan2(2 * C_.mean(), (B - A).mean()); o['same_dir'] = float(np.cos(2 * (th - axis))) if axis is not None else 0.
    for d in (1, 2, 3):
        v = [float((f[k][:, 4:14] * np.roll(f, -d, ax)[k][:, 4:14]).mean() / (f[k][:, 4:14] ** 2).mean()) for ax in (0, 1)]; o[f'grain{d}'] = (v[0] + v[1]) / 2; o[f'grain_dir{d}'] = abs(v[0] - v[1])
    z_ = x[..., 4:14].mean(-1); o['steps'] = max(lg(np.quantile(e, .99) / (np.median(e) + .05)) for e in (np.abs(z_ - np.roll(z_, 1, ax))[k] for ax in (0, 1))); q = G_(y, .7); c = np.stack([np.roll(q, 1, 0) + np.roll(q, -1, 0) - 2 * q, np.roll(q, 1, 1) + np.roll(q, -1, 1) - 2 * q]).max(0)[k]; c2 = np.stack([2 * q - np.roll(q, 1, 0) - np.roll(q, -1, 0), 2 * q - np.roll(q, 1, 1) - np.roll(q, -1, 1)]).max(0)[k]; o['dark_over_bright_lines'] = lg(np.quantile(c, .95) / np.quantile(c2, .95)); o['dark_lines'] = lg(np.quantile(c, .95) / (np.sqrt((Kz[:, 4:14] ** 2).mean())))
    w = np.where(k[..., None], x - G_(x, 20.), 0); F = np.abs(np.fft.fft2(w, axes=(0, 1))) ** 2; r = np.hypot(np.fft.fftfreq(w.shape[0])[:, None], np.fft.fftfreq(w.shape[1])[None]); r = (r > 1 / 7) & (r <= 1 / 3); o['ink_band'] = lg(np.sqrt(F[r][:, 8:14].mean() / k.sum()))          # the test page's finding: swing in layers 8-13, waves of 3 to 7 px
    h = host - G_(host, 2.); hz = h[k][:, 4:14]; o['LINKNEAR'] = float(np.corrcoef(hz.ravel(), Kz[:, 4:14].ravel())[0, 1]); o['SIZE'] = lg(np.sqrt(((x - host)[k][:, 4:14] ** 2).mean() / (hz ** 2).mean())); return o, th
CUT = slice(18, 110)          # the scored middle 64 px and 14 px round it: enough for every blur used here
def run(h, piece):
    if os.path.exists(f'{ME}/out/STATS_{h}_{piece}.npz'): return
    t0 = time.time(); S, J = letters(); q = tabs(); J = [i for i in J if S.tune[i] == (h == 0)][piece::6]; R = []
    for i in J:
        O, k = fakes(S, i, q); k = k[CUT, CUT]; O = {n: np.ascontiguousarray(x[CUT, CUT]) for n, x in O.items()}; N = O['near']; base, th = feats(N, k, N, None); base['same_dir'] = 1.; r = {}
        for n, x in O.items():
            if n == 'near': continue
            o, _ = feats(x, k, N, th); r[n] = [o[c] - (0 if c in ('LINKNEAR', 'SIZE') else base[c]) for c in o]
        R.append([r[n] for n in r]); names = list(r); cols = list(o)
    np.savez(f'{ME}/out/STATS_{h}_{piece}.npz', r=np.array(R, np.float32), arms=np.array(names), cols=np.array(cols), idx=np.array(J), place=S.place[J]); print('half', h, piece, len(J), 'letters', len(names), 'arms', f'{time.time() - t0:.0f} s, processor {time.process_time():.0f} s', flush=True)
if __name__ == '__main__': [run(int(sys.argv[2]), p) for p in map(int, sys.argv[3].split(','))]
