"""lab inkphys loop/feat.py: crops -> the 104 filed features of diff2.py fdca9329 (its feats(), unchanged) + 6 outline features, in both depth frames, + the CNN stacks.
crop frame = the crop's own far bare papyrus (diff2); window frame = median of the same surface over a fixed grid of bare spots of the window, so it does not depend on the painter version.
"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), 'LABS/inkphys']; from common import *
import cv2, diff2 as D2, diff as D1; from scipy import ndimage as ndi
md5f(D2.__file__).startswith('fdca9329') or stop('diff2'); FZ = f'{HERE}/out/WINFRAME_' + ('ALL' if os.path.exists(f'{HERE}/FINAL_ALLOWED.txt') else 'LOOP') + '.json'
def winframe():
    if os.path.exists(FZ): return json.load(open(FZ))
    P = Pack(); out = {}
    for w in sorted(w for w, r in table().items() if r[2] == 'LOOP' or os.path.exists(f'{HERE}/FINAL_ALLOWED.txt')):          # papyrus only, letters excluded; the same number for every reading
        v, t, pap = P.win(w); b = cv2.erode(((t < 64) & pap).astype(np.uint8), D2.EL).astype(bool); z = [D1.esurface(v[:, y:y + 96, x:x + 96][:, m].mean(1)) for y in range(0, v.shape[1] - 95, 96) for x in range(0, v.shape[2] - 95, 96) if (m := b[y:y + 96, x:x + 96]).sum() >= 1000]; out[w] = float(np.median(z)) if z else float('nan')
    json.dump(out, open(FZ, 'w')); print('window frames', len(out), md5f(FZ)); return out
def outline(K):
    P = np.pad(K, 8).astype(np.uint8); c = max(cv2.findContours(P, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len); per = cv2.arcLength(c, True); s = (cv2.GaussianBlur(P.astype(np.float32), (0, 0), 1.5) >= .5).astype(np.uint8); cs = cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; ps = max((cv2.arcLength(q, True) for q in cs), default=per); fill = ndi.binary_fill_holes(P); ys, xs = np.nonzero(P); ev = np.linalg.eigvalsh(np.cov(np.stack([ys, xs]))); d = np.diff(np.r_[c, c[:1]][:, 0], axis=0); turn = np.abs(d - np.roll(d, 1, 0)).sum(1) > 0; din = cv2.distanceTransform(P, cv2.DIST_L2, 5)
    return dict(ol_rough=float(per / max(ps, 1)), ol_corners=float(turn.mean()), ol_holes=float((fill & ~P.astype(bool)).sum() / fill.sum()), ol_ecc=float(np.sqrt(ev[0] / ev[1])), ol_compact=float(per * per / P.sum()), ol_width_max=float(din.max()))
def bite(K, r, rng): ed = np.argwhere(K & ~ndi.binary_erosion(K)); y, x = ed[rng.integers(len(ed))]; Y, X = np.mgrid[:96, :96]; k = K & ((Y - y) ** 2 + (X - x) ** 2 > r * r); return D1.own_comp(k) if k.sum() >= 60 else K
def main(src, out, plant):
    os.path.exists(out) and stop('exists'); D = dict(np.load(src)); n = len(D['X']); ZW = winframe(); one = np.ones((96, 96), bool); rng = np.random.default_rng(int(plant.get('seed', 0))); hit = rng.random(n) < float(plant.get('share', 0)); rows = {'crop': [], 'window': []}; ok = []; S = {'crop': [], 'window': []}; Ks = []; Os = []; names = None
    for i in range(n):
        X, K, b, o = D['X'][i], D1.own_comp(D['K'][i]), D['bare'][i], D['other'][i]; zo = D2.zc_crop(X, K, b, o, one); zw = ZW[str(D['win'][i])]
        if hit[i] and float(plant.get('bite', 0)): K = bite(K, float(plant['bite']), rng)
        r = {}; st = {}
        for fr, z in (('crop', zo), ('window', zw)):
            Xq = X
            if hit[i] and float(plant.get('grey', 0)) and np.isfinite(zo):          # the same paint for both frames: +G on the two layers under the crop's own surface
                Xq = X.astype(np.float32); kb = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.)
                for dz in (1, 2):
                    l = int(round(zo + dz))
                    if 0 <= l < len(Xq): Xq[l] += float(plant['grey']) * kb
                Xq = np.clip(np.round(Xq), 0, 255).astype(np.uint8)
            f = D2.feats(Xq, K, b, o, one, z, zo)
            if f is None: break
            r[fr] = {k: v for k, v in f.items() if k not in D2.DESCRIPTIVE_ONLY} | outline(K); Xf, K_, sd, M = D2.prep(Xq, K, b, o, one); s = D2.stack(Xf, z); s = (s - s[:, M['ring']].mean(1)[:, None, None]) / 20.; s[:, sd > 20] = 0; st[fr] = s.astype(np.float16)
        if len(r) < 2: continue
        ok.append(i); Ks.append(K); Os.append(o & ~K)
        for fr in r: names = names or list(r[fr]); rows[fr].append([r[fr][k] for k in names]); S[fr].append(st[fr])
    ok = np.array(ok); extra = {k: D[k][ok] for k in ('win', 'place') + tuple(k for k in ('k', 'pair', 'view', 'comp') if k in D)}
    np.savez(out, names=np.array(names), F_crop=np.array(rows['crop'], np.float32), F_window=np.array(rows['window'], np.float32), S_crop=np.stack(S['crop']), S_window=np.stack(S['window']), K=np.stack(Ks), other=np.stack(Os), planted=hit[ok], idx=ok, src=src, src_md5=md5f(src), n_in=n, **extra); print(f'{len(ok)} of {n} letters featurised, planted {int(hit[ok].sum())} ->', out, md5f(out), flush=True)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; main(a[0], a[1], dict(q.split('=') for q in a[3].split(',')) if len(a) > 3 else {})
