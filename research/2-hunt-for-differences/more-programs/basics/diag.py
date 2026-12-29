"""lab basics POST-HOC diagnostic (after BASICS.json 340d2d71 and TABLES; no flag, no word, beside lines only), to explain four readings of the filed run:
 (a) the paint support reaches ~22 px (p95) from the label K: what is inside m besides K (ink.K vs lab[i] == 1, lab[i] == 255 / 0 inside m);
 (b) the absolute layer of the paint (FE = FS = FM's layers, and MX's) vs the absolute layer where real ink's label contrast sits in the SAME training batches (RP real-ink crops), and the surfaces: mr_s s vs height()'s s;
 (c) the 'air side' rule (darker stack end) vs where air is: per-offset mean host grey from round(s);
 (d) TR2 (i): absolute round(s) and absolute peak of the s+0..s+3 rise.
Same draws as the run (cell 0B, seed 512, k = 0..299, rng [ts, 8686, k, 0]); CPU, nice 15, 4 threads."""
import os, sys, json, time, argparse
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
sys.path.insert(0, 'LABS/basics'); import basics as BS; import numpy as np, cv2
FA = BS.FA; N = 300
def main():
    import train3arms11 as Q
    a = argparse.Namespace(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main')
    cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); Sp = json.load(open(a.split)); D, TU, W, src, ink = Q.T3.world(a, px, a2, BS.CELL, BS.SEED, Sp, True); seed = Q.M.ts(BS.CELL, BS.SEED)
    orig = Q.put2; CAP = []
    def put2w(s, B, i, e, ma, Eb, mb, w, ty, tx, key): out = orig(s, B, i, e, ma, Eb, mb, w, ty, tx, key); CAP.append(dict(s=s, B=np.array(B), i=i, ma=ma, w=w, ty=ty, tx=tx, key=tuple(int(q) for q in key), ua=out[0])); return out
    Q.put2 = put2w; O = {}
    for arm, mode in (('MX', 'X'), ('FE', 'FE')):
        Q.MODE = mode; Q.LOG = []; CAP.clear(); pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, BS.CELL, BS.SEED, src, ink), ink, px, seed); R = []
        for k in range(N):
            pl.duo(np.random.default_rng([seed, 8686, k, 0])); c = CAP[-1]; s = c['s']; i = c['i']; t_ = np.asarray(s.ink_.lab[i]); Ka = t_ == 1; m = c['ma']; iK = np.unpackbits(ink.K[i]).reshape(160, 160).astype(bool)
            (sa, _), _ = Q.mr_s(s, c['w'], c['ty'], c['tx'], i, c['key']); B = c['B'].astype(np.float64); P = c['ua'].astype(np.float64) - B; h = Q.height(c['B']); din, dout, sd, C = BS.geo(Ka)
            pk = np.abs(P[:, Ka]).sum(1); ring = (dout > 8) & (dout <= 20)
            R.append(dict(s=int(sa), sh=float(h[m].mean()) if m.any() else np.nan, zpk=int(np.argmax(pk)) if pk.max() > 0 else -1, zprof=(pk / max(pk.sum(), 1e-9)).tolist(), aK=int(Ka.sum()), aiK=int(iK.sum()), iK_in_lab1=float((iK & Ka).sum() / max(iK.sum(), 1)),
                          lab1_in_iK=float((iK & Ka).sum() / max(Ka.sum(), 1)), m_on_lab=[float((m & (t_ == v)).sum() / max(m.sum(), 1)) for v in (1, 0, 255)], m_on_iK=float((m & iK).sum() / max(m.sum(), 1)), dmax_m_iK=float(cv2.distanceTransform((~iK).astype(np.uint8), cv2.DIST_L2, 3)[m].max()) if m.any() and iK.any() else np.nan,
                          host=[float(B[z][ring].mean()) for z in range(17)], air_low=BS.air_side_low(c['B'])))
        O[arm] = R; print(f'{arm} done', flush=True)
        if arm == 'MX':          # RP real-ink crops of the same batches: absolute layer of the label contrast, per crop
            real = Q.T3.pool('RP', a2, px, D, TU, W, BS.CELL, BS.SEED, src, None); RC = []
            for k in range(40):
                X, Y = real.at(k)
                for q in range(8):
                    y = Y[q]
                    if (y == 1).any() and (y == 0).any(): cz = np.asarray(X[q], np.float64)[:, y == 1].mean(1) - np.asarray(X[q], np.float64)[:, y == 0].mean(1); RC.append(dict(zpk=int(np.argmax(cz)), cz=cz.tolist()))
            O['RP'] = RC
    Q.put2 = orig
    import tr2 as T2
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); J = json.load(open(f'{BS.OUT}/BASICS.json'))
    O['TR2i'] = dict(r=[int(round(float(x))) for x in np.asarray(z['surf'])[sel]], depth=[o['depth'] for o in J['real']], s=[o['s'] for o in J['real']], place=[o['place'] for o in J['real']])
    json.dump(O, open(f'{BS.OUT}/DIAG.json', 'w')); print('DIAG.json written', BS.md5f(f'{BS.OUT}/DIAG.json'), flush=True)
if __name__ == '__main__': main()
