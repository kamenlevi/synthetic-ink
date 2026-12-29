"""lab p4build step 3c: the ALIGN check of one Paris4 segment, exactly as filed (ALIGN_CRITERION.md cffe9f9c). Reader-free: hand labels against the teacher map.
Labels level 2 -> the 9.362 um canvas by nearest neighbour on the pixel-centre mapping (as p4_resample.py); teacher = teacher_9362.npy (p4_teacher.py).
G = 2 x 2 blocks: L = mean label ink, T = mean teacher / 255, S = all 4 supervised. NCC(d) = Pearson(L(p), T(p + d)) over S(p) with p + d inside the canvas, |dy|, |dx| <= 16.
PASS = P1 max|d0| <= 2, P2 NCC(0) >= .20, P3 NCC(0) - RING >= .05 (RING = median NCC over 12 <= max|d| <= 16). No shift is ever applied.
"""
import sys, os, json, hashlib, time
import numpy as np, zarr
SEG = sys.argv[1]; T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); VS = 9.362; D = 16
LAB = ('DISK/Prizes_archive/Prizes_vesuvius_research_gp_pilot_regrow_DESIGN_1128_AHX_ideas_1203_O91_disk1215b/inksrc/dl_labels/PHercParis4/segments/'
       f'{SEG}/ink-labels/2.4um-volume-PLACE/20260918')
def md5b(b): return hashlib.md5(b).hexdigest()
def md5f(p): return md5b(open(p, 'rb').read())
def main():
    RS = json.load(open(f'{HERE}/RESAMPLE_{SEG}.json')); TJ = json.load(open(f'{HERE}/TEACHER_{SEG}.json')); H, W, H2, W2 = RS['H'], RS['W'], RS['H2'], RS['W2']
    rec = dict(seg=SEG, code=md5f(os.path.abspath(__file__)), teacher_md5=TJ.get('md5'), teacher_9362_md5=TJ.get('md5_teacher_9362'))
    sup = np.asarray(zarr.open(f'{LAB}/supervision.zarr', mode='r')['2'][:]); ink = np.asarray(zarr.open(f'{LAB}/inklabels.zarr', mode='r')['2'][:])
    rec['labels'] = dict(supervision=md5b(sup.tobytes()), inklabels=md5b(ink.tobytes()), shape=list(sup.shape))
    if 'refused' in TJ or tuple(sup.shape) != (H2, W2) or tuple(ink.shape) != (H2, W2):
        rec.update(result='EXCLUDED', why='teacher refused or label shape differs from CT level 2'); json.dump(rec, open(f'{HERE}/ALIGN_{SEG}.json', 'w'), indent=1); print(rec); return
    R = VS / 9.6; ny = np.clip(np.rint((np.arange(H) + .5) * R - .5).astype(int), 0, H2 - 1); nx = np.clip(np.rint((np.arange(W) + .5) * R - .5).astype(int), 0, W2 - 1)
    Hg, Wg = H // 2, W // 2
    def g_mean(a): return a[:2 * Hg, :2 * Wg].reshape(Hg, 2, Wg, 2).sum((1, 3), dtype=np.uint16).astype(np.float32) / 4      # uint8 in, block mean out
    S = (sup[np.ix_(ny, nx)] > 0)[:2 * Hg, :2 * Wg].reshape(Hg, 2, Wg, 2).all((1, 3)); del sup
    L = g_mean((ink[np.ix_(ny, nx)] > 0).astype(np.uint8)); del ink
    T = g_mean(np.load(f'{T9}/build/{SEG}/teacher_9362.npy')) / 255
    Tp = np.full((Hg + 2 * D, Wg + 2 * D), np.nan, np.float32); Tp[D:D + Hg, D:D + Wg] = T; del T
    ys, xs = np.nonzero(S); l = L[ys, xs].astype(np.float64); rec['G_px_supervised'] = int(len(ys))
    ncc = np.full((2 * D + 1, 2 * D + 1), np.nan)
    for dy in range(-D, D + 1):
        for dx in range(-D, D + 1):
            t = Tp[ys + D + dy, xs + D + dx].astype(np.float64); v = np.isfinite(t)
            a, b = l[v] - l[v].mean(), t[v] - t[v].mean(); den = np.sqrt((a * a).sum() * (b * b).sum())
            ncc[dy + D, dx + D] = float((a * b).sum() / den) if den > 0 else np.nan
    sh = [(dy, dx) for dy in range(-D, D + 1) for dx in range(-D, D + 1)]
    best = max(sh, key=lambda d: (np.nan_to_num(ncc[d[0] + D, d[1] + D], nan=-9), -max(abs(d[0]), abs(d[1])), -d[0], -d[1]))
    ring = float(np.nanmedian([ncc[dy + D, dx + D] for dy, dx in sh if 12 <= max(abs(dy), abs(dx)) <= 16])); n0 = float(ncc[D, D])
    P1, P2, P3 = max(abs(best[0]), abs(best[1])) <= 2, n0 >= .20, n0 - ring >= .05
    rec.update(ncc0=n0, d0=list(best), ncc_d0=float(ncc[best[0] + D, best[1] + D]), ring=ring, P1=bool(P1), P2=bool(P2), P3=bool(P3), result='PASS' if P1 and P2 and P3 else 'EXCLUDED',
               ncc_grid=np.round(ncc, 4).tolist())
    json.dump(rec, open(f'{HERE}/ALIGN_{SEG}.json', 'w'), indent=1)
    open(f'{HERE}/ALIGN.tsv', 'a').write(f"{SEG}\t{rec['result']}\tncc0={n0:.4f}\td0={best}\tncc_d0={rec['ncc_d0']:.4f}\tring={ring:.4f}\tP1={P1}\tP2={P2}\tP3={P3}\n")
    print(time.strftime('%T'), SEG, rec['result'], f'NCC(0)={n0:.4f} d0={best} ring={ring:.4f}', flush=True)
if __name__ == '__main__': main()
