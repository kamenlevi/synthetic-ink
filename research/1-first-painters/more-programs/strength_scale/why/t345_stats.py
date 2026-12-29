"""lab why T3 (outlines), T4 (depth of the paint against the sheet), T5 (papyrus texture, non-linear statistics) on lab sim2's training-half crop bank. No learning.
Per crop, then per cell with place-bootstrap ranges; ratios / differences 1B (PHerc0814) against 0B (PHerc0139). Rules: PREREG_WHY.md.
"""
import argparse, json, sys, time
sys.dont_write_bytecode = True
import numpy as np, cv2
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import Bank, boot, boot_diff, boot_ratio, q0, md5f, fmt, fmtr, SCROLL
cv2.setNumThreads(2)
SIG = (1, 2, 4, 8, 16); BANDS = ('0-1', '1-2', '2-4', '4-8', '8-16')
G = lambda a, s: a if s == 0 else cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def peak(v):
    """argmax with a parabola through the top 3 values"""
    k = int(np.argmax(v))
    if 0 < k < len(v) - 1:
        a, b, c = v[k - 1], v[k], v[k + 1]; d = a - 2 * b + c
        if d < 0: return k + .5 * (a - c) / d
    return float(k)


def centre(p):
    w = np.maximum(p, 0); return float((np.arange(len(p)) * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def outline(ink):
    u = ink.astype(np.uint8); n = cv2.connectedComponents(u, connectivity=8)[0] - 1; er = cv2.erode(u, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    per = int((u & (1 - er)).sum()); A = int(u.sum()); return dict(ink_px=A, parts=n, thickness=2 * A / max(per, 1), compactness=4 * np.pi * A / max(per, 1) ** 2)


def texture(Xn, blank, q):
    img = np.tensordot(q, Xn, 1).astype(np.float32); g = [img] + [G(img, s) for s in SIG]; o = {}
    for i, b in enumerate(BANDS):
        d = (g[i] - g[i + 1])[blank]; o[f'band {b} px energy'] = float(d.var()); dd = d - d.mean(); o[f'band {b} px kurtosis'] = float((dd ** 4).mean() / max((dd ** 2).mean() ** 2, 1e-12) - 3)
    s = G(img, 1); gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8; jxx, jyy, jxy = G(gx * gx, 4), G(gy * gy, 4), G(gx * gy, 4)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9); o['fibre coherence'] = float(coh[blank].mean()); o['gradient energy'] = float((jxx + jyy)[blank].mean())
    Z = Xn[:, blank]; Z = Z - Z.mean(1, keepdims=True); C = Z @ Z.T / Z.shape[1]; r = C / np.sqrt(np.outer(np.diag(C), np.diag(C)) + 1e-12); o['neighbouring layers corr'] = float(np.diag(r, 1).mean())
    o['papyrus sd (q image)'] = float(img[blank].std()); return o


def main(a):
    q = q0(); core = q >= .30; O = dict(code=md5f(__file__), q0=q.round(3).tolist(), core_layers=np.flatnonzero(core).tolist(), cells={}); t0 = time.time(); per = {}
    for c in SCROLL:
        B = Bank(c); n = B.n if a.limit is None else min(a.limit, B.n); R = dict(place=B.place[:n].tolist(), placeR=B.placeR[:n].tolist(), rows=[], rowsR=[]); filled = 0
        for i in range(n):
            x0, xh, y = np.asarray(B.X0[i]), np.asarray(B.XH[i]), np.asarray(B.Y[i]); filled += int(x0.any()); m, iq = B.st[i]; ink, blank = y == 1, y == 0
            Xn = (x0.astype(np.float32) - m) / iq; D = (xh.astype(np.float32) - x0) / iq; p = D[:, ink].mean(1); s = Xn[:, blank].mean(1)
            r = outline(ink) | dict(blank_px=int(blank.sum()), ignored_px=int((y == 255).sum()), iqr=float(iq), median=float(m))
            r |= dict(paint_profile=p.tolist(), sheet_profile=s.tolist(), paint_centre=centre(p), sheet_peak=peak(s), paint_level_q0=float(q @ p), paint_core_share=float((p[core] ** 2).sum() / max((p ** 2).sum(), 1e-12)))
            r['offset'] = r['paint_centre'] - r['sheet_peak']; am = np.argmax(np.stack([G(Xn[l], 2) for l in range(17)]), 0).astype(np.float32); r['sheet_undulation_sd'] = float(am[blank].std())
            r |= texture(Xn, blank, q); R['rows'].append(r)
            xr, yr = np.asarray(B.XR[i]), np.asarray(B.YR[i]); mr, qr = B.stR[i]; Xr = (xr.astype(np.float32) - mr) / qr; ki, kb = yr == 1, yr == 0
            if ki.sum() >= 20 and kb.sum() >= 200: pr = Xr[:, ki].mean(1) - Xr[:, kb].mean(1); sr = Xr[:, kb].mean(1); R['rowsR'].append(dict(real_profile=pr.tolist(), real_centre=centre(pr), real_sheet_peak=peak(sr), real_offset=centre(pr) - peak(sr), real_level_q0=float(q @ pr), place=str(B.placeR[i])))
            if i % 120 == 0: print(f'{time.time() - t0:6.0f}s {c} {i}/{n}', flush=True)
        R['filled_crops'] = filled; per[c] = R; print(f'{c}: {filled} of {n} crops non-empty; real-ink crops used {len(R["rowsR"])}', flush=True)
    keys = ['ink_px', 'parts', 'thickness', 'compactness', 'blank_px', 'ignored_px', 'iqr', 'median', 'paint_level_q0', 'paint_centre', 'sheet_peak', 'offset', 'paint_core_share', 'sheet_undulation_sd'] + [k for k in per['0B']['rows'][0] if k.startswith('band') or k in ('fibre coherence', 'gradient energy', 'neighbouring layers corr', 'papyrus sd (q image)')]
    col = lambda c, k: np.array([r[k] for r in per[c]['rows']], float); pl = {c: np.array(per[c]['place']) for c in per}
    print('\nper cell (crop mean, 95 % places) | 1B / 0B ratio of medians | 1B - 0B difference of means')
    for k in keys:
        b0, _ = boot(col('0B', k), pl['0B']); b1, _ = boot(col('1B', k), pl['1B']); rt = boot_ratio(col('1B', k), pl['1B'], col('0B', k), pl['0B']) if (col('0B', k) > 0).all() and (col('1B', k) > 0).all() else None; df = boot_diff(col('1B', k), pl['1B'], col('0B', k), pl['0B'])
        O['cells'][k] = dict(c0B=b0, c1B=b1, ratio_1B_0B=rt, diff_1B_0B=df); print(f'  {k:28s} 0B {fmt(b0)} | 1B {fmt(b1)} | ratio {fmtr(rt) if rt else "n/a":24s} | diff {fmt(df)}')
    for c in per:
        P = np.array([r['paint_profile'] for r in per[c]['rows']]); S = np.array([r['sheet_profile'] for r in per[c]['rows']]); Rr = np.array([r['real_profile'] for r in per[c]['rowsR']]) if per[c]['rowsR'] else None
        O[f'profiles_{c}'] = dict(paint=P.mean(0).round(4).tolist(), sheet=S.mean(0).round(3).tolist(), real=Rr.mean(0).round(4).tolist() if Rr is not None else None)
        print(f'  {c} mean paint profile (IQR units) ', np.round(P.mean(0), 3).tolist()); print(f'  {c} mean sheet profile                ', np.round(S.mean(0), 2).tolist())
        if Rr is not None: print(f'  {c} mean REAL ink-minus-blank profile', np.round(Rr.mean(0), 3).tolist())
    rr = {c: np.array([r['real_offset'] for r in per[c]['rowsR']], float) for c in per}; rp = {c: np.array([r['place'] for r in per[c]['rowsR']]) for c in per}
    if all(len(rr[c]) > 10 for c in rr):
        for c in per: O[f'real_offset_{c}'] = boot(rr[c], rp[c])[0]
        O['real_offset_diff'] = boot_diff(rr['1B'], rp['1B'], rr['0B'], rp['0B']); print(f"  REAL ink offset (centre - sheet peak): 0B {fmt(O['real_offset_0B'])}, 1B {fmt(O['real_offset_1B'])}, diff {fmt(O['real_offset_diff'])}")
    d = O['cells']['offset']['diff_1B_0B']; O['T4_rule'] = 'CANDIDATE' if (d[1] > 0 or d[2] < 0) and abs(d[0]) >= 1.0 else 'NOT A CANDIDATE'; print(f"T4 depth rule: offset 1B - 0B {fmt(d)} -> {O['T4_rule']}")
    t3 = {k: O['cells'][k]['ratio_1B_0B'] for k in ('thickness', 'ink_px')}; O['T3_rule'] = 'CANDIDATE' if any(r and (r[1] > 1.25 or r[2] < .8) for r in t3.values()) else 'NOT A CANDIDATE'; print(f"T3 outline rule: thickness ratio {fmtr(t3['thickness'])}, ink px ratio {fmtr(t3['ink_px'])} -> {O['T3_rule']}")
    t5 = [k for k in O['cells'] if (k.startswith('band') or k in ('fibre coherence', 'gradient energy', 'neighbouring layers corr', 'papyrus sd (q image)')) and O['cells'][k]['ratio_1B_0B'] and (O['cells'][k]['ratio_1B_0B'][1] > 1.5 or O['cells'][k]['ratio_1B_0B'][2] < .67)]
    O['T5_different'] = t5; print('T5 texture statistics DIFFERENT (ratio range wholly outside [0.67, 1.5]):', t5 or 'none')
    O['filled'] = {c: per[c]['filled_crops'] for c in per}; json.dump(O, open(a.out, 'w'), indent=1, default=float); np.savez_compressed(a.out.replace('.json', '_percrop.npz'), **{f'{c}_{k}': col(c, k) for c in per for k in keys}, **{f'{c}_place': pl[c] for c in per})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--limit', type=int); main(p.parse_args())
