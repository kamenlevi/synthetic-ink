"""lab purity audit.py (report-only, after the surprise of 12:15: 0814 faint UB ~1 vs predicted .4-.7). Descriptive checks of the faint code path, no new estimator.
"""
import sys, json
import numpy as np
F, OUT = sys.argv[1], sys.argv[2]; BINS = ('faint', 'mid', 'strong'); res = {}
for cell in ('1A', '1B', '0B'):
    Z = np.load(f'{F}/feat_{cell}.npz'); meta = json.loads(str(Z['meta'])); ok = (Z['nl'] >= 10) & np.isfinite(Z['L'])
    for s, sc in enumerate(meta['scrolls']):
        for b, bn in enumerate(BINS):
            m = ok & (Z['scroll'] == s) & (Z['bin'] == b)
            if m.sum() < 5: continue
            L, Ll, H, Hl = Z['L'][m], Z['Ll'][m], Z['H'][m], Z['Hl'][m]; q = lambda v: [float(np.nanquantile(v, p)) for p in (.1, .25, .5, .75, .9)]
            # per-window power: letters in windows whose own null is almost always far carry no information
            P0 = np.nanmean(Ll > 96, 1)
            res[f'{sc} {cell} {bn}'] = dict(n=int(m.sum()), L_q10_25_50_75_90=q(L), nullL_q=q(Ll.ravel()), share_L_lt10=float(np.mean(L < 10)), null_share_L_lt10=float(np.nanmean(Ll < 10)),
                share_H0=float(np.mean(H < 1)), null_share_H0=float(np.nanmean(Hl < 1)), share_letters_with_P0_gt_0p9=float(np.mean(P0 > .9)), share_letters_with_P0_lt_0p5=float(np.mean(P0 < .5)),
                far96_where_P0_lt_0p5=float(np.mean(L[P0 < .5] > 96)) if (P0 < .5).any() else None, P0_where_P0_lt_0p5=float(np.mean(P0[P0 < .5])) if (P0 < .5).any() else None,
                windows=int(len(np.unique(Z['win'][m]))), tmed_median=float(np.median(Z['tmed'][m])))
    # per window: faint vs mid/strong counts (0814 / 0139), to see whether faint letters sit in windows with little mid/strong text
    W = {}
    for w in np.unique(Z['win']):
        mw = ok & (Z['win'] == w); sc = meta['scrolls'][int(Z['scroll'][mw][0])] if mw.any() else '?'
        W[meta['wins'][int(w)]] = dict(scroll=sc, faint=int((mw & (Z['bin'] == 0)).sum()), ms=int((mw & (Z['bin'] >= 1)).sum()), faint_far96=float(np.mean(Z['L'][mw & (Z['bin'] == 0)] > 96)) if (mw & (Z['bin'] == 0)).any() else None,
                                      faint_null_far96=float(np.nanmean(Z['Ll'][mw & (Z['bin'] == 0)] > 96)) if (mw & (Z['bin'] == 0)).any() else None)
    res[f'windows {cell}'] = W
json.dump(res, open(OUT, 'w'), indent=1)
for k, v in res.items():
    if k.startswith('windows'): continue
    print(f"{k:24s} n {v['n']:4d} w {v['windows']:3d} | L q10/25/50/75/90 {' '.join(f'{x:5.0f}' for x in v['L_q10_25_50_75_90'])} | null {' '.join(f'{x:5.0f}' for x in v['nullL_q'])} | L<10 {v['share_L_lt10']:.2f} (null {v['null_share_L_lt10']:.2f}) | H0 {v['share_H0']:.2f} (null {v['null_share_H0']:.2f}) | P0>.9 {v['share_letters_with_P0_gt_0p9']:.2f} P0<.5 {v['share_letters_with_P0_lt_0p5']:.2f}: far {v['far96_where_P0_lt_0p5'] if v['far96_where_P0_lt_0p5'] is None else round(v['far96_where_P0_lt_0p5'], 2)} vs P0 {v['P0_where_P0_lt_0p5'] if v['P0_where_P0_lt_0p5'] is None else round(v['P0_where_P0_lt_0p5'], 2)}")
