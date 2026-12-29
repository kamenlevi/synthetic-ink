"""false-VOID rate of (300b) clarification 2 on a clean placebo (real bare-minus-bare noise, no ink), per side: reading I = interval at the placebo's own best of 18 fits; reading II = interval at the letters' winning fit (fixed before the placebo is looked at); beside: placebo gives a verdict."""
import sys, numpy as np; sys.path.insert(0, 'LABS/diverse_v3/v3b'); import frame_test as FT
for s in 'AB':
    N, E3, E4, pl, _ = FT.filed(s); u = np.unique(pl); ix = [np.flatnonzero(pl == x) for x in u]; I, II, V, P = [], [], [], []
    for q in range(200):
        r = np.random.default_rng([400, q]); ch = r.integers(0, len(u), len(u)); ii = np.concatenate([ix[c] for c in ch]); lab = np.repeat(np.arange(len(u)), [len(ix[c]) for c in ch]); x = N[ii] * r.choice([-1, 1], len(ii))[:, None]; y = N[ii][r.permutation(len(ii))] * r.choice([-1, 1], len(ii))[:, None] + .5 * FT.tmpl(E3[ii], 1, True)
        a = FT.test(y, x, E3[ii], E4[ii], lab); b = FT.test(x, y, E3[ii], E4[ii], lab); I.append(not b['a95'][0] <= 0 <= b['a95'][1]); II.append(not a['plac95'][0] <= 0 <= a['plac95'][1]); V.append(b['word'] != 'not shown')
        bad = FT.test(y, x + .5 * FT.tmpl(E3[ii], 1, True), E3[ii], E4[ii], lab); P.append(not bad['plac95'][0] <= 0 <= bad['plac95'][1])
    print(f'{s}: clean placebo voided by reading I {np.mean(I):.2f}, by reading II {np.mean(II):.2f}; gives a verdict {np.mean(V):.3f} | placebo WITH ink (a .5) caught by reading II {np.mean(P):.2f}', flush=True)
