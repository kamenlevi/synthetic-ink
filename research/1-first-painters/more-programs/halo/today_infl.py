"""lab halo TODAY-MM, report-only POST HOC check (after the filed TODAY-MM word): where does REAL's extra spread over TODAY (one mask al & bl) come from?
On the letters that have exact-mask spots (MASKX BOTH), halo 2-8, places redrawn (2,000 draws, seed 7892), each letter once:
  A = var REAL_m - var MASKX   (ink: real letter vs bare papyrus of its OWN window, through (nearly) the same pixels; MASKX uses al, REAL_m al & bl)
  B = var MASKX - var BLANK_m  (papyrus: bare papyrus of the letter's own window vs the painter's HOST papyrus, both through the real letter's pixels)
  C = var BLANK_m - var TODAY_m (paint on the host)
  A + B + C = var REAL_m - var TODAY_m (the filed Delta, on these letters)
Also the filed Delta without the letters that have no exact-mask spot, and without the single most extreme REAL_m letter.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
def P(*x): print(*x, flush=True); T.append(' '.join(map(str, x)))
for trip in sys.argv[2:]:
    h, t, m = trip.split(':'); Z = dict(np.load(h)); X = dict(np.load(t)); Q = dict(np.load(m)); assert (Z['item'] == X['item']).all() and (Z['item'] == Q['item']).all(); c = str(Z['cell']); J['cells'][c] = C = {}
    R, B, TD = X['REAL_m'][:, 4], X['BLANK_m'][:, 4], X['TODAY_m'][:, 4]; MX = np.concatenate([Q['near'][:, :, 4], Q['any'][:, :, 4]], 1)
    base = ~np.isnan(R) & ~np.isnan(B) & ~np.isnan(TD); has = (~np.isnan(MX)).any(1); z = np.abs(R - np.nanmedian(R[base])); top = np.zeros(len(R), bool); top[np.nanargmax(np.where(base, z, -1))] = True
    def dl(ok, seed=7892):
        W = HC.draws(Z['place'][ok], 2000, seed); vR, vT = HC.wstats(R[ok][:, None], W)[1], HC.wstats(TD[ok][:, None], W)[1]; return HC.ci(vR - vT)
    for nm, ok in (('all letters (the filed line)', base), ('letters with exact-mask spots', base & has), ('all but the most extreme REAL', base & ~top)):
        C[nm] = dl(ok); P(f'{c} Delta (var REAL_m - var TODAY_m), {nm}: n {ok.sum()}: {g(C[nm])}')
    ok = base & has; W = HC.draws(Z['place'][ok], 2000, 7892); vR = HC.wstats(R[ok][:, None], W)[1]; vX = HC.wstats(MX[ok], W)[1]; vB = HC.wstats(B[ok][:, None], W)[1]; vT = HC.wstats(TD[ok][:, None], W)[1]
    C['parts'] = dict(n=int(ok.sum()), A_ink=HC.ci(vR - vX), B_papyrus=HC.ci(vX - vB), C_paint=HC.ci(vB - vT), total=HC.ci(vR - vT), sd=dict(REAL_m=float(np.sqrt(vR[0])), MASKX=float(np.sqrt(vX[0])), BLANK_m=float(np.sqrt(vB[0])), TODAY_m=float(np.sqrt(vT[0]))))
    p = C['parts']; P(f'{c} parts (n {p["n"]}): A ink (REAL_m - own-window bare) {g(p["A_ink"])} | B papyrus (own-window bare - host bare) {g(p["B_papyrus"])} | C paint (host bare - TODAY) {g(p["C_paint"])} | total {g(p["total"])} | sd REAL_m {p["sd"]["REAL_m"]:.3f}, own-window bare {p["sd"]["MASKX"]:.3f}, host bare {p["sd"]["BLANK_m"]:.3f}, TODAY_m {p["sd"]["TODAY_m"]:.3f}')
    P(f'{c} most extreme REAL_m letter: item {int(Z["item"][top][0])}, REAL_m halo {R[top][0]:+.2f}, has exact-mask spots: {bool(has[top][0])}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
