""""""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from crops_loop import *
half = sys.argv[1]; T = table(); P = Pack(); L = []
for w in sorted(x for x, r in T.items() if r[0] == half and r[2] == 'LOOP'):
    v, t, pap = P.win(w); ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (v == 0).mean(0)
    for c in range(1, n + 1):
        K = (lab == c) & pap
        if K.sum() < 100 or np.median(t[lab == c]) >= 208 or fits(K, vz) is None: continue
        L.append(((lab == c) & ~pap).sum() / (lab == c).sum())
L = np.array(L); print(half, len(L), 'letters; cut at all:', int((L > 0).sum()), f'({(L > 0).mean():.1%}); more than 2 % of the letter cut: {(L > .02).mean():.1%}; largest {L.max():.2f}')
