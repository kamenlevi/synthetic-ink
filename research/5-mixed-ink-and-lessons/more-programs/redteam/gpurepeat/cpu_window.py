"""cpu_window.py START WINDOW [WINDOW ...]: the start reader's map of a scoring window, computed on the CPU with score_ft's own tiles, against what the GPU run C_P4A_<start>.npz.two.npz stored for BARE papyrus px (map values, histogram by logit, .005 a bin). No letter's score is opened. Share of px in another place = half the summed difference of the two histograms at .1-logit bins (the fine bins differ by rounding)."""
import sys, time, numpy as np; sys.path.insert(0, 'LABS/redteam/twoprints'); import two as X
C, S, Q = X.C, X.S, X.Q; s = int(sys.argv[1]); R2, px, a2, torch = Q.frozen(); torch.set_num_threads(4); L = json_l = C.load('LABS/first_painters/loop/ft/clear/CLEAR2_P4A.json')[1]; RM = Q.imp('read_p4m'); P = RM.R.cg5.Pack(RM.PACK, 0, 'train'); at = {n: i for i, n in enumerate(P.names)}; ws = sorted({at[e['n']] for e in L}); z = np.load(f'LABS/redteam/gpu/scores/C_P4A_{s}.npz.two.npz', allow_pickle=False); r = [str(x) for x in z['names']].index('START'); net = Q.reader(s, px, a2, torch)
def bins(h): return np.add.reduceat(h, np.arange(0, len(h), 20)).astype(float)
for n in sys.argv[2:]:
    t = time.time(); w = at[n]; c = ws.index(w); st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [n], {})[0]; x = (np.asarray(P.sv[w], np.float32) - st[0]) / st[1]; M = np.empty((px.HW, px.HW), np.float32)
    with torch.no_grad():
        for y0, ya, yb in S.C4:
            for x0, xa, xb in S.C4: q = torch.from_numpy(np.ascontiguousarray(x[:, y0:y0 + 576, x0:x0 + 576])[None]); M[ya:yb, xa:xb] = torch.sigmoid(net.body(net.stem(q[:, None])))[0].float().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
    al = px.allow_of(P.t[w], P.pap[w]); a, b = bins(X.hist(px.smooth(M)[al])), bins(z['bare'][r, c]); print(f'{s} {n}: bare px {int(a.sum())} / {int(b.sum())}, px in another place {.5 * np.abs(a - b).sum() / a.sum():.4%}', f'({time.time() - t:.0f} s, peak {S.foot()})', flush=True)
