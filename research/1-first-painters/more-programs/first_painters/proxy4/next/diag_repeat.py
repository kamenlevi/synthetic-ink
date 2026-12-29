"""How big are the MPS glitches: infer each of the 53 windows R times with MB s511 (px.infer, readers unchanged); per window, the max |map - first map| over repeats and how many px differ. Prints sizes only."""
import sys, os, json, argparse, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_mix as R, torch, cv2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal')]; p.add_argument('--device', default='mps'); p.add_argument('--go'); p.add_argument('--reps', type=int, default=4); a = p.parse_args()
P, L, C = R.letters(a.pack, a.split, a.shares, False); ws = sorted({e['w'] for e in L}); torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = R.A.frozen(); R.T3.stem3.add(px, a2); R.T3.stem3.full_precision()
Z = json.load(open(a.seal)); n = 'T3__MB__0B__s511'; r = R.find(a.roots, n); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{r}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); bad = []; t0 = time.time()
for w in ws:
    x = np.asarray(P.sv[w]); st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda q: P.sv[w]), P=staticmethod(lambda q: P.pap[w]))), [P.names[w]], {})[0]; M0 = px.infer(m, x, st, a.device)
    for k in range(a.reps - 1):
        M1 = px.infer(m, x, st, a.device); d = np.abs(M1 - M0)
        if d.max() > 0: bad.append((w, k, float(np.nanmax(d)), int((d > 0).sum()), int(d.size), float(np.nanmean(np.abs(M0))))); print('DIFF window', w, 'rep', k + 1, f'max |d| {np.nanmax(d):.4g}, px differing {(d > 0).sum()} of {d.size}, mean |map| {np.nanmean(np.abs(M0)):.4g}', flush=True)
print(f'{len(ws)} windows x {a.reps} infers, {time.time() - t0:.0f} s: {len(bad)} differing repeats; torch {torch.__version__}')
