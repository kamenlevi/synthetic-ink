"""lab learned4 t_cardnet.py: the SAME quantity on card and processor, as my line of 22 Dec 11:53 should have asked: states4c.losses (32 held-out letters and their bare spots, three fixed noise levels, both switches, noise drawn on the processor) for the ten kept states, on the card, beside out/ST_<t>.npy from the processor. BARS, set at 11:53 and 08:25, not changed: each of the four mean losses of every state within .0005; and state 8000's own output within .001 of its spread.
"""
import sys, os, time; av = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
import numpy as np, torch, gen4c as G; F = f'{L4}/big/T_cardnet.pt'; LEV = (4., 1., -2.); TT = range(800, 8001, 800)
st = lambda t: torch.load(f'{L4}/big/G4C_B_0_0_s{t}.pt', weights_only=False, map_location='cpu')['E']
@torch.no_grad()
def losses(M, Z, keep=None):
    d = G.DEV; o = []
    for k in range(0, len(Z['x'][0]), 8):
        row = []
        for a in (0, 1):
            x, sd = Z['x'][a][k:k + 8], Z['sd'][a][k:k + 8].numpy(); R, K = (torch.from_numpy(v) for v in G.region(sd)); w = R[:, None]; l = torch.zeros(2, len(x))
            for i, lv in enumerate(LEV):
                e = torch.randn(x.shape, generator=torch.Generator().manual_seed(972300 + k * 10 + i)); L = torch.full((len(x),), lv); al, s = (v[:, None, None, None] for v in G.al(L)); xin = torch.where(w > 0, al * x + s * e, x); v = al * e - s * x
                for t in (0, 1):
                    p = M(xin.to(d), R.to(d), K.to(d), torch.full((len(x),), float(t), device=d), L.to(d)).cpu(); l[t] += (((p - v) ** 2) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)) / 17 / len(LEV)
                    if keep is not None and k == 0: keep[a, lv, t] = p[w.expand_as(p) > 0]
            row += [l[1], l[0]] if a == 0 else [l[0], l[1]]
        o.append(torch.stack(row, 1))
    return torch.cat(o).numpy()
t0 = time.time()
if av[0] == 'prep':
    import states4c as S; get, hold = S.held(); q = [[get(i, a) for i in hold] for a in (0, 2)]; Z = dict(x=[torch.from_numpy(np.stack([v[0] for v in c])) for c in q], sd=[torch.from_numpy(np.stack([v[1] for v in c])) for c in q]); M = G.Net(); M.load_state_dict(st(8000)); keep = {}; r = losses(M.eval(), Z, keep); g = np.abs(r - np.load(f'{L4}/out/ST_8000.npy')).max(); assert g < 1e-5, g; torch.save(dict(Z, keep=keep), F); print(f'prepared, {len(hold)} letters; my copy of the measure gives states4c.py\'s own numbers (largest gap {g:.1e}), {time.time() - t0:.0f} s')
else:
    assert G.DEV == ('mps' if os.environ.get('EYE_DEV') == 'mps' else 'cpu'); Z = torch.load(F); M = G.Net().to(G.DEV).eval(); w = []
    for t in TT:
        M.load_state_dict(st(t)); keep = {} if t == 8000 else None; r = losses(M, Z, keep); c = np.load(f'{L4}/out/ST_{t}.npy'); d = np.abs(r.mean(0) - c.mean(0)).max(); w.append(d); print(f'   step {t}: {G.DEV} {r.mean(0).round(5).tolist()} processor {c.mean(0).round(5).tolist()} largest difference {d:.1e}, of a single letter {np.abs(r - c).max():.1e}', flush=True)
    o = max(float((keep[k] - v).abs().max() / v.std()) for k, v in Z['keep'].items()); ok = max(w) < 5e-4 and o < 1e-3; print('PASS' if ok else 'FAIL', f'ten states, same quantity: largest difference {max(w):.1e} (bar 5e-4); output of state 8000 {o:.1e} of its spread (bar 1e-3); {time.time() - t0:.0f} s'); sys.exit(0 if ok else 4)
