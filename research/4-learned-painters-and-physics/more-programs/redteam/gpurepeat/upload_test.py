"""upload_test.py SECONDS OUT: the lead's question of 04:37: is it the upload? MADE-UP windows and references of the painter lab's gpudiag.py; no papyrus, no letter.
asis: score_ft.maps' own steps (the host array is a temporary nobody holds); AFTER a tile's maps are finished the tile is read back from the GPU and compared byte for byte with the source, so the timing before the computing is untouched. held: the array in a named variable and torch.mps.synchronize() after the upload. Blocks of 10 windows, in turn.
For every tile: upload right or wrong, and which readers' maps are off by more than .001 from the processor's."""
import sys, os, json, time; sys.path.insert(0, 'LABS/first_painters/loop/ft/gpudiag'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpudiag as G, safe_twice as M, numpy as np
S, Q = G.S, G.Q; R2, px, a2, torch = Q.frozen(); REF = np.load(os.path.dirname(G.__file__) + '/ref.npz')['M']; W = G.windows(); torch.mps.set_per_process_memory_fraction(.25); N = G.nets('mps', torch, px, a2); T = {m: dict(tiles=0, upload_wrong=0, map_wrong=0, both=0) for m in ('asis', 'held')}; ev = []; t0 = time.time(); k = 0; u0 = M.others()
with torch.no_grad():
    while time.time() - t0 < float(sys.argv[1]):
        m = ('asis', 'held')[k // 10 % 2]; w = k % 4; k += 1; x = W[w]
        for y0, ya, yb in S.C4:
            for x0, xa, xb in S.C4:
                if m == 'asis': q = torch.from_numpy(np.ascontiguousarray(x[:, y0:y0 + 576, x0:x0 + 576])[None]).to('mps')
                else: h = np.array(x[:, y0:y0 + 576, x0:x0 + 576])[None]; q = torch.from_numpy(h).to('mps'); torch.mps.synchronize()
                hs = {}; off = []
                for i, (n, own) in enumerate(N):
                    if own not in hs: hs[own] = n.stem(q[:, None])
                    p = torch.sigmoid(n.body(hs[own]))[0].float().cpu().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
                    if not np.abs(p - REF[w][i, ya:yb, xa:xb]).max() <= 1e-3: off.append(i)
                b = q.cpu().numpy()[0]; s = x[:, y0:y0 + 576, x0:x0 + 576]; bad = not np.array_equal(b, s); t = T[m]; t['tiles'] += 1; t['upload_wrong'] += bad; t['map_wrong'] += bool(off); t['both'] += bool(bad and off)
                if bad or off: e = dict(t=round(time.time() - t0), mode=m, window=w, tile=[y0, x0], readers_off=off, upload_wrong=bad, px_wrong=float((b != s).mean()), layers=np.flatnonzero((b != s).any((1, 2))).tolist(), rows=[int(v) for v in np.flatnonzero((b != s).any((0, 2)))[[0, -1]]] if bad else None); ev.append(e); print('MISS', json.dumps(e), flush=True)
        if k % 40 == 0: print(f'{time.time() - t0:.0f} s', json.dumps(T), flush=True)
u1 = M.others(); r = dict(table=T, events=ev, others_ms={p: round((v - u0.get(p, 0)) / 1e6) for p, v in u1.items() if v > u0.get(p, 0)}); json.dump(r, open(sys.argv[2], 'w'), indent=1); print('DONE', json.dumps(T), 'others', r['others_ms'])
