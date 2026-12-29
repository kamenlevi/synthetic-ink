"""loop/ft/score_ft.py: ft.py's `score`, one process, the reader on the Mac's GPU, everything after the map on the CPU as before. Why: on the CPU one window needs 7.6 GB a worker (18:01 memory incident) and the calibration's scoring would take hours.
Same letters, same four tiles, same blur, same bare pixels, same rank, same checks on weights and stems, same output file as ft.py 17103aef; the known-answer test (finished readers against DEV, every letter within 1e-4) judges the change of device before anything is read.
  score HALF START OUTDIR SCOREFILE LOCK TAG [TAG ...]   needs the GPU's turn from gpuq; LOCK = the judge's line naming this file's md5
  cmp                                                    made-up window: GPU map against CPU map (test/map_cpu.npy of mem_one.py), no letter"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ft2 as T, json, time, subprocess, numpy as np
Q = T.Q; Q.md5f(T.__file__) == '64b7c066b5PLACE_A721db87920fc3486c38' or Q.stop('ft2.py is not the checked 64b7c066'); ME = os.path.abspath(__file__); C4 = ((0, 0, 512), (448, 512, 1024))
def foot(): return next((l.split(':')[1].strip() for l in subprocess.run(['footprint', str(os.getpid())], capture_output=True, text=True).stdout.splitlines() if 'phys_footprint_peak' in l), '?')
def maps(x, nets, torch, HW):
    """x (17, HW, HW) already scaled, float32 -> (nets, HW, HW); each stem runs once a tile"""
    M = np.empty((len(nets), HW, HW), np.float32)
    with torch.no_grad():
        for y0, ya, yb in C4:
            for x0, xa, xb in C4:
                q = torch.from_numpy(np.ascontiguousarray(x[:, y0:y0 + 576, x0:x0 + 576])[None]).to('mps'); hs = {}
                for i, (n, own) in enumerate(nets):
                    if own not in hs: hs[own] = n.stem(q[:, None])
                    M[i, ya:yb, xa:xb] = torch.sigmoid(n.body(hs[own]))[0].float().cpu().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
    return M
def score(half, start, out, f, lock, *tags):
    t = open(lock).read() if os.path.exists(lock) else ''; '[the judge]' in t and 'SHORT FINE-TUNE MAY SCORE' in t and Q.md5f(ME) in t and T.R114 in t or Q.stop("no line of the judge's that names this file and (114) 3b23fa1a (105)"); os.path.exists(f) and Q.stop('scored once already'); start = int(start)
    R2, px, a2, torch = Q.frozen(); torch.mps.set_per_process_memory_fraction(.25); P, K, _ = Q.letters(half); all(Q.even(e['place']) for e in K) or Q.stop('odd place'); nets, W = [], []
    for g in tags:
        n = Q.reader(start, px, a2, torch); own = 'start'
        if g != 'START':
            p = g[5:] if g.startswith('FULL:') else f'{out}/{g}.pt'; sd = torch.load(p, map_location='cpu')
            if g.startswith('FULL:'): own = g
            else:
                J = json.load(open(f'{out}/{g}.json')); J['start'] == start and J['weights'] == Q.md5f(p) or Q.stop(f'{g}: record or weights differ'); all(torch.equal(sd[k], v) for k, v in n.state_dict().items() if k.startswith('stem.')) or Q.stop(f'{g}: the stem moved')
            n.load_state_dict(sd); W.append(Q.md5f(p))
        else: W.append(Q.PUB[start][1])
        nets.append((n.eval().to('mps'), own))
    ws = sorted({e['w'] for e in K}); S = np.full((2, len(tags), len(K)), np.nan); t0 = time.time()
    for c, w in enumerate(ws):
        st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [P.names[w]], {})[0]; M = maps((np.asarray(P.sv[w], np.float32) - st[0]) / st[1], nets, torch, px.HW); al = px.allow_of(P.t[w], P.pap[w])
        for i in range(len(nets)):
            sm = px.smooth(M[i]); sb = np.sort(sm[al]); rk = lambda e, p: float(px.rank_in(sb, sm[p[0]:p[0] + e['k'].shape[0], p[1]:p[1] + e['k'].shape[1]][e['k']]).mean())
            for j, e in enumerate(K):
                if e['w'] == w: S[0, i, j] = rk(e, e['own']); S[1, i, j] = float(np.mean([rk(e, p) for p in e['near']]))
        if c % 20 == 0: print('window', c + 1, 'of', len(ws), f'{time.time() - t0:.0f} s, peak {foot()}', flush=True)
    np.isfinite(S).all() or Q.stop('a letter without a score'); np.savez(f + '.tmp.npz', letter=S[0], bare=S[1], names=np.array(tags), place=np.array([e['place'] for e in K]), weight=np.array(W), start=start, half=half, code=Q.md5f(ME), device='mps'); os.replace(f + '.tmp.npz', f); print('SCORED', half, start, len(tags), 'readers', len(ws), 'windows', f'{time.time() - t0:.0f} s, peak {foot()}', Q.md5f(f), flush=True)
def cmp():
    R2, px, a2, torch = Q.frozen(); torch.mps.set_per_process_memory_fraction(.25); x = np.random.default_rng(0).normal(0, 1, (17, 1024, 1024)).astype(np.float32); n = (Q.reader(511, px, a2, torch).to('mps'), 'start'); maps(x, [n], torch, px.HW); t = time.time(); A = maps(x, [n] * 4, torch, px.HW); t = time.time() - t; B = np.load('test/map_cpu.npy'); np.array_equal(A[0], A[3]) or Q.stop('the GPU did not repeat itself'); d = np.abs(A[0] - B)
    a, b = px.smooth(A[0]), px.smooth(B); sa, sb = np.sort(a.ravel()), np.sort(b.ravel()); r = np.random.default_rng(1); e = []
    for _ in range(400): y, x0 = r.integers(0, 960, 2); q = (slice(y, y + 60), slice(x0, x0 + 40)); e.append(abs(px.rank_in(sa, a[q].ravel()).mean() - px.rank_in(sb, b[q].ravel()).mean()))
    print(f'MADE-UP WINDOW: map GPU - CPU at most {d.max():.1e}; box rank at most {max(e):.1e} (bar of the known answer 1e-4); 4 readers {t:.1f} s; peak {foot()}, GPU {torch.mps.driver_allocated_memory() / 1e9:.1f} GB')
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(score=lambda: score(*a), cmp=cmp)[c]()
