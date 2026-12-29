"""lab learned3 run3.py: fits L3 on real clear letters, and paints the held-out half. Every step saves its own file and is skipped when that file exists, so a stopped run goes on where it was.
Halves = lab match's own two halves of the places: the painter for one half learns from the OTHER half only, on top of lab match's table solved on that same other half. So neither the base nor L3 has seen the letters it is judged on.
  crops SIDE TABLEPREFIX MODULE   -> big/IN_<side>.npz: hosts, base change, real letters, cores, edge curves (96 x 96)
  fit SIDE HALF KIND SEED STEPS DEV [LIMIT]   KIND: cheap (links, tails, spreads; no free filter) | l3 | net   HALF = the half it will PAINT.  LIMIT letters = a dry run, saved apart
  paint SIDE HALF KIND SEED DEV   -> big/Y_<side>_<half>_<kind>_<seed>.npz (uint8), idx
DEV mps runs only through the GPU queue, after the calibration's ranking and the checker's PASS."""
import sys, os, time, json, hashlib; av = sys.argv[1:]; sys.path.insert(0, 'LABS/learned3/code'); H3 = 'LABS/learned3'; BIG = f'{H3}/big'; c = slice(16, 112)
def crops(s, tab, mod):
    sys.argv = ['x']; sys.path.insert(0, 'LABS/match/code'); from base import Side, core, np; import importlib.util as U, cpaint as P; sp = U.spec_from_file_location('look_mod', mod); I = U.module_from_spec(sp); sp.loader.exec_module(I); S = Side(s); T = {h: json.load(open(f'{tab}_{s}_{h}.json')) for h in '01'}; Q = {h: {k: np.asarray(T[h][k], np.float32) for k in ('g', 'h', 's', 'd', 'ref0', 'wf_px', 'wf_w')} for h in '01'}; n = S.n; O = {k: np.zeros((n, 17, 96, 96), t) for k, t in (('host', np.uint8), ('real', np.uint8), ('base', np.float16))}; W = np.zeros((n, 96, 96), np.float16); C = np.zeros((n, 96, 96), bool)
    for i in range(n):
        h = '0' if S.fit[i] else '1'; t, q = T[h], Q[h]; X = S.x(i); sd = S.sd[i]; x = np.moveaxis(X[1], 0, -1).astype(np.float32); wf = np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32); z = np.random.default_rng([900060, ord(s), i]).standard_normal(4); e = t['spread']; ln = lambda k, v: float(np.exp(e.get(k, 0.) * v - .5 * e.get(k, 0.) ** 2)); b = np.asarray(t['b'], np.float32) + e.get('b', 0.) * z[3] if 'b' in e or np.ndim(t['b']) else t['b']
        y = I.look(x, wf, np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32) if 'wb_px' in t else P.weight(sd), q, t['p'], t['q'], t['r'], b, ln('F', z[0]), ln('d', z[1]), e.get('z', 0.) * z[2]); O['host'][i], O['real'][i], O['base'][i], W[i], C[i] = X[1][:, c, c], X[0][:, c, c], np.moveaxis(y, -1, 0)[:, c, c], wf[c, c], core(sd)[c, c]
    [np.save(f'{BIG}/IN_{s}_{k}.npy', v) for k, v in dict(O, wf=W, core=C).items()]          # one file each, read piece by piece
    np.savez(f'{BIG}/IN_{s}.npz', fit=S.fit, place=S.place, md5=np.array([hashlib.md5(open(f, 'rb').read()).hexdigest() for f in (mod, f'{tab}_{s}_0.json', f'{tab}_{s}_1.json')])); print(s, n, 'letters')
def load(s, half, own):
    """own = True: the letters of `half` itself (to paint); False: the other half (to learn from)"""
    import numpy as np, torch; Z = np.load(f'{BIG}/IN_{s}.npz'); k = Z['fit'] if (half == '0') == own else ~Z['fit']; t = lambda n: torch.from_numpy(np.load(f'{BIG}/IN_{s}_{n}.npy', mmap_mode='r')[k]); return np.flatnonzero(k), t('host'), t('base'), t('wf'), t('core'), t('real')
def make(kind):
    import torch, l3; torch.manual_seed(0); M = l3.L3(17, net=32 if kind == 'net' else 0)
    return M
def fit(s, half, kind, seed, steps, dev, limit=0):
    import numpy as np, torch, l3; torch.set_num_threads(1); f = f'{BIG}/{"DRY_" if limit else ""}M_{s}_{half}_{kind}_{seed}.pt'
    if os.path.exists(f) and not limit: print('have', f); return
    ix, H, B, W, C, R = load(s, half, False)
    if limit: g = np.random.default_rng(914900).permutation(len(ix))[:limit]; H, B, W, C, R = (a[g] for a in (H, B, W, C, R))
    M = l3.Cheap() if kind == 'cheap' else make(kind); t = time.time(); h = l3.fit(M, H, B, W, C, R, C, steps=steps, bs=min(16, len(H)), lr=.01, pen=.02, seed=seed, dev=dev, log=max(steps // 4, 1)); n = max(steps, 1); torch.save(dict(state={k: v.cpu() for k, v in M.state_dict().items()}, hist=h, steps=steps, seed=seed), f); print(f'{s} half {half} {kind} seed {seed}: {len(H)} letters, {steps} steps on {dev}, {(time.time() - t) / n:.2f} s a step with set-up, distance {np.mean(h[:5]):.4f} -> {np.mean(h[-10:]):.4f}', flush=True)
def paint(s, half, kind, seed, dev):
    import numpy as np, torch, l3; torch.set_num_threads(1); ix, H, B, W, C, R = load(s, half, True); M = l3.Cheap() if kind == 'cheap' else make(kind); M.load_state_dict(torch.load(f'{BIG}/M_{s}_{half}_{kind}_{seed}.pt')['state']); M.to(dev); g = np.random.default_rng([915000, ord(s), int(half), int(seed)]); Y = []
    with torch.no_grad():
        for i in range(0, len(ix), 8): x = H[i:i + 8].float(); z = torch.from_numpy(g.standard_normal((len(x), 2)).astype(np.float32)); y = x + B[i:i + 8].float() + M.change(x.to(dev), W[i:i + 8].float().to(dev), z.to(dev), l3.fields(g, len(x), 96, 96).to(dev)).cpu(); Y.append(torch.where(x > 0, y.round().clamp(1, 255), 0 * y).numpy().astype(np.uint8))
    np.savez(f'{BIG}/Y_{s}_{half}_{kind}_{seed}.npz', idx=ix, Y=np.concatenate(Y)); print('painted', len(ix))
if __name__ == '__main__':
    if av[0] == 'crops': crops(*av[1:4])
    elif av[0] == 'fit': fit(av[1], av[2], av[3], int(av[4]), int(av[5]), av[6], int(av[7]) if len(av) > 7 else 0)
    elif av[0] == 'paint': paint(av[1], av[2], av[3], int(av[4]), av[5])
