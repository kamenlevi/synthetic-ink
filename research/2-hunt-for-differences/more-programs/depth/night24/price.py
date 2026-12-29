"""
  
  
  
  """
import os, sys, time, glob, hashlib; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ST = 'LABS/checks/work/runon/studio'; FIRST = (6, 4, 8, 3, 9, 2, 10, 0, 12, 5, 7); SHOW = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)
def plan():
    P = []
    for f in sorted(glob.glob(f'{H}/pub/P139_??.npz')):
        z = np.load(f); b = z['b']; V = z['v28'][6]; n = int(os.path.basename(f)[5:7]); C = []
        for y in range(16, 512 - 112 + 1, 32):
            for x in range(16, 512 - 112 + 1, 32):
                c = b[y:y + 96, x:x + 96]; a, o = (c == 1).mean(), (c == 0).mean()
                if min(a, o) >= .15 and (V[y - 16:y + 112, x - 16:x + 112] > 0).mean() > .95: C.append((min(a, o), y, x))
        C.sort(reverse=True); t = []
        for q, y, x in C:
            if all(max(abs(y - u), abs(x - v)) >= 128 for u, v in t): t.append((y, x))
            if len(t) == 3: break
        P += [(n, k, y, x) for k, (y, x) in enumerate(t)]
    P.sort(key=lambda p: (p[1], p[0])); np.savez(f'{H}/PRICE_PLAN.npz', p=np.array(P)); print(len(P), 'windows on', len({p[0] for p in P}), 'places')
def read(sec):
    import torch; torch.set_num_threads(1); assert hashlib.md5(open(f'{ST}/studio.py', 'rb').read()).hexdigest() == 'bc89e9c15632655c1d30a1f12fde42e4'; sys.path.insert(0, ST); import studio as S; os.makedirs(f'{H}/ans', exist_ok=True); W = S.weights('cpu', torch.float32); t0 = time.time(); k = 0
    for n, j, y, x in np.load(f'{H}/PRICE_PLAN.npz')['p']:
        if time.time() - t0 > float(sec): break
        o = f'{H}/ans/{n:02d}_{y}_{x}'
        try: os.close(os.open(o + '.mine', os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        z = np.load(f'{H}/pub/P139_{n:02d}.npz'); v = z['v28'][:, y - 16:y + 112, x - 16:x + 112]; A = []
        with torch.inference_mode():
            for f in FIRST: q = torch.from_numpy(v[f:f + 16].copy())[None].float().clamp_(0, 200).div_(255); A.append(S.net(q, W)[0, 16:112, 16:112].numpy())
        np.savez(o + '.tmp.npz', a=np.stack(A).astype(np.float32), first=FIRST, b=z['b'][y:y + 96, x:x + 96], prof=v[:, 16:112, 16:112].reshape(28, -1).mean(1), seg=str(z['seg'])); os.replace(o + '.tmp.npz', o + '.npz'); k += 1; print(time.strftime('%T'), n, y, x, round((time.time() - t0) / k / len(FIRST), 1), 's a reading', flush=True)
    print('READ DONE', k)
def card():
    """the same readings on the card, inside its queue: control windows of the card lane before and after (.01 at most), 3 windows against the processor (CPU_REF.npz), one window in 20 read twice; nothing is written as an answer unless all hold"""
    import torch; assert hashlib.md5(open(f'{ST}/studio.py', 'rb').read()).hexdigest() == 'bc89e9c15632655c1d30a1f12fde42e4'; sys.path.insert(0, ST); import studio as S; CTL = 'DISK/Prizes/ane/w/cardctl/controls8.npz'; assert hashlib.md5(open(CTL, 'rb').read()).hexdigest() == '07d30a4ecb8a11416a951ccc2d64e92f'; W = S.weights('mps', torch.float16); P = np.load(f'{H}/PRICE_PLAN.npz')['p']; X = {}; t0 = time.time(); B = 4
    def net(v): return S.net(torch.from_numpy(v).to(device='mps', dtype=torch.float32).clamp_(0, 200).div_(255).to(torch.float16), W)[:, 16:112, 16:112].float().cpu().numpy()
    def control(): z = np.load(CTL); k = [q for q in z.files if z[q].dtype == np.uint8 and z[q].ndim == 4][0]; r = [q for q in z.files if z[q].ndim == 3][0]; v = z[k][:, :16]; e = max(float(np.abs(1 / (1 + np.exp(-net(v[i:i + B].copy()))) - z[r][i:i + B]).max()) for i in range(0, len(v), B)); print('control windows, largest gap', round(e, 5), flush=True); return e
    with torch.inference_mode():
        c = [control()]; assert c[0] < .01, 'control'; A = []; X = {}
        def one(i): n, _, y, x = P[i]; X.get('n') == n or X.update(n=n, v=np.load(f'{H}/pub/P139_{n:02d}.npz')['v28']); q = [X['v'][f:f + 16, y - 16:y + 112, x - 16:x + 112] for f in FIRST]; return np.concatenate([net(np.stack(q[a:a + B])) for a in range(0, len(FIRST), B)])
        for i in range(len(P)):          # the plan's order: every place's first window, then every place's second; 7 minutes at most, whole windows only
            if time.time() - t0 > 400: break
            A.append(one(i)); i % 20 == 0 and print(time.strftime('%T'), i + 1, 'windows', round((time.time() - t0) / (i + 1) / len(FIRST), 3), 's a reading', flush=True)
        sig = lambda q: 1 / (1 + np.exp(-q)); d = max(float(np.abs(sig(one(i)) - sig(A[i])).max()) for i in range(0, len(A), 20)); c.append(control())
    P = P[:len(A)]; A = np.stack(A); assert max(c) < .01 and np.isfinite(A).all() and d < .01, ('not good', c, d); o = f'{H}/CPU_REF.npz'
    if os.path.exists(o): z = np.load(o); e = max(float(np.abs(1 / (1 + np.exp(-A[int(np.where((P == p).all(1))[0][0]), 0])) - 1 / (1 + np.exp(-a))).max()) for p, a in zip(z['p'], z['a'])); print('against the processor, largest gap of the chance', round(e, 4)); assert e < .02
    os.makedirs(f'{H}/ans', exist_ok=True)
    for (n, j, y, x), a in zip(P, A): z = np.load(f'{H}/pub/P139_{n:02d}.npz'); v = z['v28'][:, y:y + 96, x:x + 96]; f = f'{H}/ans/{n:02d}_{y}_{x}'; np.savez(f + '.tmp.npz', a=a, first=FIRST, b=z['b'][y:y + 96, x:x + 96], prof=v.reshape(28, -1).mean(1), seg=str(z['seg'])); os.replace(f + '.tmp.npz', f + '.npz')
    print('CARD GOOD', len(P), 'windows, twice the same within', round(d, 5), round(time.time() - t0), 's')
def auc(v, t):
    from scipy.stats import rankdata; r = rankdata(v); a = t == 1; n1, n0 = a.sum(), (~a).sum(); return (r[a].sum() - n1 * (n1 + 1) / 2) / n1 / n0
def load():
    O = []
    for f in sorted(glob.glob(f'{H}/ans/*.npz')):
        if '.tmp.' in f: continue
        z = np.load(f); i = [list(z['first']).index(s) for s in SHOW]; a = z['a'][i].reshape(len(SHOW), 24, 4, 24, 4).mean((2, 4)); b = z['b'][2::4, 2::4]; k = b != 255; t = b[k]; w = np.roll(b, 12, 0)[k]; O.append((str(z['seg']), [auc(q[k], t) for q in a], [q[k][t == 1].mean() - q[k][t == 0].mean() for q in a], auc(a[SHOW.index(6)][k][w != 255], w[w != 255]) if len({*w} & {0, 1}) == 2 else np.nan, z['prof']))
    return O
def say():
    O = load(); seg = np.array([o[0] for o in O]); A = np.array([o[1] for o in O]); L = np.array([o[2] for o in O]); h = SHOW.index(6); u, at = np.unique(seg, return_inverse=True); g = np.random.default_rng(7); C = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(4000)])[:, at].astype(float); r = lambda d: np.percentile((C @ d) / C.sum(1), [2.5, 97.5]); print(len(O), 'windows,', len(u), 'segments | clearness at home %.3f | labels moved 48 px: %.3f' % (A[:, h].mean(), np.nanmean([o[3] for o in O])))
    for j, s in enumerate(SHOW): d = A[:, j] - A[:, h]; a, b = r(d); la, lb = r(L[:, j] - L[:, h]); print(f'{s - 6:+d} layers: clearness {A[:, j].mean():.3f}, less home {d.mean():+.3f} [{a:+.3f}, {b:+.3f}]{" LARGE" if d.mean() <= -.02 and b < 0 else ""} | ink above bare {L[:, j].mean():.2f} = {L[:, j].mean() / L[:, h].mean():.2f} of home')
    np.savez(f'{H}/PRICE.npz', A=A, L=L, seg=seg, show=SHOW, prof=np.array([o[4] for o in O]))
if __name__ == '__main__': dict(plan=plan, read=read, say=say, card=card)[sys.argv[1]](*sys.argv[2:])
