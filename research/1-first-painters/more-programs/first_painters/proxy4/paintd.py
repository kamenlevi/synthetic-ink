"""

Output D_INPLACE_m<MODEL>.npz: ink, zero = int16 (17, sum of halo pixels) = round(value x 64), unclipped painter output; off = offsets; item = row in ITEMS_V2."""
import os, sys, json, time, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, cg5, paintlib as PL
def q16(x): assert np.isfinite(x).all() and np.abs(x).max() < 511.9, 'out of range'; return np.rint(x * 64).astype(np.int16)
def jobs(z, k, win):
    """x = the letter's own crop. prep() hides everything inside M before the painter sees it; the letter's field is the only ink in M, and the strength-0 twin has none"""
    o = []
    for i in k:
        y, x = int(z['y0'][i]), int(z['x0'][i]); X = np.array(win(str(z['win'][i]))[:, y:y + 160, x:x + 160]); M = np.unpackbits(z['M'][i], axis=-1).astype(bool); T = z['T'][i]; o.append((X, M, np.where(M, 0, T).astype(np.uint8), T, np.unpackbits(z['pap'][i], axis=-1).astype(bool), int(z['seed'][i])))
    return o
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(q) for q in ('items', 'win', 'model', 'ckpt', 'out')]; p.add_argument('--device', default='cpu'); p.add_argument('--venue'); p.add_argument('--steps', type=int, default=PL.STEPS); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); a = p.parse_args(); m = int(a.model); T0 = time.time(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4); assert a.dry or (a.device == 'cuda' and a.steps == PL.STEPS and not a.limit); dev = torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device; H = os.path.dirname(os.path.abspath(__file__))
    if not a.dry: V = json.load(open(a.venue)); assert V['verdict'] == 'PASS' and V['model'] == m and V['device'] == dev and V['ckpt'] == cg5.md5f(a.ckpt) and V['code']['paintlib.py'] == cg5.md5f(PL.__file__) and V['steps'] == PL.STEPS, 'REFUSED: this device has not passed the venue check for this painter'
    net, ck = PL.load(a.ckpt, m, a.device); z = np.load(a.items); k = np.flatnonzero(z['model'] == m)[:a.limit]; assert not set(ck['cfg']['wins']) & set(z['win'][k].tolist()), 'REFUSED: the painter was trained on one of these windows'; R = []
    for s in range(0, len(k), 8): R += PL.delta(net, jobs(z, k[s:s + 8], lambda n: np.load(f'{a.win}/{n}.npy', mmap_mode='r')), a.device, a.steps)
    n = f'{a.out}/D_INPLACE_m{m}.npz'; np.savez(n, ink=q16(np.concatenate([i for i, _ in R], 1)), zero=q16(np.concatenate([o for _, o in R], 1)), off=np.cumsum([0] + [i.shape[1] for i, _ in R]), item=z['item'][k], model=m)
    json.dump(dict(model=m, w=net.w, letters=len(R), complete=len(R) == int((z['model'] == m).sum()), dry=a.dry, steps=a.steps, device=dev, precision=PL.full_precision(net), items_md5=cg5.md5f(a.items), ckpt_md5=cg5.md5f(a.ckpt), code={q: cg5.md5f(f'{H}/{q}') for q in ('paintd.py', 'paintlib.py')} | {'cg5.py': cg5.md5f(cg5.__file__)}, files={os.path.basename(n): cg5.md5f(n)}, sec=time.time() - T0), open(f'{a.out}/PAINT_D_m{m}.json', 'w'), indent=1); print(f'D_m{m}: COMPLETE, {len(R)} letters, {time.time() - T0:.0f} s', flush=True)
