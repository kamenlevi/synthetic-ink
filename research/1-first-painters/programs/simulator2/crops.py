"""lab sim2: crops made by the painter lab's OWN filed pools (imported read-only, never edited), on the TRAINING half of one cell, one scroll a run (as dose4).
Each crop = (painted crop (17,128,128) float32 normalised as the trainer sees it, labels (128,128) uint8 1 ink / 0 blank / 255 ignored, the SAME crop unpainted, place).
place = surface component of the crop's window (D.seg), the unit the painter lab's ranges resample.

Arms: dose4 'L' / 'H' (or any strength via dose=), pair4 'PL' / 'PH' (only changes the BLANK crops of a batch, so its painted crops = dose4's), mix4 'M', gate4 'W' 'S' 'B' 'R'.
My own rng seeds only ([9917, tag, j]); the painter lab's seeds are not used for crops."""
import os, sys, json, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
S = 'LABS/first_painters/'; NX = f'{S}/code/proxy4/next'
if NX not in sys.path: sys.path.insert(0, NX)
import numpy as np
PACK, SPLIT, INK = f'{S}/data/cgen5/pack', f'{S}/data/a3speed/kit_real_v3/SPLIT3.json', 'DISK/prizes_renders/the painter lab/a3main'
PIN = {f'{PACK}/MANIFEST_V5.json': 'd5f670278f7ac87e060b37027d1c19a0', f'{PACK}/STORES.json': 'c6613df7b9be73e4a0276c49d6ffdb81', SPLIT: '9a50c243ad3e181ed336c78768dbcb63',
       f'{S}/data/teach/dials/V2.json': '389b632c04c7b681a8009713cf0ca376', f'{S}/data/teach/dials/unit.npy': 'e86df84be059ccf3b7feed08273bd655',
       f'{NX}/dose4.py': '4fdac25ed5d59e4728ec16e45eb2729d', f'{NX}/gate4.py': 'f65f8a9f7351662741c9b5b0db5af9b8', f'{NX}/cutter.py': '4cb99e6b609eebe2bf1423316de9cac8',
       f'{NX}/pair4.py': '54775a9b3903c90b02cb07c04eadfe5a', f'{NX}/mix4.py': 'a162c5793961354f39f1cc9b2862cb57'}
SCROLL = {'0B': 'PHerc0139', '1B': 'PHerc0814'}
import mix4 as MX          # imports pair4 -> dose4 -> gate4; mix4's pool is the outermost (handles L/H/PL/PH/M/PM)
P4, T, G, A = MX.P, MX.T, MX.G, MX.A
def check():
    for f, m in PIN.items(): assert A.md5f(f) == m, f'REFUSED: {f} md5 changed'
    return {os.path.basename(f): m for f, m in PIN.items()}
_F = None
def frozen():
    global _F
    if _F is None:
        cg5, px, a2, run = A.frozen(); import stem3; stem3.add(px, a2); _F = (px, a2)
    return _F
def world(cell):
    """the painter lab's dose4.world (training half of the cell, one scroll), seed 1 as in read_dose4"""
    assert cell in SCROLL, 'REFUSED: only cells 0B / 1B'
    px, a2 = frozen(); sp = json.load(open(SPLIT)); D, TU, W, src, ink = T.world(PACK, px, a2, cell, SPLIT, INK, sp, 1, scroll=SCROLL[cell]); return dict(D=D, TU=TU, W=W, src=src, ink=ink, cell=cell, V0=ink.V)
def pool(w, arm, dose=None):
    """the painter lab's pool for the arm; dose= sets the strength of dose4's paint in MEMORY (spread = half, as dose4); arm 'R' = real ink of the same source windows"""
    px, a2 = frozen()
    if dose is not None:
        assert arm in ('L', 'H'); T.DOSE[arm] = float(dose)
    w['ink'].V = w['V0']                                                                           # the dials as loaded (dose4 / mix4 replace ink.V on every pool call)
    if arm in ('W', 'S', 'B', 'R'): return GATE_POOL(arm, a2, px, w['D'], w['TU'], w['W'], 1, w['ink'], w['src'])
    G.ARMS.update({k: (1, 0, 0) for k in T.DOSE})
    return MX.pool(arm, a2, px, w['D'], w['TU'], w['W'], 1, w['ink'], w['src'])
def GATE_POOL(arm, a2, px, D, TU, W, seed, ink, src):
    """gate4's own pool (its file's function, not the patched G.pool), for arms W / S / B / R"""
    import importlib.util
    spec = importlib.util.spec_from_file_location('gate4_pristine', f'{NX}/gate4.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    ink.__class__ = g.Ink                                                                           # gate4 arm S uses V2.json's per-scroll strength (ink.V as loaded)
    return g.pool(arm, a2, px, D, TU, W, seed, ink, src)
def take(p, w, n, tag, t0=None):
    """n crops through pool.one with my rng [9917, tag, j]; -> X (n,17,128,128) f16 painted, X0 unpainted, Y (n,128,128) u8, place (n,) int, win (n,) str"""
    X = np.empty((n, 17, 128, 128), np.float16); X0 = np.empty_like(X); Y = np.empty((n, 128, 128), np.uint8); pl = np.empty(n, np.int64); wn = []
    for j in range(n):
        v, l, v0, meta = p.one(np.random.default_rng([9917, tag, j])); X[j] = v; X0[j] = v0; Y[j] = l; wn.append(meta[0]); pl[j] = int(w['D'].seg[meta[0]])
    return dict(X=X, X0=X0, Y=Y, place=pl, win=np.array(wn))
if __name__ == '__main__':
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))
    print(check()); t = time.time(); w = world(sys.argv[1]); print('world', sys.argv[1], f'{time.time() - t:.1f} s', len(w['W']), 'windows', len(set(w['D'].seg[n] for n in w['W'])), 'places', flush=True)
    p = pool(w, sys.argv[2]); t = time.time(); Z = take(p, w, int(sys.argv[3]), 1); dt = time.time() - t
    d = (Z['X'].astype(np.float32) - Z['X0'].astype(np.float32)); m = Z['Y'] == 1
    print(f'{sys.argv[3]} crops {dt:.1f} s ({dt / int(sys.argv[3]):.2f} s a crop); ink px a crop {m.sum((1, 2)).mean():.0f}, blank {(Z["Y"] == 0).sum((1, 2)).mean():.0f}; places {len(set(Z["place"]))}; '
          f'paint-unpaint at ink px mean {d.transpose(1, 0, 2, 3)[:, m].mean():+.4f} sd {d.transpose(1, 0, 2, 3)[:, m].std():.4f}; off ink max|d| {np.abs(d.transpose(1, 0, 2, 3)[:, ~m]).max():.4f}  DRY, not a result', flush=True)
