"""lab fe3host (the test rulesf952b17) step 2: FE3's real-ink TARGET statistics, per letter, on one cell's TRAIN half, by the SAME functions, unchanged and md5-pinned:
  basics.py 9ab417d2 real()  -> K area (shape[0]: G5), d_K_other_ink (finite = other labelled ink in the K + 24 px canvas: G6's real definition, 198 / 449), dose (G8);
  depth.py 3a8b3d00 real()   -> prof (own - NEAR 1 per layer) and E4 (height() over the ring 11-20 px) for G9 (the E4-aligned profile at o = -1..+2).
Both read TR2 (i) through tr2.load_letters('i'), TR2_i.npz's l4 (sel = isfinite(l4)) and cg5.Pack(PACK, 0, 'train'). DISCLOSED adapters for another cell (none for 'filed'):
  tr2.load_letters -> cells.load(CELL) (cells.py's table: tr2's selection on the cell's TRAIN half); tr2.OUT -> a folder holding that table's l4 as TR2_i.npz;
  cg5.Pack(PACK, 0, 'train') -> cg5.Pack(PACK, fold, 'train'); fold 1 only: tr2.no_h1 -> no-op ((237) 3 orders fold 1's targets from its own train halves).
Modes: filed = TR2 (i) exactly as filed (no adapter) -> must equal BASICS.json 340d2d71 'real' and DEPTH.json 9d1731fe 'real' BITWISE;
       cell CELL [SCROLLS] = the cell's table (default 0139 + 0814, as TR2 (i); 'all' adds 00P2). No reader, no score.
"""
import os, sys, json, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
LB = 'LABS/'; HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'
sys.path[:0] = [f'{LB}/depth', f'{LB}/basics', HERE]
import basics as BS          # sets the tr2 / tratio paths
import depth as DP           # imports basics, labelcheck (no main runs)
import tr2 as T2
import numpy as np
PIN = {f'{LB}/basics/basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', f'{LB}/depth/depth.py': '3a8b3d00f95fc7d171421f41ea118582', f'{LB}/labelcheck/labelcheck.py': '22469415f86b980457ccb6a7e1a5ad2c',
       f'{LB}/tratio2/tr2.py': '560c8351fdc9f525d8402448fa4b5a01', f'{LB}/tratio2/out/TR2_LETTERS_i.npz': '0c3bb45b9a317c8c8e0ad7e9ba2e49df',
       f'{LB}/basics/out/BASICS.json': '340d2d715d2ad6365c7a966cea972f45', f'{LB}/depth/out/DEPTH.json': '9d1731fe98777b3928249e9ae90ab115'}
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    for f, m in PIN.items(): BS.md5f(f) == m or stop(f'{f} is not {m}')
    BS.md5f(BS.__file__) == PIN[f'{LB}/basics/basics.py'] and BS.md5f(DP.__file__) == PIN[f'{LB}/depth/depth.py'] or stop('imported module is not the pinned file')
def ser(x): return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else str(v))))
def canon(x): return json.dumps(x, sort_keys=True)
def run_real():
    t0 = time.time(); Lb, db = BS.real(); t1 = time.time(); Ld, dd = DP.real(); print(f'basics.real {len(Lb)} letters (drops {db}) {t1 - t0:.0f} s; depth.real {len(Ld)} letters (drops {dd}) {time.time() - t1:.0f} s; peak RSS {DP.rss():.1f} GB', flush=True)
    return dict(basics=ser(Lb), basics_drop=db, depth=ser(Ld), depth_drop=dd)
def adapt(cell, scrolls):
    import cells as CE
    fold = int(cell[0]); z, K = CE.load(cell, scrolls); d = f'{OUT}/tr2view_{cell}{CE.SUF}_{"_".join(s[-4:] for s in scrolls)}'; os.makedirs(d, exist_ok=True); np.savez(f'{d}/TR2_i.npz', l4=z['l4'])
    T2.load_letters = lambda which, md5=None: (which == 'i' or stop('adapter: unexpected load_letters call')) and (z, K); T2.OUT = d
    _P = T2.cg5.Pack
    def Pk(p, f, part='train', **k): f == 0 and part == 'train' or stop('adapter: unexpected Pack call'); return _P(p, fold, part, **k)
    T2.cg5.Pack = Pk
    if fold == 1: T2.no_h1 = lambda names: (len(set(names)), 0)
    return dict(cells_npz=BS.md5f(f'{OUT}/CELL_{cell}{CE.SUF}.npz'), v2in=CE.V2IN, letters=len(K), l4_finite=int(np.isfinite(z['l4']).sum()))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15'); pins(); me = BS.md5f(os.path.abspath(__file__)); mode = sys.argv[1]
    if mode == 'filed':
        R = run_real(); fb = json.load(open(f'{LB}/basics/out/BASICS.json'))['real']; fd = json.load(open(f'{LB}/depth/out/DEPTH.json'))['real']
        eqb, eqd = canon(R['basics']) == canon(fb), canon(R['depth']) == canon(fd)
        print(f'BITWISE vs filed: basics.real == BASICS.json real: {eqb} ({len(R["basics"])} / {len(fb)}); depth.real == DEPTH.json real: {eqd} ({len(R["depth"])} / {len(fd)})', flush=True)
        f = f'{OUT}/T_filed.json'; json.dump(dict(code=me, mode=mode, eq_basics=eqb, eq_depth=eqd, **R), open(f, 'w')); print(f'{f} {BS.md5f(f)}', flush=True); sys.exit(0 if eqb and eqd else 2)
    cell = sys.argv[2]; scrolls = ('PHerc0139', 'PHerc0814', 'PHerc0500P2') if len(sys.argv) > 3 and sys.argv[3] == 'all' else ('PHerc0139', 'PHerc0814'); info = adapt(cell, scrolls); print(f'cell {cell} {scrolls}: {info}', flush=True)
    R = run_real(); import cells as CE; tag = ('all' if len(scrolls) == 3 else 'tr2') + CE.SUF; f = f'{OUT}/T_{cell}_{tag}.json'; json.dump(dict(code=me, mode=mode, cell=cell, scrolls=scrolls, info=info, **R), open(f, 'w')); print(f'{f} {BS.md5f(f)}', flush=True)
