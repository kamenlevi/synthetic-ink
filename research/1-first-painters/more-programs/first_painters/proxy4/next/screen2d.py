"""PLAN_TEACHING_PAINTER.md step 2: the quick screen. Plain 2D reader of width S, from scratch, scored on the 33 selection windows (LIST_ea1.json) ONLY. Loss, optimiser, schedule, crops, augmentation, inference, scorer = a2.py, px.py, run.py; painted crops = main4so.py's Ink and pool_of, unchanged.
All arms: 8 ink + 8 blank crops a step; the blanks are the same in every arm of a seed and come from all training windows of the half.
RP / RP25 / RP6: real ink of all / the first quarter / the first sixteenth of the windows THE PAINTED OUTLINES CAME FROM (INK's item list), so painted and real ink have the same sources | SO: painted ink only | NO: the same, scrambled.

SEEDS (the judge (59) 2): no seed number is used in two cells; every random stream of a run (weights, batches, window order, quarter / sixteenth, painted draws) starts from its own cell and seed number. The painted set and the windows are the same in every seed.
"""
import argparse, io, json, os, pickle, sys, time, types, zipfile; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import numpy as np, a3data as A, stem3, real3, main4so as M
ARMS = dict(RP=100, RP25=25, RP6=6.25, SO=None, NO=None); CELLS, SEEDS, STEPS = ('0B', '1B'), {'0B': (31, 32, 33, 34, 35), '1B': (41, 42, 43, 44, 45)}, 19200
def code(): return {'screen2d.py': A.md5f(os.path.abspath(__file__))} | M.code() | {'real3.py': A.md5f(real3.__file__)}
class Sel(A.Data):
    """the 33 inner windows, read from the Mac's pack (both folds); same interface"""
    def __init__(s, d, J):
        W = {q['win']: q for q in json.load(open(f'{d}/MANIFEST_V5.json'))['windows']}; st = json.load(open(f'{d}/STORES.json'))['stores']; s.d = d; s.names = sorted(J['windows']); s.q = {n: W[n] for n in s.names}; assert all(q['part'] == 'inner' for q in s.q.values()), 'REFUSED: not an inner window'; s.seg = {n: q['comp'] for n, q in s.q.items()}; s.at = {n: st[n] for n in s.names}; tg = {v[0] for v in s.at.values()}
        s.t = {g: np.load(f'{d}/t_{g}.npy', mmap_mode='r') for g in tg}; s.pb = {g: np.load(f'{d}/pap_{g}.npy', mmap_mode='r') for g in tg}; s.sv = {g: np.load(f'{d}/sv_{g}.npy', mmap_mode='r') for g in tg}; s.one = False; s.c = {}
def sources(D, inkd, c, train):
    """windows the painted outlines of a cell came from (column 3 of its item list), in the pack's order"""
    I = np.load(f'{inkd}/ITEMS3_{c}.npz')['items']; w = {D.names[i] for i in I[:, 3]}; assert w <= set(train), 'REFUSED: an outline from outside the training half'; return [n for n in D.names if n in w]
def restrict(pool, W, keep): ok = {i for i, n in enumerate(W) if n in set(keep)}; pool.ink = [[q for q in L if q[0] in ok] for L in pool.ink]; assert all(pool.ink), 'REFUSED: a strength class is empty'; return pool
def real_part(a2, D, TU, src, seed, pct): v = types.SimpleNamespace(names=src, seg=D.seg); return a2.part(a2.order(v, TU, {D.seg[n] for n in src}, seed), pct)
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run']); [p.add_argument(q) for q in ('pack', 'split', 'sel', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); a = p.parse_args(); cg5, px, a2, run = A.frozen()
    assert a.dry or a.steps == STEPS and a.limit is None, 'REFUSED: not the filed length'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; J = json.load(open(a.sel)) if a.dry else real3.sel(a.sel); SP = json.load(open(a.split)); assert a.dry or A.md5f(a.split) == J['split_md5'], 'REFUSED: another split'
    import torch; torch.set_num_threads(2); stem3.full_precision(); os.makedirs(a.out, exist_ok=True); E = Sel(a.pack, J); assert a.dry or all(E.seg[w] == q['comp'] for w, q in J['windows'].items()); cm = sorted(set(E.seg.values())); TE = A.units(px, E, E.names, f'{a.out}/units_sel.pkl'); last = ink = None
    for q in a.todo.split(','):
        arm, c, s = q.split(':'); s = int(s); assert arm in ARMS and c in A.CELLS and (a.dry or c in CELLS and s in SEEDS[c]), f'REFUSED: {q}'; nm = f'T2D__{arm}__{c}__s{s}'; fp = f'{a.out}/{nm}.zip'
        if os.path.exists(fp): print('done already', nm); continue
        w, inkd = SP['cells'][c], f'{a.ink}/ink_{c}'; painted = ARMS[arm] is None
        if last != c: D = A.Data(a.pack, int(c[0])); TU = A.units(px, D, D.names, f'{a.out}/units_{c[0]}.pkl'); last, ink = c, None; assert not set(w['train']) & (set(w['test']) | set(E.names)), 'REFUSED: a scored or test window in training'
        src = sources(D, inkd, c, w['train']); W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s); assert set(W) == set(w['train'])
        if painted and ink is None: ink = M.Ink(inkd, c, a.pack, D, A.md5f(a.split), a.dry); assert set(ink.w) | {D.names[i] for i in ink.I[:, 3]} <= set(w['train']), 'REFUSED: a painted crop from outside the training half'
        if painted: ink.n[:] = 0; pool = M.pool_of(a2, px, D, TU, W, arm, M.ts(c, s), ink); used = None
        else: used = real_part(a2, D, TU, src, s, ARMS[arm]); pool = restrict(a2.Pool(D, TU, W), W, used)
        t = time.time(); m, loss = a2.train(pool, 'S', M.ts(c, s), a.steps, a.device); dt = stem3.dtypes(m); t1 = time.time(); px.GROUP.clear(); px.GROUP.update({g: g for g in cm}); R = run.evaluate(a2.Reader(E, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=cm)})), E, TE, {}, a.limit)[0]; assert set(map(str, R['wins'])) <= set(J['windows'])
        meta = dict(reader='T2D', net='S', precision=stem3.precision() | dict(params=dt), arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, split=A.md5f(a.split), sel=A.md5f(a.sel), code=code(), ink=A.md5f(f'{inkd}/INK.json'), source_windows=len(src), real_windows=used and len(used), real_letters=used and int(sum(TU[n]['n'] for n in used if TU[n])), painted_components=int(len(np.unique(ink.I[:, 2]))) if painted else None, painted_uses=ink.n.tolist() if painted else None, train_loss=loss, device=a.device, torch=torch.__version__, sec=[t1 - t, time.time() - t1]); b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(meta), **R)
        torch.save(m.state_dict(), f'{a.out}/{nm}.pt')
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{nm}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'RUN {nm}: train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
if __name__ == '__main__': main()
