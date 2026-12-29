"""A3 steps 3c (bake-off) and 3d (instrument check), PROPOSAL_A3_v3.md 3 + the judge (35), (35a), (35b). REAL ink only: no painted ink, no painter output, no test half of any cell is scored or loaded for scoring. Every reader is scored on the 33 windows of LIST_ea1.json and nowhere else.

STEP c: nets W and HW, halves 0A, 1A, seeds 21-23 | d: WIDTH S ONLY, halves 0B, 1B, seeds 11-13 | d2: WIDTH L ONLY, halves 0B, 1B, seeds 14-16 (the judge (36)(c)3: 3d's seeds are fixed by width, not by try). ARM R = all real letters of the half, R25 = those of its first quarter of windows; same steps, batch (8 ink + 8 blank), blanks and random numbers.
"""
import argparse, io, json, os, sys, time, zipfile, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, stem3
SEL_MD5 = '7b71be78f9b11ca16395cff34fa4f1ae'; STEPS3 = dict(c=(('0A', '1A'), (21, 22, 23)), d=(('0B', '1B'), (11, 12, 13)), d2=(('0B', '1B'), (14, 15, 16))); ts = lambda c, s: 1000 * s + zlib.crc32(c.encode()) % 997; FILES = ('real3.py', 'stem3.py', 'a3data.py')
def code(): return {f: A.md5f(f'{HERE}/{f}') for f in FILES} | A.PIN | {'unitscore.py': A.US_MD5}
def sel(p):
    assert A.md5f(p) == SEL_MD5, 'REFUSED: another list of the 33 windows'; J = json.load(open(p)); assert len(J['windows']) == 33 and max(J['max_share'].values()) < .01 and {f'cell {c} {h}' for c in A.CELLS for h in ('train', 'test')} | {'V2 windows + blanks', '34 reserve windows', 'TEST A + B'} <= set(J['max_share']), 'REFUSED: overlap'; return J
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['prep', 'run']); p.add_argument('data'); p.add_argument('x', nargs='+'); p.add_argument('--steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); print('precision', stem3.full_precision())
    if a.cmd == 'prep':
        sel(a.x[0])
        for d, f, k in ((a.data, 0, '0'), (a.data, 1, '1'), (f'{a.data}/sel', 0, 's')): D = A.Data(d, f); A.units(px, D, D.names, f'{a.data}/units_{k}.pkl'); print('letters listed,', len(D.names), 'windows', flush=True)
        return
    spf, slf, out, step, todo = a.x; J = sel(slf); SP = json.load(open(spf)); assert A.md5f(spf) == J['split_md5'], 'REFUSED: another split'; cells, seeds = STEPS3[step]; assert a.steps and (a.dry or a.limit is None and a.steps in (9600, 19200)); assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; import torch; torch.set_num_threads(2); os.makedirs(out, exist_ok=True)
    E = A.Data(f'{a.data}/sel', 0); assert set(E.names) == set(J['windows']) and all(E.seg[w] == q['comp'] for w, q in J['windows'].items()), 'REFUSED: the scoring set is not the 33'; TE = A.units(px, E, E.names, f'{a.data}/units_s.pkl'); cm = sorted(set(E.seg.values()))
    for q in todo.split(','):
        net, arm, c, s = q.split(':'); s = int(s); assert net in a2.NETS and arm in ('R', 'R25') and c in cells and s in seeds and (step == 'c' or net[-1] == dict(d='S', d2='L')[step]), f'REFUSED: {q} is not a run of step {step}'; nm = f'{step}__{net}__{arm}__{c}__s{s}'; fp = f'{out}/{nm}.zip'
        if os.path.exists(fp): print('done already', nm); continue
        w = SP['cells'][c]; D = A.Data(a.data, int(c[0])); assert not set(w['train']) & (set(w['test']) | set(E.names)), 'REFUSED: a scored or test window in training'; TU = A.units(px, D, D.names, f'{a.data}/units_{c[0]}.pkl'); ctr = {D.seg[n] for n in w['train']}; W = a2.order(D, TU, ctr, s); assert set(W) == set(w['train']); I = set(a2.part(W, 25)) if arm == 'R25' else None
        pool = a2.Pool(D, TU, W)
        if I is not None: ok = {i for i, n in enumerate(W) if n in I}; pool.ink = [[z for z in L if z[0] in ok] for L in pool.ink]; assert all(pool.ink)
        t = time.time(); m, loss = a2.train(pool, net, ts(c, s), a.steps, a.device); dt = stem3.dtypes(m); print('reader parameters', dt, flush=True); t1 = time.time(); px.GROUP.clear(); px.GROUP.update({g: g for g in cm}); R = run.evaluate(a2.Reader(E, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=cm)})), E, TE, {}, a.limit)[0]; assert set(map(str, R['wins'])) <= set(J['windows'])
        meta = dict(precision=stem3.precision() | dict(params=dt), step=step, net=net, arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, sel=SEL_MD5, split=J['split_md5'], code=code(), train_loss=loss, device=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=[torch.__version__, torch.version.cuda], sec=[t1 - t, time.time() - t1]); b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(meta), **R)
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{nm}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'RUN {nm}: train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
if __name__ == '__main__': main()
