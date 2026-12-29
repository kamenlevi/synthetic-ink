"""A3 training + scoring (PROPOSAL_A3.md 770d088d). Prints no score; read3a.py reads the records. Network S, loss, optimiser, schedule, augmentation, inference and scorer are A2's / the proxy's frozen functions (a2.py 6f3058f4, px.py 67bb90da, run.py 22f4e0f5), md5s asserted.

       train3.py speed DATA SPLIT CELL --device cuda                                 ms per step on made-up windows; no score
       train3.py run DATA SPLIT PAINT_DIR OUT_DIR --runs 0A:R:0:1,0A:S:5120:2 --start START_DIR --device cuda
Batch = 8 ink + 8 blank crops, 9,600 steps. R: 8 real ink crops from all ink of the training half. S_d / N_d: the first 4 real crops as in R, the other 4 from the d painted crops (bin .45 / .35 / .20, then crop, then ink px; centred +- 16 px, as real crops). R25: ink only from the first 25 % of the windows (a2.order, >= 3 letters per bin);
blanks of every arm come from the WHOLE half. Seeds, start weights, blanks, their order, the first 4 ink crops and all augmentation are the same in every arm of a seed (R25: same random numbers, smaller letter list).
One record per run, written by rename; a finished run is skipped, so a stopped job goes on with the next run. Weights are kept beside the records.
A run needs the gates of gate3.py (START_DIR = the kit: go file, verdict, family); --dry and speed take made-up windows only (fake3.py)."""
import sys, os, json, time, zlib, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate3 as G, a3data as A; cg5, px, a2, run = A.frozen()
STEPS, REAL_N, SEEDS, ARMS = 9600, 4, (1, 2, 3), ('R', 'R25', 'S', 'N'); ts = lambda c, s: 1000 * s + zlib.crc32(c.encode()) % 997; QUOTA = {d: [int(round(m * d)) for m in A.MIX] for d in A.DOSES}
def code(): H = os.path.dirname(os.path.abspath(__file__)); return {n: A.md5f(f'{H}/{n}') for n in ('a3data.py', 'gate3.py', 'items3.py', 'paint3.py', 'train3.py')} | A.PIN | {'unitscore.py': A.US_MD5, 'CFG5.json': A.CFG5_MD5}
class Pool(a2.Pool):
    def __init__(s, D, TU, wins, seed, ink=None, syn=None):
        super().__init__(D, TU, wins); s.seed, s.k, s.syn = seed, 0, syn
        if ink is not None: ok = {i for i, n in enumerate(wins) if n in set(ink)}; s.ink = [[q for q in L if q[0] in ok] for L in s.ink]; assert all(s.ink)
    def batch(s, rng):
        X, Y = super().batch(rng); k = s.k; s.k += 1
        if s.syn is None: return X, Y
        v, l, st, by = s.syn; r = np.random.default_rng([s.seed, 7373, k]); z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
        for j in range(REAL_N, px.BP):
            u = r.random(7); g, o, tl = r.standard_normal(3) * .1; L = by[int(np.searchsorted(px.CMIX, u[0], 'right'))]; i = int(L[int(u[1] * len(L))]); p = np.flatnonzero(l[i] == 1); a = int(p[int(u[2] * len(p))]); y, x = (int(np.clip(c - px.TR // 2 + int(q * 33) - 16, 0, px.CR - px.TR)) for c, q in zip(divmod(a, px.CR), u[3:5]))
            w = (v[i][:, y:y + px.TR, x:x + px.TR].astype(np.float32) - st[i][0]) / st[i][1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; b = l[i][y:y + px.TR, x:x + px.TR]; q = int(u[5] * 4); w = np.rot90(w, q, axes=(1, 2)); b = np.rot90(b, q); X[j] = w[..., ::-1] if u[6] < .5 else w; Y[j] = b[..., ::-1] if u[6] < .5 else b
        return X, Y
def painted(pdir, data, c, arm, dose, D, SPm, dry):
    """(volumes, labels, host window stats, indices per bin) of the first `dose` items, after checking what was painted"""
    J = json.load(open(f'{pdir}/PAINT_{c}.json')); assert J['split_md5'] == SPm and J['dose'] >= dose and (dry or not J['dry']), 'painted for another split, too few, or a smoke set'; assert A.md5f(f'{data}/ITEMS3_{c}.npz') == J['items_md5']; assert A.md5f(f'{pdir}/{arm}_{c}.npy') == J['files'][arm] and A.md5f(f'{pdir}/LAB_{c}.npy') == J['files']['LAB'], 'painted crops changed'
    z = np.load(f'{data}/ITEMS3_{c}.npz')['items']; I = z[z[:, 1] < np.array(QUOTA[J['dose']])[z[:, 0]]][:J['n']]; ok = I[:, 1] < np.array(QUOTA[dose])[I[:, 0]]; nm = cgn(data, int(c[0])); st = px.norm_stats(D, [nm[h] for h in I[:, 6]]); return (np.load(f'{pdir}/{arm}_{c}.npy', mmap_mode='r'), np.load(f'{pdir}/LAB_{c}.npy'), st, [np.flatnonzero(ok & (I[:, 0] == b)) for b in range(3)]), J
def cgn(d, f): return [q['win'] for q in json.load(open(f'{d}/MANIFEST_V5.json'))['windows'] if q['fold'] == f and q['part'] == 'train']                 # window order of cg5.Pack
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['prep', 'speed', 'run']); p.add_argument('data'); p.add_argument('split'); p.add_argument('x'); p.add_argument('out', nargs='?'); p.add_argument('--runs'); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--start'); p.add_argument('--dry', action='store_true'); p.add_argument('--steps', type=int, default=STEPS); p.add_argument('--limit', type=int); a = p.parse_args()
    import torch
    torch.set_num_threads(4); SP = json.load(open(a.split)); SPm = A.md5f(a.split); assert a.dry or (a.steps == STEPS and a.limit is None)
    if a.cmd == 'prep':
        f = int(a.x); D = A.Data(a.data, f); TU = A.units(px, D, D.names, f'{a.data}/units3_f{f}.pkl')
        for c, q in SP['cells'].items():
            if q['fold'] == f: n = sum(np.bincount((TU[w]['tmed'] >= px.CUTS[0]).astype(int) + (TU[w]['tmed'] >= px.CUTS[1]), minlength=3) for w in q['train'] if TU[w]); assert list(map(int, n)) == list(q['letters_train'].values()), f'{c}: letters differ from the Mac: {n}'
        print('letters equal to the split file'); return
    if a.cmd == 'speed' or a.dry: G.only_fake(a.data)
    if a.cmd == 'speed':                                                                        # 200 steps on made-up windows, weights thrown away, nothing scored
        c = a.x; q = SP['cells'][c]; D = A.Data(a.data, q['fold']); TU = A.units(px, D, D.names, f"{a.data}/units3_f{q['fold']}.pkl"); pool = Pool(D, TU, q['train'], 0); a2.train(pool, 'S', 0, 20, a.device); t = time.time(); a2.train(pool, 'S', 0, 200, a.device); print(f'SPEED {(time.time() - t) * 5:.1f} ms per step'); return
    V = G.start(a.start, a.dry)
    if not a.dry: G.only_real(a.data, a.split, V)
    assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; todo = [q.split(':') for q in a.runs.split(',')]; todo = [(c, r, int(n), int(s)) for c, r, n, s in todo]; os.makedirs(f'{a.out}/weights', exist_ok=True); last = None
    for c, arm, dose, s in todo:
        assert arm in ARMS and (dose in A.DOSES) == (arm in 'SN') and (arm in 'SN' or dose == 0) and s in SEEDS, (c, arm, dose, s); fp = f'{a.out}/{arm}__{c}__n{dose}__s{s}.npz'
        if os.path.exists(fp): print('done already', os.path.basename(fp)); continue
        q = SP['cells'][c]; f = q['fold']
        if last != f: D = A.Data(a.data, f); TU = A.units(px, D, D.names, f'{a.data}/units3_f{f}.pkl'); last = f
        px.GROUP.clear(); px.GROUP.update({g: g for g in D.seg.values()}); ctr, cte = ({D.seg[w] for w in q[k]} for k in ('train', 'test')); assert not ctr & cte and not set(q['train']) & set(q['test']); P = dict(split=dict(cells={c: dict(test_segs=sorted(cte))}))      # run.evaluate groups windows by px.GROUP[seg]: here seg = surface component
        t = time.time(); W = a2.order(D, TU, ctr, s); assert set(W) == set(q['train']); syn, J = painted(a.x, a.data, c, arm, dose, D, SPm, a.dry) if arm in 'SN' else (None, {}); assert arm not in 'SN' or J['start'] == V['md5'], 'painted under another A3_START.json'; pool = Pool(D, TU, W, ts(c, s), ink=a2.part(W, 25) if arm == 'R25' else None, syn=syn)
        net, loss = a2.train(pool, 'S', ts(c, s), a.steps, a.device); t1 = time.time(); R = a2.score(a2.Reader(D, net, a.device), c, P, D, TU, limit=a.limit); R = dict(R, w_win=np.arange(len(R['wins']))); assert set(map(str, R['wins'])) <= set(q['test'])
        meta = dict(reader='A3', net='S', arm=arm, cell=c, amount=dose, seed=s, start=V['md5'], recipe=V['recipe'], family=V['family'], tags=V['tags'], checks=V['lines'], painter_version=V['painter']['version'], filed=V['test rules'], go=V['go'], code=code(), split=SPm, items=J.get('items_md5'), painter=J.get('slim_of') or J.get('ckpt_md5'), w=J.get('w'), paint={k: J.get(k) for k in ('gpu', 'files', 'mean_grey_ink_minus_null')}, steps=a.steps, train_loss=loss, dry=a.dry, device=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, sec=[t1 - t, time.time() - t1])
        torch.save(net.state_dict(), f'{a.out}/weights/{arm}__{c}__n{dose}__s{s}.pt'); np.savez_compressed(fp + '.tmp.npz', meta=json.dumps(meta), **R); os.replace(fp + '.tmp.npz', fp); print(f'RUN {arm} {c} n{dose} s{s}: train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, memory {px.guard():.1f} GB', flush=True)
if __name__ == '__main__': main()
