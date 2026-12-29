"""
"""
import argparse, glob, io, json, os, sys, time, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S, screen_res as Q, train_res as P; A, stem3, real3 = S.A, S.stem3, S.real3
def complete(have, arms, cells, seeds):
    """the test rules / (60c)(d), for a seed lost for good: only seeds with every arm count, at least 3 in each cell, and both cells keep the same number (the lowest seed numbers), so no one chooses. have = run names -> {cell: seeds}"""
    o = {c: [s for s in seeds[c] if all(f'TRES__{a}__{c}__s{s}' in have for a in arms)] for c in cells}; n = min(map(len, o.values())); assert n >= 3, f"REFUSED: 'not completed', complete seeds {o}"; return {c: tuple(sorted(v)[:n]) for c, v in o.items()}
def gather(root, cells, seeds, dry, arms, wide):
    want = {f'TRES__{a}__{c}__s{s}' for a in arms for c in cells for s in seeds[c]}; R, home = {}, {}
    for f in sorted(glob.glob(f'{root}/*/out/TRES__*.json')):
        n = os.path.basename(f)[:-5]; o = os.path.dirname(f); J = json.load(open(f)); Z = json.load(open(f'{o}/RESULT_TRES.json')); 
        if n not in want and J['seed'] in {31, 32, 33, 34, 35, 41, 42, 43, 44, 45} and J['arm'] in arms and J['cell'] in cells: print('left out, seed not complete or cut to equal numbers:', n); continue
        assert n not in R, f'REFUSED: {n} twice'; assert n == f"TRES__{J['arm']}__{J['cell']}__s{J['seed']}", 'REFUSED: name'; p = f'{o}/weights/{n}.pt'; assert A.md5f(p) == J['weights'] == Z['out_md5'][f'{n}.pt'] and Z['out_md5'][f'{n}.json'] == A.md5f(f), f'REFUSED: {n} differs from its record'; assert J['code'] == Q.code() and J['net'] == P.NETS[J['arm']] and (J['arm'] != 'W' or tuple(J['body']) == wide) and J['dry'] == dry and (dry or J['steps'] == S.STEPS and '4090' in J['device']), f'REFUSED: {n}: other code, body, length or machine'; R[n] = (J, p); home.setdefault((J['cell'], J['seed']), set()).add(o)
    assert set(R) == want, f'REFUSED: {len(R)} of {len(want)} runs'; assert all(len(v) == 1 for v in home.values()), 'REFUSED: a seed split over two machines'; assert len({(J['torch'], J['trainer'], J['split']) for J, _ in R.values()}) == 1, 'REFUSED: pods differ'; return R
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'sel', 'root', 'out', 'arms', 'wide')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry'); p.add_argument('--incomplete', action='store_true'); a = p.parse_args(); Q.WIDE = wide = tuple(map(int, a.wide.split(','))); assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; import torch; torch.set_num_threads(2); cg5, px, a2, run = A.frozen(); Q.add(px, a2); stem3.full_precision(); cells, seeds = (S.CELLS, S.SEEDS) if not a.dry else ((a.dry.split(':')[0],), {a.dry.split(':')[0]: (int(a.dry.split(':')[1]),)}); seeds = complete({os.path.basename(f)[:-5] for f in glob.glob(f'{a.root}/*/out/TRES__*.json')}, a.arms.split(','), cells, seeds) if a.incomplete else seeds; print('seeds', seeds); R = gather(a.root, cells, seeds, bool(a.dry), a.arms.split(','), wide); J = json.load(open(a.sel)) if a.dry else real3.sel(a.sel); assert a.dry or all(r['split'] == J['split_md5'] for r, _ in R.values()), 'REFUSED: another split'
    os.makedirs(a.out, exist_ok=True); E = S.Sel(a.pack, J); assert a.dry or all(E.seg[w] == q['comp'] for w, q in J['windows'].items()); cm = sorted(set(E.seg.values())); TE = A.units(px, E, E.names, f'{a.out}/units_sel.pkl')
    for n, (r, f) in R.items():
        fp = f'{a.out}/{n}.zip'
        if os.path.exists(fp): print('done already', n); continue
        t = time.time(); m = px.build_net(a2.NETS[r['net']]); m.load_state_dict(torch.load(f, map_location='cpu')); m = m.to(a.device).eval(); px.GROUP.clear(); px.GROUP.update({g: g for g in cm}); c = r['cell']; X = run.evaluate(a2.Reader(E, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=cm)})), E, TE, {}, None)[0]; assert set(map(str, X['wins'])) <= set(J['windows'])
        meta = {k: v for k, v in r.items() if k != 'sec_train'} | dict(sel=A.md5f(a.sel), scored_on=a.device, scorer=A.md5f(os.path.abspath(__file__)), sec=[r['sec_train'], time.time() - t]); b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(meta), **X)
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{n}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'SCORED {n}: {time.time() - t:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
if __name__ == '__main__': main()
