""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, a3data as A, items3
if __name__ == '__main__':
    pack, split, root, d = sys.argv[1:5]; sp = json.load(open(split)); J = json.load(open(f'{d}/LETTERS.json'))['letters']
    for c in A.CELLS:
        P = items3.cg5.Pack(pack, int(c[0]), 'train'); ok = np.isin(P.names, sp['cells'][c]['train']); fr = np.array([1 - b[::8, ::8].mean() for b in P.bad]) ** 2 * ok; P.pw = fr / fr.sum(); rng = np.random.default_rng([2323, A.CELLS.index(c)]); L = [x for x in J if x['f'].startswith(c + '_')]; M = [np.load(f"{d}/{L[i]['f']}")['M'] for i in rng.permutation(len(L))[:60]]; kept = {}; n = miss = tries = 0
        while miss < 400:
            s = P.blank_for(M[tries % len(M)], rng, 400); tries += 1
            if s and all(max(abs(s[1] - y), abs(s[2] - x)) >= 80 for y, x in kept.get(s[0], [])): kept.setdefault(s[0], []).append((s[1], s[2])); n += 1; miss = 0
            else: miss += 1
        I, _ = items3.load(f'{root}/ink_{c}', c); u = {}
        for r in I: u.setdefault((int(r[6]), int(r[7]) // 80, int(r[8]) // 80), 0); u[int(r[6]), int(r[7]) // 80, int(r[8]) // 80] += 1
        print(f'{c}: training windows {int(ok.sum())}, distinct spots at hand (80 px apart) {n} in {len(kept)} windows | today: {len(I)} items on {len(u)} cells of 80 px, the busiest used {max(u.values())} times | letters {len(L)}', flush=True)
