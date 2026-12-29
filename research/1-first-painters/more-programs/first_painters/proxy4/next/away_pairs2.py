"""THE PROOF, STEP 2, letters and spots (the test rules and 4). GEOMETRY ONLY: labels and papyrus masks; no CT value, no reader. 0814 only, m = 8 px.
SETS  SEL = the 33 selection windows | H1A = real letters of cell 1A's training half (read by 1B's readers only) | H1B = the reverse. H letters carry the tag 'A's test letters (A scored them; A's faint hint came from them)'.
DONOR always in the letter's own window. TARGET in the same window if a pair fits (first pair as away_pairs.py: stored order, K + 8 px areas 8 px apart), else the first bare spot in another window of the same surface piece ('comp') and the same set, windows in a seeded order. SEL keeps the pairs of PAIRS33.npz unchanged. Bare spot, crop and letter rules: away_spots.py. Seeds [8101 / 8102 / 8103 / 8104, fold, letter].
"""
import json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away_spots as AS, away_pairs as AP; A, cg5 = AS.A, AS.cg5; SC, TR = 'PHerc0814', 1500
JOBS = (('SEL', 1, 'inner', None), ('SEL', 0, 'inner', None), ('H1A', 1, 'train', '1A'), ('H1B', 1, 'train', '1B'))
def part_of(a):
    """one set (fold, half), in its own process; every letter has its own seeds, so the split over processes changes nothing"""
    pack, split, p33, job = a; cv2.setNumThreads(1); sp = json.load(open(split)); comp = {q['win']: q['comp'] for q in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}; old = np.load(p33); known = {(int(r[0]), int(r[2])): q for r, q in zip(old['rows'], old['pair']) if q[0, 0] >= 0}; R, t0 = [], time.time(); O = {}
    for name, f, part, half in (job,):
        P = cg5.Pack(pack, f, part); ok = [i for i in range(P.N) if half is None or P.names[i] in set(sp['cells'][half]['train'])]; cnt = O.setdefault(name, np.zeros(5, int))
        for b, bn in enumerate(cg5.BINS):
            for j in map(int, P.by[bn]):
                w = int(P.comps[j, 0])
                if w not in ok or P.w[w]['sample'] != SC: continue
                d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); cnt[0] += d is not None
                if d is None: cnt[4] += 1; continue
                K = d['K'].astype(bool); y, x = int(d['y0']), int(d['x0']); sd = AS.sdist(K); kp = float(np.asarray(P.pap[w][y:y + 160, x:x + 160])[K].mean()); z, tw = None, w
                if name == 'SEL' and (f, j) in known: z = [tuple(map(int, q)) for q in known[f, j]]; S = z
                else:
                    S = AS.spots(P, w, K, sd, kp, np.random.default_rng([8102, f, j]), TR); z = AP.first(sd, S) if S and name != 'SEL' else None
                    if z is None and S and name != 'SEL':
                        T, Pp = np.asarray(P.t[w]), np.asarray(P.pap[w]).astype(bool); need = ((sd > 2) & (sd <= 8)) | ((sd >= 16) & (sd <= 34)); g = np.random.default_rng([8103, f, j])
                        for _ in range(6000):
                            q = int(g.integers(0, T.shape[0] - 159)), int(g.integers(0, T.shape[1] - 159)); e = next((s for s in S if s != q and AP.apart(sd, s, q)), None)
                            if e and AS.ok_at(T, Pp, *q, K, sd, need, kp): z = e, q; break
                if not S: cnt[3] += 1; continue
                if z is None:
                    g = np.random.default_rng([8104, f, j])
                    for v in g.permutation([i for i in ok if i != w and comp[P.names[i]] == comp[P.names[w]]]).tolist():
                        q = AS.spots(P, v, K, sd, kp, g, TR, cap=1)
                        if q: z, tw = (S[0], q[0]), int(v); break
                if z is None: cnt[3] += 1; continue
                cnt[1 if tw == w else 2] += 1; R.append((name, f, b, j, w, y, x, int(K.sum()), *z[0], tw, *z[1], comp[P.names[w]], P.names[w], P.names[tw]))
        print(f'{name} fold {f}: {len(R)} letters, {time.time() - t0:.0f} s', flush=True)
    return R, O
def main(pack, split, p33, out):
    import multiprocessing as mp; sp = json.load(open(split)); comp = {q['win']: q['comp'] for q in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}; X = mp.get_context('spawn').Pool(4).map(part_of, [(pack, split, p33, j) for j in JOBS], 1); R = [r for x, _ in X for r in x]; O = {}
    for _, o in X:
        for k, v in o.items(): O[k] = O.get(k, 0) + v
    R = np.array(R, dtype=object); I = R[:, 1:13].astype(int); np.savez(out, set=R[:, 0].astype(str), rows=I, comp=R[:, 13].astype(str), win=R[:, 14].astype(str), twin=R[:, 15].astype(str), cols=np.array('fold bin letter win y x n_ink donor_y donor_x target_win target_y target_x'.split()), pairs33=np.array(A.md5f(p33)), split=np.array(A.md5f(split)), code=np.array(A.md5f(os.path.abspath(__file__))))
    eff = lambda c: 1 / ((np.sqrt(c) / np.sqrt(c).sum()) ** 2).sum(); s_, cp, tw = R[:, 0].astype(str), R[:, 13].astype(str), I[:, 9] != I[:, 3]
    for n, c in O.items(): m = s_ == n; u, k = np.unique(cp[m], return_counts=True); print(f'{n}: {c[0]} letters with a crop; {c[1]} target in the own window, {c[2]} in another window of the piece, {c[3]} out (no bare spot); strengths {np.bincount(I[m, 1], minlength=3).tolist()}; {len(u)} places, {eff(k):.1f} effective, largest {k.max()}')
    for n, q in (('NOW: SEL + H1A (1B on 1A only)', ('SEL', 'H1A')), ('WITH RP 1A: SEL + H1A + H1B', ('SEL', 'H1A', 'H1B'))): m = np.isin(s_, q); u, k = np.unique(cp[m], return_counts=True); print(f'{n}: {m.sum()} letters, {len(u)} places, {eff(k):.1f} effective, largest {k.max()}')
    tr = {h: {comp[w] for w in sp['cells'][h]['train']} for h in ('0B', '1A', '1B')}; print('places shared with training: SEL with 0B / 1A / 1B', [len(set(cp[s_ == 'SEL']) & tr[h]) for h in tr], '| H1A with 1B', len(set(cp[s_ == 'H1A']) & tr['1B']), '| H1B with 1A', len(set(cp[s_ == 'H1B']) & tr['1A']))
if __name__ == '__main__': main(*sys.argv[1:5])
