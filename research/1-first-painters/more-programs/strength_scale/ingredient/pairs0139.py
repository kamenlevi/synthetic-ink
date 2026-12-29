"""lab ingredient 0139 control letters and C4 plant spots (PF0_INGREDIENT.md s.4 + s.7 C4). GEOMETRY ONLY: labels and papyrus masks;
no CT value, no reader.
0139 LETTERS: the painter lab's own H1A job, unchanged (away_pairs2.part_of 232827ea: crop rule cg5.Pack(fold 1, 'train').pos seed
  [8101, 1, letter]; away_spots.spots seed [8102, 1, letter], 1500 tries; away_pairs.first; its in-window fallback seed [8103, 1, letter];
  its other-window step seed [8104, 1, letter]) with the scroll PHerc0139 in place of PHerc0814. Kept: target in the own window.
  Windows (0139 windows of SPLIT3 cell 1A 'train') in the order of rng(9301).permutation over their sorted names; the first 8 that
  keep a letter. Letters of those windows, sorted (window, letter), in the order of rng(9302).permutation; the first 120.
  PAIRS33 is NOT opened: part_of gets an empty stand-in (it uses PAIRS33 only for the set SEL).
C4 PLANTS: the first 60 of those letters in that order. For 0139 letter j: an H1A window (PAIRS_P2's 27, sorted) chosen by
  rng([9501, j]).integers; bare spots there for j's outline by away_spots.spots (the same rng, 1500 tries, j's own papyrus share);
  away_pairs.first(spots) = (plant donor, plant spot). No pair -> the next window in the same rng's permutation (at most 27 tries).
"""
import json, os, sys, time, hashlib
N = 'LABS/first_painters/code/proxy4/next'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, N)
import numpy as np, cv2, away_pairs2 as AP2, away_spots as AS, away_pairs as AP
cg5 = AS.cg5; md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
FILED = dict(away_pairs2='232827ea3a53319df60d60395c5be519', pairs='430880904b5ddf7fbf5dec4229f95ae8', split='9a50c243')
def main(pack, split, pairs, out):
    t0 = time.time(); cv2.setNumThreads(1)
    md5(f'{N}/away_pairs2.py') == FILED['away_pairs2'] or sys.exit('away_pairs2 is not the filed one'); md5(pairs) == FILED['pairs'] or sys.exit('PAIRS_P2 is not the filed one')
    md5(split).startswith(FILED['split']) or sys.exit('SPLIT3 is not the filed one')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); stand = os.path.abspath(out)[:-4] + '__p33_standin.npz'
    np.savez(stand, rows=np.zeros((0, 3), int), pair=np.zeros((0, 2, 2), int))
    AP2.SC = 'PHerc0139'; R, O = AP2.part_of((pack, split, stand, ('H1A', 1, 'train', '1A')))
    print(f'part_of (0139, cell 1A train): {len(R)} letters with a pair; counts {dict((k, v.tolist()) for k, v in O.items())}; {time.time() - t0:.0f} s', flush=True)
    R = [r for r in R if r[4] == r[10]]; sp = json.load(open(split)); man = {q['win']: q for q in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}
    W0 = sorted(w for w in sp['cells']['1A']['train'] if man[w]['sample'] == 'PHerc0139'); keep_w = []
    for k in np.random.default_rng(9301).permutation(len(W0)).tolist():
        if any(r[14] == W0[k] for r in R): keep_w.append(W0[k])
        if len(keep_w) == 8: break
    L = sorted((r for r in R if r[14] in keep_w), key=lambda r: (r[14], r[3])); L = [L[k] for k in np.random.default_rng(9302).permutation(len(L))[:120].tolist()]
    comps = sorted({r[13] for r in L}); print(f'0139: {len(W0)} candidate windows; kept {len(keep_w)} windows; {len(L)} letters; {len(comps)} places; strengths {np.bincount([r[2] for r in L], minlength=3).tolist()}', flush=True)
    print('  per window:', {w: sum(r[14] == w for r in L) for w in keep_w}, flush=True)
    if len(comps) < 6: print('TOO FEW places for C3 (< 6): C3 cannot run; no 0814 word until the judge decides', flush=True)
    # C4 plant spots in H1A windows
    Q = np.load(pairs); h1a = sorted({str(w) for s, w in zip(Q['set'], Q['win']) if str(s) == 'H1A'}); P = cg5.Pack(pack, 1, 'train'); PL = []
    for r in L[:60]:
        name, f, b, j, w, y, x, n, dy, dx, tw, ty, tx, comp, wn, twn = r; d = P.pos(np.random.default_rng([8101, 1, j]), comp=j, r=cg5.R_APPLY, mode='own')
        K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or sys.exit('0139 letter differs from part_of'); sd = AS.sdist(K)
        kp = float(np.asarray(P.pap[w][y:y + 160, x:x + 160])[K].mean()); g = np.random.default_rng([9501, j]); z = None
        for k in [int(g.integers(len(h1a)))] + g.permutation(len(h1a)).tolist():
            v = P.names.index(h1a[k]); S = AS.spots(P, v, K, sd, kp, g, 1500); z = AP.first(sd, S) if S else None
            if z: PL.append((j, v, h1a[k], *z[0], *z[1])); break
        z or print(f'  plant for 0139 letter {j}: no bare pair in any H1A window', flush=True)
    print(f'C4: {len(PL)} plants in {len({p[2] for p in PL})} H1A windows', flush=True)
    me = dict(pairs0139=md5(os.path.abspath(__file__)), away_pairs2=md5(f'{N}/away_pairs2.py'), away_spots=md5(f'{N}/away_spots.py'), away_pairs=md5(f'{N}/away_pairs.py'))
    I = np.array([r[1:13] for r in L], int); PI = np.array([(p[0], p[1], p[3], p[4], p[5], p[6]) for p in PL], int)
    np.savez(out, set=np.array(['C0139'] * len(L)), rows=I, comp=np.array([r[13] for r in L]), win=np.array([r[14] for r in L]), twin=np.array([r[15] for r in L]),
             cols=np.array('fold bin letter win y x n_ink donor_y donor_x target_win target_y target_x'.split()), windows=np.array(keep_w),
             plants=PI, plant_cols=np.array('letter h1a_win donor_y donor_x spot_y spot_x'.split()), plant_win=np.array([p[2] for p in PL]),
             split=np.array(md5(split)), pairs=np.array(md5(pairs)), code=np.array(json.dumps(me)))
    os.remove(stand); print(f'saved {out} md5 {md5(out)} | {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': main(*sys.argv[1:5])
