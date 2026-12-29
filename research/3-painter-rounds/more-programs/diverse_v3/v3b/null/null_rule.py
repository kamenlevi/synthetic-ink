"""How often does the filed rule (R1-R3 of pick_v3c, R4 left out: v2 fails NN median by design) reject a candidate that IS v2? Spent v2 draws only (fresh k 0..999, read in (281i), and calibration k 100000..100299); no new draw.
Blocks: k 0..299, 300..599, 600..899 (diverse) + 100000..100299 (V3C v2c2off). Every ordered pair (block i as 'v2', block j as 'candidate') goes through the unchanged dv_grade / dv_table / nd_table. Unpaired, so host noise is larger than in a same-draw comparison: an upper bound for the band rows; the zero-width rows are D / U within a block, as graded."""
import sys, json, os, subprocess, numpy as np
H = 'LABS/diverse_v3/v3b'; PY = sys.executable; side = sys.argv[1]; half = dict(A='P4B', B='P4A')[side]; O = f'{H}/out'
def sh(*a): r = subprocess.run([PY, '-I', '-B', *a], cwd=H, capture_output=True, text=True); r.returncode == 0 or sys.exit(' '.join(a) + '\n' + r.stdout[-800:] + r.stderr[-800:]); return r.stdout
src = sys.argv[2:]; V, C, meta = [], [], None
for f in src: J = json.load(open(f)); V += J['views']; C.append(np.load(f[:-5] + '_canon.npy')); meta = meta or {k: v for k, v in J.items() if k != 'views'}; assert J['dials_file'] == meta['dials_file']
C = np.concatenate(C); ks = np.array([v['k'] for v in V]); T = []
for b, (a, z) in enumerate(((0, 300), (300, 600), (600, 900))):
    t = f'NULL_{side}_b{b}'; q = np.flatnonzero((ks >= a) & (ks < z)); T.append(t)
    if not os.path.exists(f'{O}/GRADE_{t}.json'):
        np.save(f'{H}/null/VIEWS_{t}_canon.npy', C[q]); json.dump({**meta, 'views': [V[i] for i in q], 'k0': a, 'k1': z}, open(f'{H}/null/VIEWS_{t}.json', 'w'))
        sh('dv_grade.py', side, f'null/VIEWS_{t}.json', t, '--variety-md5', 'b3888210ec22b58d461194ad792f9143'); [sh('dv_table.py', 'grade', f'null/VIEWS_{t}.json', f'{t}_{m}', '--arm', m, '--half', half) for m in 'UD']
T.append(f'V3C_{side}_v2c2off'); R = []
for i in T:
    for j in T:
        if i == j: continue
        sh('nd_table.py', half, i, j, f'{H}/null/ND_{j}_vs_{i}.json'); N = json.load(open(f'{H}/null/ND_{j}_vs_{i}.json')); fl = [f for f in N['flags'] if not f.startswith(('DOSE depth o=', 'DOSE core dose', 'DOSE EDGE ')) and not f.startswith(('nn_median', 'near_copy'))]; zw = max(r['zw3'] for r in N['rows'] if r.get('zw3') is not None); cx = [r['w3'] for r in N['rows'] if r['row'].startswith('context share')]
        R.append(dict(v2=i, cand=j, R1=not fl, R2=zw <= 1.05, R3=all(w == 'GREEN' for w in cx), flags=fl, zw=round(zw, 3))); print(side, i, '->', j, 'R1' if not fl else 'r1', 'R2' if zw <= 1.05 else 'r2', round(zw, 3), fl)
print(f'{side}: identical candidate passes R1 {np.mean([r["R1"] for r in R]):.2f}, R2 {np.mean([r["R2"] for r in R]):.2f}, R1-R3 {np.mean([r["R1"] and r["R2"] and r["R3"] for r in R]):.2f} of {len(R)} ordered pairs'); json.dump(R, open(f'{H}/null/NULL_{side}.json', 'w'), indent=1)
