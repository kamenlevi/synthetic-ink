"""millcheck.py FOLDER (lab inkspec): lab million's form (v, b, v_bare, b_bare, RECIPES.json with ground corners; ground taught as bare), every row against the raw new213 windows; no reader."""
import sys, os, json; d = sys.argv[1].rstrip('/'); H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_); import numpy as np, cv2, labelscan as LS; from foodfolder import md5f
v, b, t, tb = (np.load(f'{d}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare', 'b_bare')); R = json.load(open(f'{d}/RECIPES.json')); I = json.load(open(f'{d}/INFO.json')); P = 'DISK/Prizes/atra9/new213'; V, L = np.load(f'{P}/v.npy', mmap_mode='r'), np.load(f'{P}/b0.npy', mmap_mode='r'); row = {q['name']: i for i, q in enumerate(json.load(open(f'{P}/names.json')))}
c = dict.fromkeys(('row number wrong', 'no ink label', 'papyrus called bare beside the letters is not the scan', 'twin has ink', 'twin untouched: no bare pieces laid', 'the same crop twice', 'bare label on spots nobody read (over 50 px)', 'bare label on ink of the public map (over 50 px)', 'ink label on missing papyrus', 'ink or ground from a patch over 60,000 px'), 0); drop = set(); seen = set(); cov = {}; big = {}; al = un = 0; E = lambda k: np.ones((k, k), np.uint8)
def hit(k, i): c[k] += 1; drop.add(i)
def patches(w):
    if w not in big: n, l, s, _ = cv2.connectedComponentsWithStats((np.asarray(L[row[w]]) == 1).astype(np.uint8), connectivity=8); big[w] = np.isin(l, [j for j in range(1, n) if s[j, 4] > 60000])
    return big[w]
for i, r in enumerate(R):
    if r['row'] != i: hit('row number wrong', i)
    x, y, a, q = (np.asarray(e[i]) for e in (v, b, t, tb)); m = y == 1; k = hash(x.tobytes()); (hit('the same crop twice', i) if k in seen else None); seen.add(k)
    if not m.any(): hit('no ink label', i); continue
    if (q == 1).any(): hit('twin has ink', i)
    if (y[(x == 0).all(0)] == 1).any(): hit('ink label on missing papyrus', i)
    near = cv2.dilate(m.astype(np.uint8), E(25)) > 0
    for j, (z, e) in enumerate(((x, y), (a, q))):
        w, y0, x0 = r['ground'][j]; s = (slice(y0, y0 + 256), slice(x0, x0 + 256)); g = np.asarray(V[row[w]][(slice(None), *s)]); cov.setdefault(w, LS.mask(w)); o = (e == 0) & ~near if j == 0 else (e == 0); same = (z == g).all(0)
        if j == 0 and not same[o].all(): hit('papyrus called bare beside the letters is not the scan', i)
        if j == 1 and same.all(): hit('twin untouched: no bare pieces laid', i)
        o = o & same; f = o & ~cov[w][s]; al += int(o.sum()); un += int(f.sum()); (hit('bare label on spots nobody read (over 50 px)', i) if f.sum() > 50 else None); (hit('bare label on ink of the public map (over 50 px)', i) if (o & (np.asarray(L[row[w]][s]) == 1)).sum() > 50 else None)
        if patches(w)[s].sum() > 50: c['ink or ground from a patch over 60,000 px'] += j == 0 or 0; drop.add(i)
    for p in r['pieces']:
        if patches(p[0])[p[1]:p[1] + 8, p[2]:p[2] + 8].any(): hit('ink or ground from a patch over 60,000 px', i); break
print(f'{os.path.basename(d)}: {len(R)} rows with twins, {al} px of untouched ground called bare, {un / max(al, 1):.2%} of them where nobody read')
bad = []
for k, n in c.items(): w = 'ok  ' if n == 0 else 'DROP' if n <= .05 * len(R) else 'FAIL'; bad += [k] if w == 'FAIL' else []; print(f'  {w} {k}: {n}')
for k, q in I['md5'].items(): (bad.append('md5 ' + k), print('  FAIL md5', k)) if md5f(f'{d}/{k}') != q else None
print('  md5s compared:', len(I['md5'])); print('RESULT:', 'SOUND' if not bad else 'FAIL: ' + '; '.join(bad), '| rows that stick out:', len(drop), sorted(drop)[:12]); print('MILL DONE', flush=True)
