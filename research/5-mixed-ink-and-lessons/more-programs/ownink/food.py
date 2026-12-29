"""food.py (lab ownink): made strokes as food, in the form lab copy reads (17:06:36). found.py list, step 'food', or
  food.py SIDES.json SIDE WAY N SEED OUT ROLL     SIDES.json[SIDE] = {bank: [[pack, window], ..], ground: [..]}; pack = a folder in PLACE_G's form (v.npy, b0.npy) or a name of 0139's
OUT/ink and OUT/twin: v.npy uint8 (N, 17, 128, 128) raw grey, closed px 0 in all layers; b.npy uint8 (N, 128, 128): 1 ink, 0 bare shown, 255 unknown (seams, a ring of 12 px beyond them, everything no map calls bare); home.npy int (N,) the bank's stroke most of the ink comes from; INFO.json. Row i of twin = row i of ink with bare papyrus.
REFUSED: two crops alike, a crop with less than 150 px of ink in its inner 96 px, a ground place used more than three times (the test rules, 320), a pack of PHerc 0211 without YES_0211 in the environment (the judge's line as text)."""
import os, sys, json, time, hashlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import own as O; from own import T, Z, W, inner, edt
md5 = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest()
CODE = {f: md5(f'{O.H}/{f}') for f in ('own.py', 'maker.py', 'quilt.py', 'food.py')}          # at the start, before anybody edits
def write(sides, side, way, n, seed, out, roll):
    import maker as M; t = time.time(); J_ = json.load(open(sides))[side]; assert not any('0211' in x.replace(O.H, '') for x in [roll, sides] + [str(q[0]) + (open(f'{q[0]}/INFO.json').read() if os.path.isfile(f'{q[0]}/INFO.json') else '') for q in J_['bank'] + J_['ground']]) or os.environ.get('YES_0211'), 'REFUSED: 0211 without the judge\'s line'; S = M.Side(dict(json.load(open(sides))[side], largest=10 ** 9), 10 ** 6, seed)
    for k in ('ink', 'twin'): os.makedirs(f'{out}/{k}')
    F = {k: [np.lib.format.open_memmap(f'{out}/{k}/{a}.npy', 'w+', np.uint8, s) for a, s in (('v', (n, Z, T, T)), ('b', (n, T, T)))] for k in ('ink', 'twin')}; H = np.zeros(n, np.int32); own = np.zeros((len(S.bank), W, W), np.int32) - 1; seen = set(); at = []; lost = dict(alike=0, little=0, place=0); j = 0; i = 0
    for q, p in enumerate(S.P): own[S.bank.index(p.w)][p.at[:, 0], p.at[:, 1]] = q
    while j < n:
        q = M.make(S, way, i, seed); i += 1; m = hashlib.md5(q['ink'].tobytes()).digest(); g = q['rec'][1:4]
        if m in seen: lost['alike'] += 1; continue
        if (inner(q['lab']) == 1).sum() < 150: lost['little'] += 1; continue
        if sum(a == g[0] and abs(b - g[1]) < 48 and abs(c - g[2]) < 48 for a, b, c in at) >= 3: lost['place'] += 1; assert lost['place'] < 20 * n, 'no ground left'; continue
        seen.add(m); at.append(g); ring = (q['a'] < 1) & (edt(q['a'] <= 0) <= 12)
        for k, l in (('ink', q['lab']), ('twin', q['labt'])): v = q[k]; l = l.copy(); l[ring] = 255; l[(v == 0).all(0)] = 255; F[k][0][j] = v; F[k][1][j] = l
        u = own.reshape(-1)[q['src'][q['K']]]; u = u[u >= 0]; H[j] = np.bincount(u).argmax() if len(u) else -1; j += 1
    for k in F: [a.flush() for a in F[k]]; np.save(f'{out}/{k}/home.npy', H)
    c = np.bincount(H[H >= 0], minlength=len(S.P)); I = dict(what='made strokes of the roll\'s own ink (lab ownink)', roll=roll, way=way, n=n, seed=seed, strokes=len(S.P), stroke_cm2=round(float(S.n.sum()) * 9.362e-4 ** 2, 3), strokes_laid=[int(c.min()), int(np.median(c)), int(c.max())], left_out=lost, px={k: [int((np.asarray(F[k][1])[:, 16:-16, 16:-16] == v).sum()) for v in (0, 1, 255)] for k in F}, code=CODE, sides=md5(sides), md5={f'{k}/{f}': md5(f'{out}/{k}/{f}') for k in F for f in ('v.npy', 'b.npy', 'home.npy')}); json.dump(I, open(f'{out}/INFO.json', 'w'), indent=1); print('FOOD', I, f'{(time.time() - t) / n * 1e3:.0f} ms a pair')
if __name__ == '__main__': a = sys.argv; write(a[1], a[2], a[3], int(a[4]), int(a[5]), a[6], a[7])
