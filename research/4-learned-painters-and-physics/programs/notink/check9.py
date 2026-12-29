"""check of the stored packs with code of its own (doesn't import spoil.py): labels, ink against the windows' own scans, pairs, px without CT, letter place, damage as a cue"""
import sys, json, numpy as np, hashlib; sys.path.insert(0, 'LABS/argusft/code'); import ftbatch as B; from scipy import ndimage as nd
d, k = sys.argv[1:3]; A, Q = B.sources('A'), B.sources('B'); W = {w.name: w for w in (A['K'] + A['N'] + Q['N'] if k == 'a' else A['P'])}; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); J = json.load(open(f'{d}/INFO.json')); T = json.load(open(f'{d}/CROPS.json')); X = {q: np.load(f'{d}/{q}.npy', mmap_mode='r') for q in ('v', 'b', 'v_bare', 'b_bare')}; n = J['pairs']
print(d.split('/')[-1], 'md5s fit', all(md(f'{d}/{q}.npy') == m for q, m in J['md5'].items()), {q: x.shape for q, x in X.items()}); bad = dict(ink_in_bare=0, ink_from_bare=0, bare_from_ink=0, values=0, zero=0, changed_ink=0, bad_ink_grey=0); far = np.zeros((256, 256)); same = 0; ch = [[], []]; few = 0; un = []
for j in range(n):
    for u, e in (('', 'L'), ('_bare', 'B')):
        v, b = np.asarray(X['v' + u][j]), np.asarray(X['b' + u][j]); w, r, c = T[e][j][:3]; w = W[w]; x, y = np.asarray(w.x[:, r:r + 256, c:c + 256]), w.ys[r:r + 256, c:c + 256]; z = ' '.join(T[e][j][3:]); moves = 'bend' in z or 'slide' in z
        bad['values'] += int(~np.isin(b, (0, 1, 255)).all()); h = (v == 0).all(0); bad['zero'] += int((h & (b != 255)).sum())
        if e == 'B': bad['ink_in_bare'] += int((b == 1).sum())
        else: far += b == 1; few += (b == 1).sum() < 300
        if not moves: bad['ink_from_bare'] += int(((b == 1) & (y != 1)).sum()); bad['bare_from_ink'] += int(((b == 0) & (y != 0)).sum())
        if e == 'L' and 'over ink' not in z and 'no CT' not in z and 'dark' not in z: m = (b == 1) & (y == 1); bad['changed_ink'] += int((v[:, m] != x[:, m]).any(0).sum())
        ch[e == 'B'].append(float((np.abs(v.astype(int) - x).max(0) > 3).mean())); un.append((b == 255).mean())
    same += [q.split()[0] for q in T['L'][j][3:]] == [q.split()[0] for q in T['B'][j][3:]]
print('faults (all must be 0):', bad, '| crops with under 300 ink px:', few); print('pairs with the same kinds:', same, 'of', n, '| px changed, middle: letter crops %.2f, bare crops %.2f' % tuple(np.median(q) for q in ch), '| unknown px, mean %.2f' % np.mean(un)); far /= n; print('share of crops with ink, corners / middle of the crop: %.2f / %.2f' % (np.mean([far[:32, :32].mean(), far[-32:, -32:].mean(), far[:32, -32:].mean(), far[-32:, :32].mean()]), far[96:160, 96:160].mean())); print('windows used', len(set(t[0] for e in T for t in T[e])), 'of', len(W))
