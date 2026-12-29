"""madecheck.py FOLDER (lab inkspec): lab endless's made139-form food (v, b, v_bare, b_bare, WHAT.npz, INFO.json), every crop, no reader; then up to 300 letters through foodcheck.py. The papyrus before comes from the raw windows (BANK_0139's store).
CONTROL: the withdrawn made139 must show oversized patches in 468 of 600 crops (lab endless 14:55:32)."""
import sys, os, json; d = sys.argv[1].rstrip('/'); H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_); import numpy as np, cv2, foodcheck as F; from foodfolder import md5f, sdist; import labelscan as LS
L = lambda k: np.load(f'{d}/{k}.npy', mmap_mode='r'); v, b, t, tb = (L(k) for k in ('v', 'b', 'v_bare', 'b_bare')); z = np.load(f'{d}/WHAT.npz'); I = json.load(open(f'{d}/INFO.json')); n = len(v); bad = []; drop = np.zeros(n, bool)
B = np.load('LABS/endless/BANK_0139.npz'); V = np.load(str(B['store'][0]), mmap_mode='r'); st = {str(w): int(r) for w, r in zip(B['wins'].astype(str), B['srow'])}; big = np.load(f'{os.path.dirname(H_)}/MARK_0139.npy') > 60000
print(f'{os.path.basename(d)}: {n} crops, ink px {int(sum((np.asarray(q) == 1).sum() for q in b))}, donors {len(set(z["don"][z["don"] >= 0]))} cuts', flush=True)
c = dict.fromkeys(('no ink label', 'letter and twin differ where neither is labelled', 'twin not called bare under the ink', 'twin has ink', 'papyrus changed against the scan outside the outlines', 'ink label on missing papyrus', 'the same crop twice', 'ink from a patch over 60,000 px', 'spot of the twin where the label map was not read'), 0); cov = {}; un = al = 0; seen = set(); hs = [[] for _ in range(6)]; r = np.random.default_rng(911400); pick = set(r.permutation(n)[:min(n, 300)].tolist())
def hit(k, i): c[k] += 1; drop[i] = True
for i in range(n):
    x, a, y, q = (np.asarray(e[i]) for e in (v, t, b, tb)); w = str(z['win'][i]); y0, x0 = (int(e) for e in z['yx'][i]); g = np.asarray(V[st[w], :, y0:y0 + 256, x0:x0 + 256]); m = y == 1; o = cv2.dilate(((q == 0) | m).astype(np.uint8), np.ones((31, 31), np.uint8)) == 0; k = x.tobytes()
    if not m.any(): hit('no ink label', i); continue
    if (x[:, o] != a[:, o]).any(): hit('letter and twin differ where neither is labelled', i)
    if (q[m] != 0).mean() > .02: hit('twin not called bare under the ink', i)
    if (q == 1).any(): hit('twin has ink', i)
    if g.shape != x.shape or (a[:, o] != g[:, o]).any(): hit('papyrus changed against the scan outside the outlines', i)
    if (y[(x == 0).all(0)] == 1).any(): hit('ink label on missing papyrus', i)
    if hash(k) in seen: hit('the same crop twice', i)
    seen.add(hash(k)); u = z['don'][i]
    if big[u[u >= 0]].any(): hit('ink from a patch over 60,000 px', i)
    cov.setdefault(w, LS.mask(w)); e = (q == 0) & ~cov[w][y0:y0 + 256, x0:x0 + 256]; un += int(e.sum()); al += int((q == 0).sum())
    if e.sum() > 50: hit('spot of the twin where the label map was not read', i)
    if i in pick and len(hs[0]) < 300 and g.shape == x.shape:
        nl, lab, s, cen = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)), connectivity=8); j = 1 + int(s[1:, 4].argmax()); cy, cx = (int(np.clip(round(e) - 64, 0, 128)) for e in cen[j][::-1]); e = (slice(None), slice(cy, cy + 128), slice(cx, cx + 128)); [h.append(p) for h, p in zip(hs, (g[e], x[e], a[e], sdist(m)[e[1:]], w, int(u[0])))]
for k, q in c.items(): w = 'ok  ' if q == 0 else 'DROP' if q <= .05 * n else 'FAIL'; bad += [k] if w == 'FAIL' else []; print(f'  {w} {k}: {q}')
for k, q in I['md5'].items():
    if md5f(f'{d}/{k if "." in k else k + ".npy"}') != q: bad.append('md5 ' + k); print('  FAIL md5', k)
u = z['bare'][z['bare'] >= 0]; print(f'  of the twins\' px called bare {un / max(al, 1):.1%} lie on spots nobody read; the bare pieces come from windows unread by {np.mean([1 - LS.mask(str(B["wins"][j])).mean() for j in range(22) for _ in range(int((u == j).sum()))]):.1%} on average (spot not recorded; mended makers may avoid them)', flush=True); print('  md5s compared:', len(I['md5']), flush=True); b2, why = F.check(*(np.array(h) for h in hs[:4]), hs[4], None, 300, print); bad += b2
print('RESULT:', 'SOUND' if not bad else 'FAIL: ' + '; '.join(bad), '| crops of the whole-folder part to leave out:', int(drop.sum()), '| of the 300:', sum(bool(w) for w in why)); print('MADE DONE', flush=True)
