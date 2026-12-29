"""lab inkspec foodfolder.py: foodcheck.py for a folder in Atra v11's form (lab ink0211 13:36:36): x.npy uint8 (n, 17, 256, 256), y.npy (0 bare, 1 ink, 255 unknown), pair.npy (row of the bare twin or -1), src.npy, INFO.json.

       foodfolder.py test
GROUND: the bare crops the letters were laid on (same form); found by letters.npy's column 1 if it is there, else by src. Without it the untouched papyrus is unknown and the slow table falls away.
WHOLE FOLDER, every crop: twin = letter outside label and unknown rim, twin called bare where the letter is ink, no label on missing papyrus, nothing twice, md5s as in INFO. Then up to 300 letters, each in a 128 px window round its middle, through foodcheck.py."""
import sys, os; HRE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HRE); AR = [a for a in sys.argv[1:] if a != 'p4']
import foodcheck as F, numpy as np, json, hashlib, cv2
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f: [h.update(b) for b in iter(lambda: f.read(1 << 22), b'')]
    return h.hexdigest()
def sdist(m): d = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 5); return np.where(m, .5 - d(m), d(~m) - .5).astype(np.float32)
def folder(d, gd=None, say=print, md=True, N=300):
    L = lambda k, p=d: np.load(f'{p}/{k}.npy', mmap_mode='r', allow_pickle=False); X, Y, P = L('x'), L('y'), np.array(L('pair')); n = len(X); bad = []; drop = np.zeros(n, bool); I = json.load(open(f'{d}/INFO.json')) if os.path.exists(f'{d}/INFO.json') else {}
    if X.dtype != np.uint8 or X.shape[1:] != (17, 256, 256) or Y.shape != (n, 256, 256) or len(P) != n: say(f'  FAIL form: x {X.shape} {X.dtype}, y {Y.shape}, pair {P.shape}'); return ['form'], drop
    J = [i for i in range(n) if P[i] >= 0]; tw = {int(P[i]) for i in J}; c = dict.fromkeys(('letter without ink label', 'twin wrong: row, or letter used as twin', 'twin differs outside label and rim', 'twin not called bare under the ink', 'labels differ elsewhere', 'ink label on missing papyrus', 'missing px not marked unknown', 'letter equals its twin'), 0); seen = {}; hit = lambda k, *r: (c.__setitem__(k, c[k] + 1), [drop.__setitem__(q, True) for q in r])
    twice = 0; area = []; lack = known = 0; E3 = np.ones((3, 3), np.uint8)
    for i in range(n):
        x = np.asarray(X[i]); y = np.asarray(Y[i]); miss = (x == 0).all(0); h = hashlib.md5(x.tobytes()).hexdigest(); (hit_ := h in seen); twice += hit_; drop[i] |= hit_; seen[h] = i
        if (y[miss] == 1).any(): hit('ink label on missing papyrus', i)
        if (y[miss] != 255).any(): hit('missing px not marked unknown', i)
        z3 = np.zeros(miss.shape, bool)
        for l in range(17): q3 = ((x[l] == 0) & ~miss).astype(np.uint8); z3 |= cv2.dilate(cv2.erode(q3, E3), E3) > 0
        lack += int((z3 & (y != 255)).sum()); known += int((y != 255).sum())
        if P[i] < 0: continue
        j = int(P[i]); m = y == 1; area.append(int(m.sum()))
        if not m.any(): hit('letter without ink label', i)
        if not 0 <= j < n or j == i or P[j] >= 0: hit('twin wrong: row, or letter used as twin', i); continue
        a, b = np.asarray(X[j]), np.asarray(Y[j]); o = y == 0
        if (x[:, o] != a[:, o]).any(): hit('twin differs outside label and rim', i, j)
        if (b[m] != 0).mean() > .02: hit('twin not called bare under the ink', i, j)
        if (b[~m] != y[~m]).any(): hit('labels differ elsewhere', i, j)
        if np.array_equal(x, a): hit('letter equals its twin', i, j)
    alone = n - len(J) - len(tw); say(f'{os.path.basename(d.rstrip("/"))}: {n} crops, {len(J)} letters crops with {len(tw)} twins, {alone} crops without a pair; ink per crop median {int(np.median(area)) if area else 0} px'); say(f'  {"ok  " if not twice else "DROP"} the same crop twice: {twice}')
    for k, v in c.items(): w = 'ok  ' if v == 0 else 'DROP' if v <= .05 * max(len(J), 1) else 'FAIL'; (bad.append(k) if w == 'FAIL' else None); say(f'  {w} {k}: {v}')
    w = 'FAIL' if lack > .01 * max(known, 1) else 'ok  '; (bad.append('labels on papyrus that lacks a layer') if w == 'FAIL' else None); say(f'  {w} labels 0 or 1 where some layers are missing (patches of 3 x 3 px): {lack / max(known, 1):.2%} of them, limit 1 %')
    if md:
        for k in ('x', 'y'): v = I.get(f'{k}_md5'); w = 'ok  ' if v and v == md5f(f'{d}/{k}.npy') else 'FAIL'; (bad.append(f'{k} md5') if w == 'FAIL' else None); say(f'  {w} {k}.npy md5 as in INFO.json')
    if n > 1500: say('  note more than the 1,500 crops asked for')
    if not gd or not J: say('  no ground folder or no letters: slow table left out'); return bad, drop
    G = L('x', gd); lt = np.array(L('letters')) if os.path.exists(f'{d}/letters.npy') else None; s = [str(v) for v in np.array(L('src')).reshape(n, -1).tolist()]; gs = {str(v): r for r, v in enumerate(np.array(L('src', gd)).reshape(len(G), -1).tolist())}
    row = {int(a): int(b) for a, b in lt[:, :2]} if lt is not None and I.get('name', '').startswith('lab learned4') else {}; H, K_, B, D, pl, wh = [], [], [], [], [], []; lost = far = 0
    for q, i in enumerate(np.random.default_rng(911400).permutation(J)):
        if len(H) >= N: break
        r = row.get(int(i) // 2, gs.get(s[i]))
        if r is None: lost += 1; continue
        y = np.asarray(Y[i]); m = y == 1; nl, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)), connectivity=8); b_, i_, g_ = np.asarray(X[P[i]]), np.asarray(X[i]), np.asarray(G[r])
        if (b_[:, y == 0] != g_[:, y == 0]).any(): far += 1
        for t in range(1, nl):
            mm = m & (lab == t)
            if mm.sum() < 300: continue
            cy, cx = (int(np.clip(round(v) - 64, 0, 128)) for v in cen[t][::-1]); w = (slice(cy, cy + 128), slice(cx, cx + 128)); sd = sdist(m)[w]; h = g_[(slice(None), *w)]
            if (h.min(0) == 0)[sd <= 6].any(): continue
            H.append(h); K_.append(i_[(slice(None), *w)]); B.append(b_[(slice(None), *w)]); D.append(sd); pl.append(str(r)); wh.append(int(i))
    say(f'  papyrus changed outside the letters against the ground: {far} crops; ground not found: {lost}')
    if far > .05 * max(len(set(wh)), 1): bad.append('papyrus changed outside the letters')
    if len(H) < 10: say('  under 10 usable letters: slow table left out'); return bad + (['ground not found'] if lost else []), drop
    b2, why = F.check(np.array(H), np.array(K_), np.array(B), np.array(D), pl, None, N, say); [drop.__setitem__(wh[t], True) or drop.__setitem__(int(P[wh[t]]), True) for t, w in enumerate(why) if w]; return bad + b2, drop
def test():
    import tempfile, shutil; T = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/tmp')); X, B, M, g = F.own0139(); g = [j for j in g if ((M['sd'][j] <= 0) & F.Z.BOX).sum() >= 300][:24]; n = len(g); pad = lambda a: np.pad(a, ((0, 0), (64, 64), (64, 64)), 'symmetric'); sp = lambda s: np.pad(s, 64, constant_values=99.); good = True
    os.makedirs(f'{T}/g'); H = np.stack([pad(B[j, 0]) for j in g]); np.save(f'{T}/g/x.npy', H); np.save(f'{T}/g/y.npy', np.zeros((n, 256, 256), np.uint8)); np.save(f'{T}/g/src.npy', np.array([f's{i}' for i in range(n)]))
    def mk(nm, f):
        d = f'{T}/{nm}'; os.makedirs(d); x = np.zeros((2 * n, 17, 256, 256), np.uint8); y = np.zeros((2 * n, 256, 256), np.uint8); p = np.full(2 * n, -1, np.int32)
        for i, j in enumerate(g): s = sdist(M['sd'][j] <= 0); S = sp(s); x[2 * i], x[2 * i + 1] = H[i], H[i]; v = (slice(None), slice(64, 192), slice(64, 192)); x[2 * i][v], x[2 * i + 1][v] = F.put(B[j, 0], X[j], s), F.put(B[j, 0], B[j, 1], s); y[2 * i] = np.where(S <= 0, 1, np.where(S <= 8, 255, 0)); y[2 * i + 1] = np.where(S <= 0, 0, y[2 * i]); p[2 * i] = 2 * i + 1
        f(x, y, p); np.save(f'{d}/x.npy', x); np.save(f'{d}/y.npy', y); np.save(f'{d}/pair.npy', p); np.save(f'{d}/src.npy', np.array([f's{i // 2}' for i in range(2 * n)])); json.dump(dict(name='t', x_md5=md5f(f'{d}/x.npy') if nm != 'md5' else 'x', y_md5=md5f(f'{d}/y.npy')), open(f'{d}/INFO.json', 'w')); o = []; b, dr = folder(d, f'{T}/g', o.append); shutil.rmtree(d); return b, dr, o
    def shift(x, y, p): y[:] = np.roll(y, 9, 2)
    def twinink(x, y, p): y[1::2] = y[::2]
    def leak(x, y, p): x[1::2, :, 5:15, 5:15] += 3
    def ground(x, y, p): x[:, :, 5:15, 5:15] += 3
    def hole(x, y, p): x[:, :, 120:140, 120:140] = 0
    for nm, f, want in (('sound', lambda *a: None, None), ('label_beside', shift, 'twin differs outside'), ('twin_called_ink', twinink, 'not called bare'), ('twin_elsewhere_other', leak, 'twin differs outside'), ('papyrus_changed', ground, 'papyrus changed'), ('hole_under_label', hole, 'missing papyrus'), ('md5', lambda *a: None, 'x md5')):
        b, dr, o = mk(nm, f); ok = not b and not dr.any() if want is None else any(want in q for q in b); good &= ok; print('PASS' if ok else 'FAIL', nm, '->', '; '.join(b)[:220] or 'sound', '| rows left out', int(dr.sum()), flush=True)
        if not ok: print('\n'.join(o))
    shutil.rmtree(T); print('TEST', 'PASS' if good else 'FAIL'); return 0 if good else 1
if __name__ == '__main__':
    if AR[0] == 'test': sys.exit(test())
    d = AR[0].rstrip('/'); out = f'{HRE}/../out/FOOD_{os.path.basename(d)}'; o = []; s = lambda v: (print(v, flush=True), o.append(v)); bad, drop = folder(d, AR[1] if len(AR) > 1 else None, s); s('RESULT: ' + ('FAIL: ' + '; '.join(bad) if bad else 'SOUND') + f' | rows to leave out: {int(drop.sum())} of {len(drop)}'); open(out + '.txt', 'w').write('\n'.join(o) + '\n'); np.save(out + '_DROP.npy', np.flatnonzero(drop)); sys.exit(1 if bad else 0)
