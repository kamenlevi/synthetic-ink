"""strips.py read NAME WEIGHTS NET WIDTH | say NAME   (lab inkspec for the lead 18:24:18): what does Lector lose in narrow strips? RULE, written before any number (22 Dec, before 18:31):
The quick check's 51 used places of 0814 and 0343P, its two squares a window. The papyrus is cut into strips WIDTH px wide with 66 px of blank between (0 in all layers, as Lector is told of missing papyrus); it looks 65 px far (lab bigjudge's test), so no strip sees the next. Upright and lying strips by turns, window by window; places of the cuts drawn once from seed 22121836, without looking at the labels. SAME px, cut and uncut: those at least 8 px inside a strip; score = how often a letter px beats a bare px of the window, windows averaged by place; loss = uncut less cut.
Strips of 128 px (about 1.1 mm) are read. As only the nearest edge can reach a px 64 px away, strips of 322 px (2.9 mm) come out of the same reading exactly: the 64 px at each edge from the cut reading, the middle uncut. 64 px (.6 mm) is a reading of its own, if there's time.
THE DECIDING NUMBER is the mean loss at 322 px over the 51 places: over .02 = 'lost', the dressing joins (the lead's line). 128 and 64 are printed beside it and can only say 'narrower pieces lose more'.
BESIDE IT, by distance from the cut (8-16, 16-24, 24-40, 40-64 px): the loss, and FALSE INK: how many bare px pass the level that 1 % of the window's uncut bare px pass, and the mean shift of the answer (log-odds) on bare and on ink.
CONTROLS: (1) the first three squares uncut give the stored answers again; (2) px over 66 px from any blank don't change (checked on one square with one cut); (3) the letters' share is the same in both readings by construction.
AFTER SKEPTIC_4, before any number (18:36): two faults in say() mended; rows for 0-8 px from the cut (outside the score) and the ink px over the same level added; if the 95 % range of the deciding loss holds .02 the word is CAN'T TELL. Under .02 means 'pieces 2.9 mm wide lose little', not 'cuts do no harm': the cuts are straight and clean, torn pieces have ends, corners and frayed rims.
Made-up straight strips, widths are round numbers; nothing of 0211 was opened for them."""
import sys, os, json, time; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; sys.path.insert(0, 'LABS/bigjudge'); import numpy as np, quick as Q
O_ = 'LABS/inkspec/out'; N, GAP = 320, 66; f = lambda n, w: f'{O_}/STRIP_{n}_{w}.npy'
def comb(n, k, W): """window n -> (upright?, place in the pattern for each row or column)"""; g = np.random.default_rng([22121836, n]); return bool(k % 2), (np.arange(1024) + int(g.integers(2 * (128 + GAP)))) % (2 * (W + GAP))
def lay(up, c): return np.broadcast_to(c[None, :] if up else c[:, None], (1024, 1024))
def wins(): return [(n, w) for n, w in enumerate(Q.windows()) if w['scroll'] != '0500P2']
def read(name, weights, net, W):
    W = int(W); Q.md5(weights) == json.load(open(f'{Q.H}/sq/{name}.json'))['weights'] or Q.stop('other weights'); Q.gate(3.2, 1500); R = Q.Reader(net, weights); S = Q.squares(); K = wins(); M = np.load(f'{Q.H}/sq/{name}.npy', mmap_mode='r'); O = np.full((len(K), 2, N, N), np.nan, np.float16); t0 = time.time(); p = f(name, W)[:-4] + '.part.npz'; a = 0
    if os.path.exists(p): z = np.load(p); O, a = z['O'], int(z['a'])
    for k, (n, w) in enumerate(K):
        if k < a: continue
        v = Q.layers(w); up, c = comb(n, k, W); C = lay(up, c % (W + GAP)); u = v * (C < W)[None]
        for j, (y, x) in enumerate(S[w['win']]):
            if k == 0 and j == 0:
                o = Q.sig(R.square(v, None, y, x)); print('control 1, uncut again: largest difference', float(np.nanmax(np.abs(o - M[n, j]))), flush=True); q = v.copy(); q[:, :, x + 200:x + 260] = 0; o2 = Q.sig(R.square(q, None, y, x)); print('control 2, one blank of 60 px: largest change over 66 px away', float(np.nanmax(np.abs(o2 - o)[:, :134])), '| at 8 to 40 px', float(np.nanmax(np.abs(o2 - o)[:, 160:192])), flush=True)
            O[k, j] = Q.sig(R.square(u, None, y, x)).astype(np.float16)
        if k % 10 == 9: np.savez(p[:-4] + '.tmp.npz', O=O, a=k + 1); os.replace(p[:-4] + '.tmp.npz', p); print(f'{time.time() - t0:.0f} s, {k + 1} of {len(K)}', flush=True)
    np.save(f(name, W), O); os.remove(p); print(f'READ {name} {W}: {Q.peak()}', flush=True)
def say(name):
    from scipy.stats import t; h = lambda d: t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5; S = Q.squares(); M = np.load(f'{Q.H}/sq/{name}.npy', mmap_mode='r'); K = wins(); lo = lambda p: np.log(np.clip(p, 1e-3, .999) / np.clip(1 - p, 1e-3, .999)); T = {}; D = ((0, 8), (8, 16), (16, 24), (24, 40), (40, 64))
    for W in (128, 64):
        if not os.path.exists(f(name, W)): continue
        O = np.load(f(name, W))
        for k, (n, w) in enumerate(K):
            q = S[w['win']]; I, B = Q.cut(w, 'ink', q), Q.cut(w, 'bare', q); up, c = comb(n, k, W); L = lay(up, c); L = np.stack([L[y:y + N, x:x + N] for y, x in q]); c1 = L % (W + GAP); d = np.minimum(c1, W - 1 - c1); m0, m1 = (np.stack([Q.smooth(np.where(e < W, a.astype(np.float32), np.nan)) for a, e in zip(m, c1)]) for m in (M[n], O[k])); m0u = np.stack([Q.smooth(a.astype(np.float32)) for a in M[n][:len(q)]]); ok = d >= 8; key = (w['scroll'], w['place']); fin = np.isfinite(m0) & np.isfinite(m1)
            def add(nm, a, b, i, r): T.setdefault(nm, {}).setdefault(key, []).append((Q.auc(a, i, r), Q.auc(b, i, r))) if i.sum() >= 50 and r.sum() >= 1000 else None
            add(f'strips of {W} px', m0, m1, I & ok & fin, B & ok & fin)
            if W == 128: dw = np.minimum(L, 321 - L); mw = np.where((L < 64) | ((L >= 258) & (L < 322)), m1, m0u); g = (dw >= 8) & (L < 322) & np.isfinite(mw) & np.isfinite(m0u); add('strips of 322 px', m0u, mw, I & g, B & g)
            lv = np.quantile(m0u[B], .99); two = lambda nm, a, b, i, r: T.setdefault(nm, {}).setdefault(key, []).append((100 * (a[r] > lv).mean(), 100 * (b[r] > lv).mean(), (lo(b) - lo(a))[r].mean(), (lo(b) - lo(a))[i].mean(), 100 * (a[i] > lv).mean(), 100 * (b[i] > lv).mean())) if r.sum() >= 200 and i.sum() >= 50 else None
            if W == 128: two('  322 px: false ink % and shift', m0u, mw, I & g, B & g)
            for a, b in D:
                z = (d >= a) & (d < b) & fin
                if z.any() and a < W // 2:
                    add(f'  {W}: {a}-{b} px from the cut', m0, m1, I & z, B & z)
                    two(f'  {W}: {a}-{b} false ink % and shift', m0, m1, I & z, B & z)
    print(f'==== {name}: the same px, uncut and in strips; loss = uncut less cut, +- 95 % over places')
    for nm in sorted(T, key=lambda s: (s[0] == ' ', s)):
        P = {k: np.mean(v, 0) for k, v in T[nm].items()}
        for s in ('both', '0814', '0343P') if nm[0] != ' ' else ('both',):
            a = np.array([v for k, v in P.items() if s in ('both', k[0])])
            print(f'{nm:42s} {s:6s}{len(a):3d} places | ' + (f'bare px over the 1 % level {a[:, 0].mean():.1f} % uncut, {a[:, 1].mean():.1f} % cut ({(a[:, 1] - a[:, 0]).mean():+.1f} +- {h(a[:, 1] - a[:, 0]):.1f}) | ink px over it {a[:, 4].mean():.1f} %, {a[:, 5].mean():.1f} % | shift bare {a[:, 2].mean():+.2f} +- {h(a[:, 2]):.2f}, ink {a[:, 3].mean():+.2f} +- {h(a[:, 3]):.2f}' if a.shape[1] == 6 else f'uncut {a[:, 0].mean():.3f}, cut {a[:, 1].mean():.3f}, LOSS {(a[:, 0] - a[:, 1]).mean():+.3f} +- {h(a[:, 0] - a[:, 1]):.3f}'), flush=True)
    print('STRIPS DONE', flush=True)
if __name__ == '__main__': dict(read=read, say=say)[sys.argv[1]](*sys.argv[2:])
