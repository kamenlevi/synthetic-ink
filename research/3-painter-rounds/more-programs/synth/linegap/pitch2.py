"""labels only, quarter resolution: do short centre distances repeat (a tight pitch) or stand alone (one line split in two)? And how empty are the gaps over their whole height?"""
import sys; sys.argv = ['x']; src = open('LABS/synth/linegap/pitch.py').read().split("rng = np.random")[0]; exec(src)
sh = 0; tot = 0; runs3 = []; allr = 0; G = []
for w, (p, l) in wins.items():
    t = np.array(TT[st[w][1]][::Q, ::Q]); lab, m = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=m + 1); ids = np.flatnonzero(ar >= 8); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); cl = np.isin(lab, ids[med >= 208])
    d0 = prof(cl, np.ones(cl.shape[1], bool)); L = [q for q in runs(d0 >= LINE) if q[1] - q[0] >= 24 // Q]; c = [(a + b) * Q / 2 for a, b in L]; s = np.diff(c) < 360
    tot += len(s); sh += int(s.sum()); allr += max(len(s) - 1, 0); runs3 += [int(s[i] and s[i + 1]) for i in range(len(s) - 1)]
    for e, z in l:
        if z[2] != 1: continue
        h, ww = e['kshape']; k = np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * ww].reshape(h, ww); yy, xx = np.nonzero(k); y0, x0 = e['own'][:2]; y = y0 + yy.mean(); a0, a1 = x0 + xx.min(), x0 + xx.max() + 1
        r = look(cl, y, a0, a1)
        if r[0] != 1: continue
        cc = np.ones(cl.shape[1], bool); cc[max(0, int(a0 - FAR) // Q):int(a1 + FAR) // Q] = False; d = prof(cl, cc); L2 = [q for q in runs(d >= LINE) if q[1] - q[0] >= 6]
        a, b = [(u[1], v[0]) for u, v in zip(L2[:-1], L2[1:]) if u[1] <= y / Q < v[0]][0]; i = d[a + 8:b - 8]; G.append((float(i.mean()), float(i.max()), p))
print('centre pairs', tot, 'short (< 360 px)', sh, '| neighbouring pairs of pairs', allr, 'both short', sum(runs3), '; expected if short ones fell at random', round(allr * (sh / tot) ** 2, 1))
g = np.array([x[:2] for x in G]); pp = np.array([x[2] for x in G]); print('gap letters', len(g), 'clear share inside the gap, 32 px off both lines: mean 50/75/90 %', np.quantile(g[:, 0], [.5, .75, .9]).round(3), 'highest row', np.quantile(g[:, 1], [.5, .75, .9]).round(3))
for mm, mx in ((1, .01), (1, .02), (1, .03), (.01, .08), (.01, .05), (.02, .05), (.02, .08), (.01, .15)): o = (g[:, 0] <= mm) & (g[:, 1] <= mx); print(f'  whole-gap mean <= {mm}, highest row <= {mx}: letters {o.sum()}, places {len(set(pp[o]))}')
