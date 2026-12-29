"""miss28.py read NAME | plant   (lab inkspec, lever 5 of the lead's ROAD TO 90): where do the missing points lie, cause by cause? The quick check's 51 places of 0814 and 0343P (strangers to Lector), stored answers, its own px, smoothing and averaging (window -> place -> mean). Written before any number (22 Dec, before 19:10); a description, no bar.
A window's score is a mean over pairs (letter px, bare px), so it splits exactly by classes of letter px, and by classes of bare px. TWO COLUMNS for each class: its share of the px and its share of the missing points; and POINTS = what the score would gain if this class were read like its better partner in the same window (the scroll's mean where the window has none). Points of different causes overlap: they don't add up; 'all together' is counted by itself.
LETTER PX: faint marks -> clear (0814 only, 0343P's labels are all clear); small marks (widest place under 48 px) -> larger; the rim of strokes (0-8 px from the edge) -> 8 px and more inside; near missing papyrus (40 px) -> away from it.
BARE PX: beside letters (8-32 px from ink); near missing papyrus (40 px); dark spots and cracks; bright fibres (strongest tenth of a line filter, 6 px wide, layers 4-8); brightest tenth (4 px blur) and broad brightest tenth (16 px), roughest tenth, layers 8-13 -> all other bare px (changed after the planted run: against 'none of these' every class got points from the planted fibres).
WHAT IS LEFT: clear, wide marks, inside, against plain bare papyrus.
BESIDE THAT, three ways of losing that no class shows: TIDE = gain if the answer's broad level (bare px only, 40 px blur, known from the labels: nobody can do this without them) were taken off; GRAIN = whole marks against the same outline laid on bare papyrus at up to 60 places of the window: what a perfect gathering over a letter's own shape would give; PLACES = gain if every place below the median place were read like the median.
plant: made-up answers that know every clear mark a little and no faint one, with false ink on fibres: the table must name these two."""
import sys; from where import *; from scipy.stats import t as Tt; from scipy.ndimage import label
hw = lambda d: Tt.ppf(.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** .5; CUTS = None
def fibre(v, q):
    o = []
    for y, x in q:
        a, b = max(y - 24, 0), max(x - 24, 0); c = v[4:9, a:y + N + 24, b:x + N + 24].astype(np.float32).mean(0); g = gb(c, 2.); xx, yy, xy = cv2.Sobel(g, cv2.CV_32F, 2, 0), cv2.Sobel(g, cv2.CV_32F, 0, 2), cv2.Sobel(g, cv2.CV_32F, 1, 1); r = np.sqrt((xx - yy) ** 2 / 4 + xy ** 2); s = np.maximum(-((xx + yy) / 2 - r), 0) - np.abs((xx + yy) / 2 + r); o.append(gb(s, 2.)[y - a:y - a + N, x - b:x - b + N])
    return np.stack(o)
def main(name, get=None):
    Z = np.load(f'{O_}/WHERE_CUT.npz'); Z = Z[Z.files[0]]; W, S = Q.windows(), Q.squares(); M = np.load(f'{Q.H}/sq/{name}.npy', mmap_mode='r') if get is None else None; R = {}; up = lambda a: np.stack([cv2.resize(p, (N, N), interpolation=cv2.INTER_LINEAR) for p in a]); fi = F.index; g0 = np.random.default_rng(28)
    for n, w in enumerate(W):
        if w['scroll'] == '0500P2': continue
        q = S[w['win']]; I, B, C = (Q.cut(w, k, q) for k in ('ink', 'bare', 'clear')); C = I.copy() if w['scroll'] == '0343P' else C & I; v = Q.layers(w); full = w['mask']('ink'); hole = (v == 0).all(0); de = cv2.distanceTransform(np.pad(full, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; do = cv2.distanceTransform((~full).astype(np.uint8), cv2.DIST_L2, 5); dh = cv2.distanceTransform(np.pad(~hole, 1, constant_values=True).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; l, k = label(full, np.ones((3, 3))); wd = np.zeros(k + 1, np.float32); np.maximum.at(wd, l.ravel(), de.ravel()); sq = lambda a: np.stack([a[y:y + N, x:x + N] for y, x in q]); de, do, dh, ls = sq(de), sq(do), sq(dh), sq(l); big = 2 * wd[ls] >= 48; fb = fibre(v, q); z = Z[n][:len(q)]
        m = np.stack([Q.smooth(np.asarray(a, np.float32)) for a in (M[n][:len(q)] if get is None else get(n, w, I, B, C, fb, g0))]); top = lambda a: a >= np.quantile(a[B], .9)
        f = {'beside letters, 8-32 px': do <= 32, 'near missing papyrus': dh <= 40, 'dark spots, cracks': up(z[:, fi('dark spots in the sheet')]) > .15, 'bright fibres': top(fb), 'brightest tenth': top(up(z[:, [fi('bright 8-10'), fi('bright 11-13')]].mean(1))), 'broad brightest tenth': top(up(z[:, [fi('broad bright 8-10'), fi('broad bright 11-13')]].mean(1))), 'roughest tenth': top(up(z[:, [fi('rough 8-10'), fi('rough 11-13')]].mean(1)))}
        ink = {'faint marks': (~C, C), 'small marks, under 48 px': (~big, big), 'rim of strokes, 0-8 px': (de <= 8, de > 8), 'near missing papyrus': (dh <= 40, dh > 40)}; plain = B & ~np.any(list(f.values()), 0); best = I & C & big & (de > 8) & (dh > 40); A = lambda i, b: Q.auc(m, i, b) if i.sum() >= 50 and b.sum() >= 500 else np.nan
        r = {'all': A(I, B), 'sc': w['scroll'], 'pl': (w['scroll'], w['place'])}; [r.update({('i', k): (float((I & a).sum() / I.sum()), A(I & a, B), A(I & c, B))}) for k, (a, c) in ink.items()]; [r.update({('b', k): (float((B & a).sum() / B.sum()), A(I, B & a), A(I, B & ~a))}) for k, a in f.items()]
        r['i all'] = A(best, B); r['b all'] = A(I, plain); r['both'] = A(best, plain); r['share best'] = float(best.sum() / I.sum()); r['share plain'] = float(plain.sum() / B.sum()); lo = np.log(np.clip(m, 1e-3, .999) / np.clip(1 - m, 1e-3, .999)); lo = np.where(np.isfinite(lo), lo, 0)
        tide = np.stack([gb(a * b, 40.) / np.maximum(gb(b, 40.), 1e-3) for a, b in zip(lo, B)]); r['tide'] = Q.auc(lo - tide, I, B); u = 0.; s = 0.; uc = 0.; sc_ = 0.
        for j in np.unique(ls[I]):
            p = I & (ls == j)
            for h in range(len(q)):
                ph = p[h]
                if ph.sum() < 300: continue
                ys, xs = np.nonzero(ph); a, b = ys.min(), xs.min(); ys, xs = ys - a, xs - b; e = m[h][ph].mean(); G = []
                for _ in range(600):
                    t_ = g0.integers(len(q)); y, x = g0.integers(0, N - ys.max()), g0.integers(0, N - xs.max())
                    if B[t_][ys + y, xs + x].all(): G.append(m[t_][ys + y, xs + x].mean())
                    if len(G) == 60: break
                if len(G) >= 10: G = np.array(G); val = (G < e).mean() + (G == e).mean() / 2; u += val * ph.sum(); s += ph.sum(); pp = Q.auc(m, np.pad(ph[None], ((h, len(q) - 1 - h), (0, 0), (0, 0))), B); uc += pp * ph.sum()
        r['grain'] = (u / s, uc / s) if s else (np.nan, np.nan); R[n] = r
    pls = sorted({r['pl'] for r in R.values()}); by = lambda fn: np.array([np.nanmean([fn(r) for r in R.values() if r['pl'] == p]) for p in pls]); a0 = by(lambda r: r['all']); say = lambda *x: print(*x, flush=True); say(f'==== {name}: 51 places, score {a0.mean():.3f}, missing {100 * (1 - a0.mean()):.1f} points'); is8 = np.array([p[0] == '0814' for p in pls]); line = lambda t_, d, ex='': say(f'  {t_:36s}{ex:58s} POINTS {100 * np.nanmean(d):+5.1f} +- {100 * hw(d[np.isfinite(d)]):.1f} | 0814 {100 * np.nanmean(d[is8]):+5.1f}, 0343P {100 * np.nanmean(d[~is8]):+5.1f}')
    for side, nm in (('i', 'LETTER PX'), ('b', 'BARE PX')):
        say(nm)
        for k in [k for k in R[next(iter(R))] if isinstance(k, tuple) and k[0] == side]:
            mean = {s: np.nanmean([r[k][2] for r in R.values() if r['sc'] == s]) for s in ('0814', '0343P')}; d = by(lambda r: 0. if not np.isfinite(r[k][1]) else r[k][0] * ((r[k][2] if np.isfinite(r[k][2]) else mean[r['sc']]) - r[k][1])); sh = by(lambda r: r[k][0]); ms = by(lambda r: r[k][0] * (1 - r[k][1]) if np.isfinite(r[k][1]) else 0.); x1, x2 = by(lambda r: r[k][1]), by(lambda r: r[k][2]); line(k[1], d, f'{sh.mean():4.0%} of px, {ms.mean() / (1 - a0.mean()):4.0%} of missing, read {np.nanmean(x1):.3f} / {np.nanmean(x2):.3f}')
    say('ALL TOGETHER')
    for t_, k in (('best letter px against all bare', 'i all'), ('all letter px against plain bare', 'b all'), ('best against plain: WHAT IS LEFT', 'both')): x = by(lambda r: r[k]); ok = np.isfinite(x); line(t_, x - a0, f'read {np.nanmean(x):.3f} ({ok.sum()} places; same places as they are {a0[ok].mean():.3f})')
    say(f"  best letter px are {by(lambda r: r['share best']).mean():.0%} of letter px, plain bare px {by(lambda r: r['share plain']).mean():.0%} of bare px"); say('OTHER WAYS OF LOSING'); line('TIDE, broad level known', by(lambda r: r['tide']) - a0, f"read {by(lambda r: r['tide']).mean():.3f}"); g1, g2 = by(lambda r: r['grain'][0]), by(lambda r: r['grain'][1]); line('GRAIN, whole marks', g1 - g2, f'marks {np.nanmean(g1):.3f}, their px {np.nanmean(g2):.3f}'); md = np.median(a0); line('PLACES under the median', np.maximum(md - a0, 0), f'median {md:.3f}, lowest quarter {np.sort(a0)[:13].mean():.3f}, highest {np.sort(a0)[-13:].mean():.3f}'); say('MISS DONE')
def plant(n, w, I, B, C, fb, g): x = g.normal(0, 1, I.shape) * 3 + 1.2 * C + 1.5 * (fb >= np.quantile(fb[B], .9)); return 1 / (1 + np.exp(-x))
if __name__ == '__main__': main('planted', plant) if sys.argv[1] == 'plant' else main(sys.argv[2])
