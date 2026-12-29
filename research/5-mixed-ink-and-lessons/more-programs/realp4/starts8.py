"""starts8.py: if REAL64 is NOT SETTLED with three starts, what would five MORE starts give? Same real scatter as starts57.py, 57 open windows. Stage 1: 3 starts at 95 % (HELPS / CLOSED / NOT SETTLED as filed). Stage 2, only after NOT SETTLED: all 8 starts, 95 % shared by three questions (gap's share=3), above 0 without any one piece, at least 7 of 8 starts above 0. No reading of any kind."""
import sys, numpy as np; sys.path.insert(0, 'LABS/scale128/code'); from read_big1 import gap
Z = np.load('DISK/Prizes/scale128_maps/real1s_home/SCROLL_MOVED.npz'); R = Z['reader'].astype(str).tolist(); q = Z['seg'].astype(str); g = lambda a: np.array([Z['auc'][R.index(f'{a}|{s}')] for s in (511, 512, 513)]); D = g('RALLP_S') - g('RBARE'); d = D.mean(0) - D.mean(); e = D - D.mean(1, keepdims=True) - D.mean(0) + D.mean(); se = e.std() * (9 / 4) ** .5; r = np.random.default_rng(8); u = sorted(set(q)); N = 600
def word(X, share, need): a, h = gap(X, X * 0, q, [X, X * 0], share); return 'H' if a - h > 0 and (X.mean(1) > 0).sum() >= need and min(X.mean(0)[q != x].mean() for x in u) > 0 else 'C' if a + h < .03 else 'N'
for ss in (.015, .024):
    for t in (0, .02, .03, .045):
        c = dict(H3=0, C3=0, N3=0, H8=0, C8=0, N8=0)
        for _ in range(N):
            f = {x: r.choice((-1, 1)) for x in u}; X = t + d * np.array([f[x] for x in q]) + r.normal(0, ss, (8, 1)) + r.normal(0, se, (8, len(q))); w = word(X[:3], 1, 3); c[w + '3'] += 1
            if w == 'N': c[word(X, 3, 7) + '8'] += 1
        print(f"spread {ss:.3f} true {t:+.3f} | three starts: HELPS {c['H3']/N:.0%} CLOSED {c['C3']/N:.0%} open {c['N3']/N:.0%} | of all tries, after five more: HELPS {c['H8']/N:.0%} CLOSED {c['C8']/N:.0%} still open {c['N8']/N:.0%} | HELPS in all {(c['H3']+c['H8'])/N:.0%}", flush=True)
