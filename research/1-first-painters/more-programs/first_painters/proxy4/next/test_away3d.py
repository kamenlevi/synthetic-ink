""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away3d as W
Z = json.load(open(sys.argv[1])); S = np.load(sys.argv[2]); R = S['rows']; keep = np.flatnonzero(S['pair'][:, 0, 0] >= 0); com = S['comp'][keep]; u = sorted(set(com.tolist())); g = np.random.default_rng(3); pe = g.normal(0, .04, len(u))[[u.index(c) for c in com]]
for k, ink in (('good', .15), ('blind', 0.)):
    for n, h in Z['weights'].items():
        base = .5 + g.normal(0, .08, (5, len(keep))); base[4] += ink + (pe if ink else 0) + g.normal(0, .01); base[0] += ink; np.savez(f'{sys.argv[3]}/{k}/AWAY__{n}.npz', X=base, letter=keep, b=R[keep, 1], comp=com, sample=S['sample'][keep], meta=json.dumps(dict(run=n, weights=h, spots='', scorer=W.A.md5f(f'{H}/away3d.py'), dry=True)))
    print('==', k, 'truth', ink); W.yard(f'{sys.argv[3]}/{k}', sys.argv[1], 'places')
# the seam: a reader that sees ONLY the seam must get 0 for moved ink. Made-up window of random papyrus; "reader" = jump of brightness across the rim of K + 8 px
import cv2; g = np.random.default_rng(5); D = []
for i in range(200):
    V = cv2.GaussianBlur(g.normal(0, 1, (600, 600)).astype(np.float32), (0, 0), 6)[None]; V = (V / V.std() * 20 + 120); K = np.zeros((160, 160), bool); K[60:100, 60:100] = True; sd = W.AS.sdist(K); C, at = W.versions(V, K, (20, 20), (20, 400), (400, 200)); Km = sd <= 8; rim, inn = (sd > 8) & (sd <= 11), (sd > 5) & (sd <= 8); q = lambda c: abs(float(c[0][rim].mean() - c[0][inn].mean())); D.append((q(C['tgtink']) - q(C['tgtfill']), q(C['tgtfill']) - q(C['target'])))
D = np.array(D); m, e = D.mean(0), 1.96 * D.std(0) / len(D) ** .5; print(f'== seam only: moved ink - fill {m[0]:+.2f} +/- {e[0]:.2f} (must take in 0) | fill - untouched {m[1]:+.2f} +/- {e[1]:.2f} (must be above 0: the seam is there on both sides)')
