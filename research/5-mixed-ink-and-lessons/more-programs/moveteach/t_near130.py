"""t_near130.py: the judge 22 Dec 15:24:46: a letter laid on its own piece must lie at least 130 px from where it was written. Distance between the box it was taken from and the box it was laid into, in the px of the piece (largest of the two gaps)"""
import sys, json, numpy as np
sys.path.insert(0, 'LABS/moveteach/code'); sys.path.insert(0, 'LABS/fine/code'); import food as F
P4 = {q['win']: (str(q['seg']), int(q['y0']), int(q['x0'])) for q in json.load(open(f'{F.KIT}/MANIFEST_V5.json'))['windows']}
def p139():
    import scroll as S; src = {w: q for w, sc, m, q in S.windows() if sc == 'PHerc0139'}; f = {json.dumps(sorted(k)) for k in ()}; man = json.load(open(f'{S.PK}/MANIFEST_V5.json'))['windows']; return {q['win']: (str(q['seg']), int(q['y0']), int(q['x0'])) for q in man}
for d in ('moved_1', 'moved_2', 'moved139_2'):
    A = P4 if '139' not in d else p139(); Z = np.load(f'DISK/Prizes/READERWORK9_moved/{d}/LETTERS.npz'); w = Z['windows'].astype(str); L, C = Z['laid'], Z['crop']; o = []
    for i, k, dw, y, x, pw, py, px, sy, sx, h, e in L:
        a, b = A[w[dw]], A[w[C[i][0]]]
        if a[0] == b[0]: Y, X = b[1] + C[i][1] + y - a[1] - sy, b[2] + C[i][2] + x - a[2] - sx; o.append((i, max(abs(Y) - h, abs(X) - e)))
    g = np.array([q[1] for q in o]); near = sorted({int(q[0]) for q in o if q[1] < 130}); print(d, 'on their own piece', len(o), '| nearest', g.min(), 'px | under 130 px:', (g < 130).sum(), 'letters, crops', near[:20])
