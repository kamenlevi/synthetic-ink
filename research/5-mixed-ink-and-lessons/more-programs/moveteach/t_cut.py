import sys; NAME, DIR = sys.argv[1:3]; sys.argv = ['x', NAME]; sys.path.insert(0, 'LABS/moveteach/code'); import food_pack as G, numpy as np, json; S = G.Stock(); Z = np.load(f'{DIR}/LETTERS.npz'); w = Z['windows'].astype(str); T = 256; re = set(json.load(open(f'{DIR}/INFO.json')).get('relaid_rows', []))
for i, k, dw, y, x, pw, py, px, sy, sx, h, e in Z['laid']:
    l = S.L[int(k)]; KK, far = S.look(int(k), sy, sx, h, e); f = np.zeros((T, T), bool); f[y:y + h, x:x + e] = KK; edge = np.zeros((T, T), bool); edge[1:-1, 1:-1] = True
    if l['px'] != KK.sum() and not (f & ~edge).any(): print('crop', i, 'relaid' if i in re else '', 'mark', k, 'px', l['px'], 'laid', KK.sum(), 'box', l['box'], 'taken from', (sy, sx, h, e), 'laid at', (y, x), w[dw])
