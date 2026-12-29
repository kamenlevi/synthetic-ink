"""lab endless fc139.py: letters cut out of the FINISHED folder made139 (every 6th crop) in foodcheck.py's form; the papyrus before is read from the scan again, the outline from the label (rounded outlines without a label at most .5 % off)"""
import sys; sys.path.insert(0, 'LABS/endless/code'); import numpy as np, food139 as F
D = 'DISK/Prizes/ENDLESS/made139b'; M = F.M139(); z = np.load(D + '/WHAT.npz'); W = list(M.wins); v, b, t = (np.load(f'{D}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare')); O = [[], [], [], [], [], []]
for i in range(0, len(v), 6):
    w = [str(q) for q in W].index(str(z['win'][i])); y, x = z['yx'][i]; H = np.moveaxis(M.px(w, int(y), int(x), 0, 256), -1, 0).astype(np.uint8)
    for oy in (0, 128):
        for ox in (0, 128):
            s = (slice(oy, oy + 128), slice(ox, ox + 128)); k = np.array(b[i][s]) == 1
            if k.mean() < .03: continue
            [o.append(a) for o, a in zip(O, (H[(slice(None), *s)], np.array(v[i][(slice(None), *s)]), np.array(t[i][(slice(None), *s)]), F.J.signed(k).astype(np.float32), str(M.wplace[w]), str(M.place[z['don'][i][0]])))]
np.savez('DISK/Prizes/ENDLESS/FC_139.npz', **{k: np.array(o) for k, o in zip(('host', 'ink', 'bare', 'sd', 'place', 'donor'), O)}); print(len(O[0]), 'letters')
