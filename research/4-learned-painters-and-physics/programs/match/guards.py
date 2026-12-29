""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as CP, clearink as I
s, TAG, W = sys.argv[1:4]; S = Side(s); p = np.load(f'{HERE}/out/P{TAG}_{s}_{W}.npz'); idx, X = p['idx'], p['X']; J = np.random.default_rng(900090).permutation(len(idx))[:120]; pc, rc, ins = [], [], []; bad = dict(outside=0, empty_changed=0, no_paint=0, new_0_or_255=0); wd = np.interp
t = json.load(open(f'{HERE}/out/T{TAG}_{s}_all.json')); dep = []
for j in J:
    i = idx[j]; A = S.x(i); B = A[1].astype(np.int16); Y = X[j].astype(np.int16); sd = S.sd[i]; D = Y - B; bad['outside'] += bool(D[:, sd >= 11].any()); bad['empty_changed'] += bool(D[B == 0].any()); bad['no_paint'] += not (abs(D[7:13][:, sd <= -2]) >= 1).any(); bad['new_0_or_255'] += int((((Y == 0) | (Y == 255)) & (B > 0) & (B < 255)).sum()); q = (slice(8, 13), slice(32, 96, 2), slice(32, 96, 2)); pc.append(D[q].ravel().astype(np.float32)); rc.append((A[0][q].astype(np.float32) - A[1][q]).ravel()); ins.append(np.repeat((sd <= 0)[None, 32:96:2, 32:96:2], 5, 0).ravel())
def near(v):
    n = len(v); m = np.stack(ins).astype(np.float32); V = np.stack(v) * m; N = m @ m.T; a = V @ m.T; b = (V * V) @ m.T; c = V @ V.T; cov = c / N - a * a.T / N ** 2; r = cov / np.sqrt(np.maximum((b / N - (a / N) ** 2) * (b.T / N - (a.T / N) ** 2), 1e-9)); r[N < 300] = 0; np.fill_diagonal(r, 0); return (r.max(1) >= .5).mean(), np.median(r.max(1)), r.max()
print(s, 'letters', len(J), '| faults', bad); print(s, 'near copies among painted changes: share %.3f, median nearest r %.2f, largest %.2f' % near(pc)); print(s, 'real letters (letter - near bare):   share %.3f, median nearest r %.2f, largest %.2f' % near(rc))
print(s, 'brightness curve by px from the edge (-7 .. 11), same as DVA4:', np.array_equal(CP.weight(np.arange(-7., 12)), np.interp(np.arange(-7., 12), CP.XS, CP.YS).astype(np.float32)), '| detail curve', dict(zip(t['wf_px'], t['wf_w'])))
