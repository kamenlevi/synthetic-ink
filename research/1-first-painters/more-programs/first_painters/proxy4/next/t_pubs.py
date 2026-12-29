""""""
import sys, os, types, json, time, numpy as np; F = 'LABS/first_painters/'; H = f'{F}/code/proxy4/next'; sys.path.insert(0, H); os.environ.setdefault('LE_DIALS', f'{F}/data/teach/dials'); N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
import train3mix as O; from scipy import ndimage as nd; A = O.A; plainData = A.Data; ok = []
def say(t, c): ok.append(bool(c)); print('PASS' if c else 'FAIL', t, flush=True)
cg5, px, a2, run = A.frozen(); O.stem3.add(px, a2); sp = json.load(open(f'{F}/data/proxy4/grounds/full255/SPLIT3.json')); a = types.SimpleNamespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main'); s = 511
w0 = O.T3.world(a, px, a2, '0B', s, sp, False); z0 = O.pool('MB', a2, px, w0[0], w0[1], w0[2], '0B', s, w0[3], w0[4])
import train3mixs as S; say('the new program only replaced the class that reads the windows', A.Data is not plainData and S.T3 is O.T3)
w1 = S.T3.world(a, px, a2, '0B', s, sp, False); z1 = S.pool('MS', a2, px, w1[0], w1[1], w1[2], '0B', s, w1[3], w1[4]); D0, D1 = w0[0], w1[0]
t = np.zeros((1024, 1024), np.uint8); t[50, 60] = 255; p = np.ones_like(t, bool); r = {k: tuple(int(q) for q in np.argwhere(S.moved(t, p, *v) == 255)[0]) for k, v in S.MOVE.items()}; say(f'a label point at (50, 60) goes to {r}', r == {'PHerc0139': (41, 51), 'PHerc0814': (41, 51), 'PHerc0500P2': (42, 52)})
tr = sorted(w1[2]); by = {k: [n for n in tr if D1.q[n]['sample'] == k] for k in S.MOVE}; say(f"{len(tr)} training windows, all of a scroll with a known move: {({k: len(v) for k, v in by.items()})}", sum(map(len, by.values())) == len(tr) and set(w0[2]) == set(w1[2]))
say('every window is moved once, by its own scroll\'s move', all(np.array_equal(D1.T(n), S.moved(np.asarray(D0.T(n)), D0.P(n), *S.MOVE[D1.q[n]['sample']])) for n in tr)); say(f'the windows the letters come from are the same {len(w1[3])}', w0[3] == w1[3] and len(w1[3]) > 0)
say(f'letters come from {sorted({D1.q[n]["sample"] for n in w1[3]})}', True)
R = [[], []]; M = [[], []]; same = 0; C = [[], []]
for j, z in enumerate((z0, z1)):
    for k in range(N):
        X, Y = z.at(k); assert X.shape[0] == 16
        if k < 5: X2, Y2 = z.at(k); same += np.array_equal(X, X2) and np.array_equal(Y, Y2)
        for i in range(16):
            i1, b = Y[i] == 1, Y[i] == 0; C[j].append((int(i1.sum()), int(b.sum())))
            if i1.sum() > 60:
                d = nd.distance_transform_edt(~i1); ring = b & (d < 40)
                if ring.sum() > 60: R[j].append(float(X[i][8:13][:, i1].mean() - X[i][8:13][:, ring].mean()))
                if b.any(): M[j].append(float(d[b].min()))
say('a batch depends on its number only', same == 10); c = np.array(C[0]).mean(0), np.array(C[1]).mean(0); say(f'ink and bare px a crop: {c[0].round()} as they lay, {c[1].round()} moved', .85 < c[1][0] / c[0][0] < 1.1 and .85 < c[1][1] / c[0][1] < 1.1)
g = [np.mean(q) for q in R]; e = [np.std(q) / len(q) ** .5 for q in R]; say(f'ink minus the bare papyrus round it, layers 8 to 12, in spreads: {g[0]:+.3f} +- {e[0]:.3f} as they lay ({len(R[0])} crops), {g[1]:+.3f} +- {e[1]:.3f} moved ({len(R[1])} crops)', g[1] > g[0])
print(f'nearest bare px to an ink px of the same crop: {np.percentile(M[0], [0, 5, 50]).round(1)} px as they lay, {np.percentile(M[1], [0, 5, 50]).round(1)} moved (smallest, 5 %, middle; {len(M[1])} crops)'); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
