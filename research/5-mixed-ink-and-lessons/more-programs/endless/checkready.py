"""lab endless checkready.py DIR [N]: finished crops for Atra v9 (scale128/atra/v9.py 'ready'), looked at without a reader, on up to N (100) pairs. Names every window string in the folder's own files against lab million's 180 (Paris 4; the judge 13:40:44) or the checker's donor list (0139).
AIR: lowest grey peak (10 % point of px under the label) against the same of the untouched papyrus in the crop. EDGE: is there a straight line at a 128 px box edge where ink crop and twin part more on one side than on the other?"""
import sys, os, re, json, numpy as np
D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t))
P4 = {l.split()[0] for l in open('LABS/million/out/ALL180.txt') if l.strip() and l[0] != '#'}; Z9 = {l.split('\t')[0] for l in open('LABS/checks/work/ext2b/LIST_764.tsv').read().splitlines()[1:] if '\tPHerc0139\t' in l}
v, b, vb, bb = (np.load(f'{D}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare', 'b_bare')); pair = np.load(f'{D}/pair.npy'); print(v.shape, v.dtype, 'twins', vb.shape); say('form of v9.py', v.dtype == np.uint8 and v.shape[1:] == (17, 256, 256) and b.shape == (len(v), 256, 256) and pair.shape == (len(v),) and pair.max() < len(vb))
s = set()
for f in sorted(os.listdir(D)):
    if f.endswith('.json'): s |= set(re.findall(r'P4_\d+_\d+_\d+|a8_0139_\w+', open(f'{D}/{f}').read()))
    if f.endswith('.npz'):
        z = np.load(f'{D}/{f}', allow_pickle=False)
        for k in z.files:
            if z[k].dtype.kind in 'US': s |= {q for q in np.unique(z[k]).tolist() if re.match(r'P4_\d+_\d+_\d+$|a8_0139_', q)}
bad = s - P4 - Z9; say(f'windows named in the folder: {len(s)}, outside the allowed lists: {len(bad)} {sorted(bad)[:3]}', bool(s) and not bad); say('Paris 4 and 0139 not in one folder', not (s & P4 and s & Z9))
I = np.linspace(0, len(v) - 1, min(N, len(v))).astype(int); A = []; lab = [set(), set()]; T = 0; E = []
for i in I:
    x, l, y, m = np.array(v[i]), np.array(b[i]), np.array(vb[pair[i]]), np.array(bb[pair[i]]); lab[0] |= set(np.unique(l).tolist()); lab[1] |= set(np.unique(m).tolist()); k, k2 = l == 1, m == 0; T += (x[:, k] == 0).all(0).any() + (y[:, k2] == 0).all(0).any(); far = l == 255; q = lambda a, c: np.quantile(a[:, c][a[:, c] > 0], (.1, .8)); same = np.array_equal(k, k2); A.append((*q(x, k), *q(y, k2), *q(x, far), k.sum(), same, (x[:, far] == y[:, far]).mean()))
    d = (x != y).any(0).astype(float) if (x[:, far] == y[:, far]).mean() > .5 else None
    if d is not None: E += [abs(d[127] - d[128]).mean(), abs(d[:, 127] - d[:, 128]).mean()]
    if d is not None: E[-2:] = [np.maximum(d[127] - d[128], 0).sum() + np.maximum(d[128] - d[127], 0).sum(), np.maximum(d[:, 127] - d[:, 128], 0).sum() + np.maximum(d[:, 128] - d[:, 127], 0).sum()]
A = np.array(A, float); print('labels ink crop', sorted(lab[0]), 'twin', sorted(lab[1])); say('ink crops hold no 0 inside a made outline, twins no 1', 1 in lab[0] and 0 in lab[1] and 1 not in lab[1]); say('no blanked px (0 in all layers) under a label', T == 0); print(f'labelled px a crop {A[:, 6].mean():.0f}; twin in the same outlines {A[:, 7].mean():.0%}; twin on the same papyrus (px off the labels equal) {A[:, 8].mean():.0%}')
sp = lambda a: np.quantile(a, .95) - np.quantile(a, .05); print('grey, 10 %% and 80 %% point, middle and width over crops: ink %.0f (%.0f) %.0f (%.0f) | twin %.0f (%.0f) %.0f (%.0f) | untouched %.0f (%.0f) %.0f (%.0f)' % tuple(f(A[:, j]) for j in range(6) for f in (np.median, sp))); say('the air in the pieces is as steady as in the papyrus around', max(sp(A[:, 0]), sp(A[:, 2])) < 2 * sp(A[:, 4]) + 6)
if E: print(f'px where a change stops dead at the middle line of a crop: {np.mean(E):.1f} a line (0 to 6 happen by chance)'); say('no box edge', np.mean(E) < 8)
print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)
