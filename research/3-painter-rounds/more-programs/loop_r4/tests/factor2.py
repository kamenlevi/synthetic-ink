"""factor2.py: report-only, asked by the judge 22:00:35: min / median / max of the ladder's contrast factor f = scale(host window) / scale(donor window), for every letter in the T0 crops of the three candidates (spent draws k 100000-100199).
Scale = px.norm_stats (code/proxy/px.py line 89): IQR of the window's papyrus px, all 17 layers, every 8th px, at least 1. Host window and donor number come from the saved crops (comp - 100000 = the donor's row in DONORS_USED_<side>.tsv). Needs no T9 file; the painter itself was not run again."""
import csv, json, re, numpy as np
H = 'LABS/loop_r4'; K = 'LABS/first_painters/data/teach/paris4/kits/kit_P4'; o = ['side\tcandidate\tletters\tmin\tmedian\tmax\tp5\tp95']
for s in 'AB':
    k = K + s; S = json.load(open(f'{k}/STORES.json'))['stores']; v = np.load(f'{k}/sv_0.npy', mmap_mode='r'); p = np.load(f'{k}/pap_0.npy', mmap_mode='r'); st = {}
    def scale(w):
        if w not in st:
            sh, i = S[w]; assert sh == '0'; P = np.asarray(p[i]); P = np.unpackbits(P, axis=-1)[:, :1024].astype(bool) if P.dtype == np.uint8 and P.shape[-1] == 128 else P.astype(bool); a, b = np.percentile(np.asarray(v[i][:, ::8, ::8])[:, P[::8, ::8]], [25, 75]); st[w] = float(max(b - a, 1))
        return st[w]
    D = list(csv.DictReader(open(f'{H}/DONORS_USED_{s}.tsv'), delimiter='\t')); print(s, v.shape, p.shape, p.dtype, len(D), 'donors')
    for n in ('r4sham', 'r4prof', 'r4real'):
        z = np.load(f'{H}/out/T0PRE_{n}_{s}.npz', allow_pickle=False); c = z['comp'] - 100000; assert c.min() >= 0 and c.max() < len(D); f = np.array([scale(str(w)) / scale(D[i]['window']) for w, i in zip(z['win'], c)]); q = np.percentile(f, [0, 50, 100, 5, 95]); o.append(f'{s}\t{n}\t{len(f)}\t' + '\t'.join(f'{x:.3f}' for x in q)); print(o[-1])
        if n == 'r4real': a = np.array([int(D[i]['area']) for i in c]); m = z['K'].reshape(len(c), -1).sum(1); print('  check: letter px in the crop <= the donor\'s listed area in', int((m <= a).sum()), 'of', len(c), '; equal in', int((m == a).sum()))
open(f'{H}/FACTOR_R4.tsv', 'w').write('\n'.join(o) + '\n')
