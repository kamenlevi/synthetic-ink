"""Letters of D's raw painting (the judge (38) 4). THE RULE, filed before any painting: per painter m and class (faint, mid, strong), a seeded permutation, np.random.default_rng([3802, m, class]), of that class's rows in ITEMS_V2 (a4a71211); the first 40 / 40 / 30 are painted. check5's filed number is 40 per class; V2 has only 30 strong letters, so all of them are used. Nothing else decides.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, collections, a3data as A, items3; cg5 = items3.cg5; PK = 'DISK/prizes_renders/the painter lab/cgen51_pack'; N = (40, 40, 30)
def pick(I, m): return np.concatenate([np.random.default_rng([3802, m, b]).permutation(np.flatnonzero(I[:, 0] == b))[:N[b]] for b in range(3)])
if __name__ == '__main__':
    assert not os.path.exists(sys.argv[1]); assert A.md5f(f'{PK}/ITEMS_V2.npz').startswith('a4a71211'); z = np.load(f'{PK}/ITEMS_V2.npz'); I, sd = z['items'], z['seeds']; P = cg5.Pack(PK, 0, 'train'); o = collections.defaultdict(list)
    for m in (0, 1):
        for i in pick(I, m):
            r = I[i]; sl = (slice(r[4], r[4] + 160), slice(r[5], r[5] + 160)); K, M, _ = items3.outline(P, r); assert K.sum() == r[9] and M.sum() == r[10]
            for k, v in dict(model=m, item=i, bin=r[0], win=P.names[r[3]], place=P.unit[r[3]], y0=r[4], x0=r[5], seed=sd[i], K=np.packbits(K, axis=-1), M=np.packbits(M, axis=-1), T=cg5.clean_t(P.t[r[3]][sl]), pap=np.packbits(P.pap[r[3]][sl], axis=-1)).items(): o[k].append(v)
    np.savez_compressed(sys.argv[1], **{k: np.array(v) for k, v in o.items()}); print('pickd.py', A.md5f(__file__), '| ITEMS_D', A.md5f(sys.argv[1]), '|', {m: np.bincount(np.array(o['bin'])[np.array(o['model']) == m]).tolist() for m in (0, 1)}, 'letters per class,', len(set(o['win'])), 'windows,', len(set(o['place'])), 'places')
