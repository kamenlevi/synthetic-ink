""""""
import sys, os, json, importlib.util as iu; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); import numpy as np, dv
sp = iu.spec_from_file_location('v6', f'{T}/dv_0be2a796.py'); v6 = iu.module_from_spec(sp); sp.loader.exec_module(v6); ok = lambda n, c: print(('PASS ' if c else 'FAIL ') + n, flush=True)
d = np.load(f'{H}/../v5/out/DONORS_A.npz'); I = d['I']; MIN = int(d['MIN']); old = d['lab'].astype(np.uint8); L1, C1, _ = dv.donor_only(old, I[:, 9]); n = np.load(f'{H}/out/NEW.npz'); m = n['meta']; new = n['lab'].astype(np.uint8); L2, C2, _ = dv.donor_only(new, m[:, 4]); Z = np.zeros((160, 160), bool); D = {**dv.OFF, **json.load(open(f'{H}/../v6/dials/DIALS_A_v6apart.json'))['dials']}
it, sh = dv.bin_items(L1, dv.usable(L1, MIN) & ~C1, D['SP'], I[:, 2]); same = 0
for k in range(400):
    a, b = (M.draw_shape(np.random.default_rng([5, k]), D, old, lambda i: Z, None, 0, MIN, it[k % 12], L1) for M in (v6, dv)); same += a[0] == b[0] and np.array_equal(a[1], b[1]) and a[4] == b[4]
ok(f'(1) new dials off: {same} of 400 donor draws equal v6', same == 400)
ids = np.r_[I[:, 2], dv.NEWID + np.arange(len(m))]; OWN = np.concatenate([L1, L2]); jt, sj = dv.bin_items(OWN, dv.usable(OWN, MIN) & ~np.r_[C1, C2 | m[:, 5].astype(bool)], D['SP'], ids)
ok('(2) every class keeps the stock letters and gains new ones', all(len(a) < len(b) for a, b in zip(it, jt)) and set(np.concatenate([np.concatenate(g) for g in it])) <= set(np.concatenate([np.concatenate(g) for g in jt])))
for s in 'AB':
    f = f'{H}/out/WEIGHTS_{s}.npz'; w = np.load(f); W = dict(zip(w['comp'].tolist(), w['w'])); spec = dict(path=f, md5=dv.hashlib.md5(open(f, 'rb').read()).hexdigest()); bins = json.load(open(f'{H}/dials/DIALS_{s}_v7wt.json'))['dials']['SP']; jt, sj = dv.bin_items(OWN, dv.usable(OWN, MIN) & ~np.r_[C1, C2 | m[:, 5].astype(bool)], bins, ids); q, sq = dv.weigh(jt, sj, ids, spec); rd = np.random.default_rng(3); cs = np.cumsum(sq); N = 200000; c = np.minimum(np.searchsorted(cs, rd.random(N), 'right'), 11); got = np.bincount(np.searchsorted(w['comp'], ids[[dv.pick(rd, q[x]) for x in c]]), minlength=len(w['comp'])) / N
    p = np.zeros(len(got))
    for g, v in zip(jt, sj):
        for x in g: i = np.searchsorted(w['comp'], ids[x[0]]); p[i] += v / len(g) * W[int(ids[x[0]])]
    p /= p.sum(); z = (got - p)[p > 0] / np.sqrt(p[p > 0] / N); ok(f'(3) side {s}: letters are drawn at v6 chance x weight (200 000 draws, spread {z.std():.2f} of 1 expected, worst {np.abs(z).max():.1f})', abs(z.std() - 1) < .06 and np.abs(z).max() < 5.5)
    try: dv.pinned(dict(spec, md5='0')); r = False
    except AssertionError: r = True
    ok('(4) a changed weight file is refused', r)
s_ = [dv.usable(L2[i:i + 1], MIN)[0] for i in range(5)]; Mn = n['M']; ok('(5) every added letter lies inside its own halo', all((np.unpackbits(Mn[i]).reshape(160, 160).astype(bool) | (new[i] == 0)).all() for i in range(len(new))))
