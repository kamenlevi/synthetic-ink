"""Report-only (the painter lab addendum): per-P5-unit size / ridge / tmed / width + r (5 % FPR, unitscore.score unchanged, frame (-8, -8)) on the R2
synthetic windows vs the real D1 TRAIN maps (argus3 in-sample); writes logs/r2_units_<tag>.json. Reads maps only (no argus3 run)."""
import sys, os, glob, json, hashlib
sys.dont_write_bytecode = True
import numpy as np, cv2
DS = 'LABS/READERWORK/ds'; sys.path.insert(0, DS)
assert hashlib.md5(open(f'{DS}/LIST_b0c.json', 'rb').read()).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.load(open(f'{DS}/LIST_b0c.json'))['reserved'].values() for s in v}
import unitscore as U
SYN, REAL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def rows(root, kind):
    out = []
    for wd in sorted(glob.glob(f'{root}/a8_*')):
        if not os.path.exists(f'{wd}/p1_k+0.npy'): continue
        j = json.load(open(f'{wd}/win.json')); assert j['seg'] not in RES and not any(x in wd for x in ('LIST_9f7', 'devdata', 'LIST_ec5'))
        w = U.Win(wd); p = np.load(f'{wd}/p1_k+0.npy').astype(np.float32); o = U.score(w, p, -8, -8)
        if o is None: continue
        o = o[0.05]; A = U.shift(cv2.GaussianBlur(p, (0, 0), 1.5), -8, -8); M = w.M0 & np.isfinite(A)
        ink, lab, ridge, unit, ids, nink = w.units(M); NK = dict(zip(ids.tolist(), nink.tolist()))
        # whole-component size (pre grid cut) of the unit's label
        lab_n = np.bincount(lab[ink]); comp = {int(u): int(lab_n[int(u) // 1000000]) for u in o['uid']}
        for uid, r, nr, tm in zip(o['uid'], o['r'], o['n_ridge'], o['tmed']):
            out.append(dict(kind=kind, win=os.path.basename(wd), seg=j['seg'], uid=int(uid), r=float(r), nr=int(nr), tmed=float(tm), nink=int(NK[int(uid)]), comp_nink=comp[int(uid)]))
    return out
R = rows(SYN, 'synth') + rows(REAL, 'real'); json.dump(R, open(OUT, 'w')); print('rows', len(R))
