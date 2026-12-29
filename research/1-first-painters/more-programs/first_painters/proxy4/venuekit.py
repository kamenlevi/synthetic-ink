"""Kit of the VENUE CHECK (the judge (36), the checker 22:51). Spent calibration letters only: PHerc 0139, mid + strong, of each painter's own dial calibration, with the deltas painted on the Mac GPU (MPS) as reference. ALL such letters are taken, none is picked.
"""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, json, hashlib, types; import numpy as np; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); import dial as D1; S = D1.S; K = sys.argv[1]; assert not os.path.exists(K); os.makedirs(K)
t = open(f'{S}/code/cgen4/deltaw.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('74641522'); a = '    # ------------------------------------------------------------ run\n'; assert t.count(a) == 1; t = t[:t.index(a)] + '    return locals()\n'; w = types.ModuleType('dw'); w.__file__ = f'{S}/code/cgen4/deltaw.py'; sys.argv = [w.__file__, D1.RUN, D1.D5D, '--report', 'inner']; exec(compile(t, w.__file__, 'exec'), w.__dict__); L = w.main(); C = json.load(open(f'{S}/data/cgen51/DIAL_CALIB_M1.json'))['cells']; R = {}
def _ck(e): assert np.isfinite(e).all() and np.abs(e).max() < 255.9
for f, name, parts in ((0, 'w 1', ('inner', 'train')), (1, 'w 2.5', ('inner', 'train'))):
    Q = []
    for part in parts:
        I = L['letters'](f, part); L['paint'](I, name); Q += [q for q in I if q['st'] != 'faint' and L['SCROLL'][q['d']['win']] == 'PHerc0139']
    W = sorted({q['d']['win'] for q in Q}); assert len(W) == {0: 36, 1: 13}[f] and set(W) <= set(C[f'{f} PHerc0139']['windows']), 'not a calibration window'; z = {}
    for i, q in enumerate(Q):
        b, M = q['b'], q['M']; z |= {f'x{i}': b['x'], f'M{i}': np.packbits(M, axis=-1), f'T{i}': np.maximum(b['T'], q['T']), f'U{i}': np.where(M, 0, b['T']).astype(np.uint8), f'p{i}': np.packbits(b['pap'], axis=-1), f'ref{i}': (lambda e: (np.rint(e * 128).astype(np.int16), _ck(e))[0])(q['ink'][name].astype(float) - q['zero']['final'])}
    np.savez_compressed(f'{K}/VENUE_{f}.npz', n=len(Q), seeds=np.array([500000 + q['c'] for q in Q]), win=np.array([q['d']['win'] for q in Q]), comp=np.array([q['g'] for q in Q]), w=float(name[2:]), reference='mps', **z); R[f] = dict(letters=len(Q), components=len({q['g'] for q in Q}), windows=W, windows_md5=hashlib.md5('\n'.join(W).encode()).hexdigest()); print('model', f, {k: v if k != 'windows' else len(v) for k, v in R[f].items()}, flush=True)
json.dump(R, open(f'{K}/VENUE.json', 'w'), indent=1)
