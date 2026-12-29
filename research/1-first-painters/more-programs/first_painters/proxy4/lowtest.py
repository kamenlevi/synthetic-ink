"""
NEED (NEEDLOW.txt, made before this test): BOTTOM on 0814 comes within reach from factor .30 down; .25 is the lowest value tested. One grid point, w .25; w .5 is already 'same'.
SETS: (A) the 49 spent 0814 letters of dial0b (fold 1's inner windows), painted there at w 1 and strength 0; (B) the w sweep's own inner letters of model 0.
DECLARED PASS: on BOTH sets DIAG5's three readings against w 1 (texture at equal strength, depth shape, voxel pattern) are 'same' at w .25. Then multiplying painter 0's w 1 delta by .25-.50 is the same as painting it that weak. Anything else: the range stays .50-2.45. Ring and clipping are printed. Whether and when the law may use it is the judge's decision.
"""
import os; os.environ.setdefault('OMP_NUM_THREADS', '6')
import sys, json, hashlib, types, time; import numpy as np; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); SET, OUT = sys.argv[1:3]; sys.argv = ['x']; import dial as D1; S = D1.S; O = f'{OUT}/{SET}'; os.makedirs(f'{O}/arms', exist_ok=True); N = 'w 0.25'; print('lowtest.py', D1.m5(__file__), SET, flush=True)
for p in os.listdir(f'{D1.RUN}/arms'):
    if SET == 'B' and not os.path.lexists(f'{O}/arms/{p}'): os.symlink(f'{D1.RUN}/arms/{p}', f'{O}/arms/{p}')      # read-only use; new paintings land here as new files
t = open(f'{S}/code/cgen4/deltaw.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('74641522'); a = '    # ------------------------------------------------------------ run\n'; assert t.count(a) == 1; t = t[:t.index(a)] + '    return locals()\n'; w = types.ModuleType('dw'); w.__file__ = f'{S}/code/cgen4/deltaw.py'; sys.argv = [w.__file__, O, D1.D5D, '--saved', 'mps']; exec(compile(t, w.__file__, 'exec'), w.__dict__); L = w.main(); d = L['d']; assert L['DEV'] == 'cpu' and d.STEPS == 16
A3 = {x for c in json.load(open(f'{S}/data/proxy4/grounds/full255/SPLIT3.json'))['cells'].values() for k in ('train', 'test') for x in c[k]}
if SET == 'A':
    I = [q for q in L['letters'](1, 'inner') if L['SCROLL'][q['d']['win']] == 'PHerc0814']; assert len(I) == 49; L['base'](I); R = 'DISK/prizes_renders/the painter lab/cgen5_dial0b'; assert D1.m5(f'{R}/NEW0.npz') == '18a6d1d6ad47828797341d51c6b768d1'; P = np.load(f'{R}/NEW0.npz')
    for s in range(0, 49, 4):
        z = np.load(f'{R}/m0_{s:03d}.npz')
        for i, q in enumerate(I[s:s + 4]): q['ink'], q['zero'], q['dp'] = {'w 1': z[f'i{i}']}, {'final': z[f'z{i}']}, {}; assert np.allclose((z[f'i{i}'].astype(float) - z[f'z{i}'])[:, q['K'][q['M']]].mean(1), P['prof'][s + i]) and q['c'] == P['letter'][s + i]
    for q in I: q['f'] = 0
else: I = L['letters'](0, 'inner'); L['paint'](I, 'w 1'); L['base'](I)
assert not {q[s]['win'] for q in I for s in 'bd'} & A3, 'an A3 window'; new = 0
for s in range(0, len(I), 4):
    B = I[s:s + 4]; p = f'{O}/low_{s:03d}.npz'; t0 = time.time(); key = hashlib.md5(json.dumps([[(q['c'], d.h8(q['b']['x']), d.h8(q['M']), d.h8(q['T'])) for q in B], d.CODE, 'm0 w 0.25 cpu']).encode()).hexdigest()
    if os.path.exists(p) and str(np.load(p)['key']) == key: v = [np.load(p)[str(i)] for i in range(len(B))]
    else: v = L['raw'](0, 'final', .25, [(q, q['T']) for q in B]); np.savez(p[:-4] + '.tmp.npz', key=key, **{str(i): x for i, x in enumerate(v)}); os.replace(p[:-4] + '.tmp.npz', p)
    for q, x in zip(B, v): q['ink'][N] = x
    print(f'batch {s // 4 + 1} of {-(-len(I) // 4)}, {time.time() - t0:.0f}s', flush=True)
M1 = L['measure'](I, 'w 1', None); L['report'](0, 'inner', I, {'w 1': M1, N: L['measure'](I, N, M1)}); print('DONE', SET)
