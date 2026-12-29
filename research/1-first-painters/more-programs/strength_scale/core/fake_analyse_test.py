"""lab core: test of core_props.py analyse on FAKE cells (no real data). Planted per property (0814 cells; 0B gets the same):
LEVEL   dC +1.0, dT +0.5, dR 0          -> gap +0.5, s +0.5          -> INK, CORE MARK
SPREAD  dC +1.0, dT +0.5, dR +0.5 (=gap) -> s 0                       -> PAPYRUS
SKEW    dC +0.1, dT +0.6, dR -0.5       -> gap -0.5, s 0             -> PAPYRUS (negative direction)
SPECK   nothing                                                      -> NO GAP
FINE    dC -1.0, dT -0.5, dR -0.25      -> gap -0.5, s -0.25         -> BOTH (negative), CORE MARK (dC - dR = -0.75)
LAYERS  dC +0.3, dT +0.8, dR 0          -> gap -0.5, s -0.5, dC > 0  -> INK, no mark (dC against the gap)
DEPTH   dC +0.5, dT 0, dR +0.5          -> gap +0.5, s 0             -> PAPYRUS
FIBRE   noise only, sd 3                                             -> NO GAP
"""
import json, os, subprocess, sys
import numpy as np
COMBOS = ('REAL_CORE', 'OWN_CORE', 'HOST_CORE', 'TODAY_CORE', 'REAL_RING', 'OWN_RING', 'REAL_RING2', 'OWN_RING2')
PLANT = dict(dC=[1., 1., .1, 0, -1., .3, .5, 0], dT=[.5, .5, .6, 0, -.5, .8, 0, 0], dR=[0, .5, -.5, 0, -.25, 0, .5, 0])
EXP = dict(LEVEL=('INK', True), SPREAD=('PAPYRUS', False), SKEW=('PAPYRUS', False), SPECK=('NO GAP', False), FINE=('BOTH', True), LAYERS=('INK', False), DEPTH=('PAPYRUS', False), FIBRE=('NO GAP', False))
out = sys.argv[1]; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(55)


def cell(c, n814, n139, npl, win0, comp0):
    """v2 (core_props v4): each cell mixes scrolls; PHerc0814 letters carry PLANT, PHerc0139 letters carry -PLANT (mixing would cancel the words)"""
    n = n814 + n139; sc = np.array(['PHerc0814'] * n814 + ['PHerc0139'] * n139); sg = np.where(sc == 'PHerc0814', 1., -1.)[:, None]
    F = rng.normal(0, .3, (n, 8, 8)) + rng.normal(0, .3, (n, 1, 8)); F[:, :, 7] = rng.normal(0, 3, (n, 8))
    pe = rng.normal(0, .1, (2 * npl, 8)); place = rng.integers(0, npl, n) + np.where(sc == 'PHerc0814', 0, npl)
    F[:, 0] += sg * np.array(PLANT['dC']) + pe[place]; F[:, 3] += sg * np.array(PLANT['dT']) + pe[place]; F[:, 4] += sg * np.array(PLANT['dR']); F[:, 6] += sg * np.array(PLANT['dR'])
    np.savez_compressed(f'{out}/fake_{c}.npz', F=F, item=np.arange(n), place=np.array([f'f{c[0]}{"s" if s_ == "PHerc0814" else "t"}{p}' for p, s_ in zip(place, sc)]), comp=np.array(comp0 + np.arange(n)),
                        win=np.array([f'w{win0 + k // 4}' for k in range(n)]), cell=np.array(c), scroll=sc, margin=np.where(sc == 'PHerc0814', 8, 12).astype(np.int16), letters_loaded=np.array(n + 5),
                        loaded_by_scroll=np.array(json.dumps({'PHerc0814': n814 + 2, 'PHerc0139': n139 + 3})), left=np.array(json.dumps({'PHerc0814': dict(no_own=2, small=0, nan=0), 'PHerc0139': dict(no_own=3, small=0, nan=0)})),
                        g1=np.array(json.dumps({'pass': True})), code=np.array('fake'), fitfix=np.array('fake'), todayL=np.array('fake'), w=np.ones(17, np.float32) / 17, limit=np.array(700))


cell('0B', 10, 290, 40, 0, 0); cell('1A', 60, 60, 25, 1000, 5000); cell('1B', 75, 75, 25, 1000, 5000)   # 1A and 1B: letter k = 0..59 (0814) share win w(1000 + k // 4) and comp 5000 + k
Z = dict(np.load(f'{out}/fake_1B.npz')); m = np.arange(150) >= 20; Z['comp'] = np.where(m, Z['comp'] + 1000, Z['comp']); np.savez_compressed(f'{out}/fake_1B.npz', **Z)   # only 1B's first 20 (0814) letters duplicate 1A's
py = 'python'
r = subprocess.run([py, '-I', '-B', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'core_props.py'), 'analyse', f'{out}/fake_analyse.json'] + [f'{out}/fake_{c}.npz' for c in ('0B', '1A', '1B')], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-3000:])
O = json.load(open(f'{out}/fake_analyse.json')); got = {p: (v['word'], v['mark']) for p, v in O['words_0814'].items()}
ok = got == EXP and O['pool_0814']['duplicates_dropped'] == 20 and O['pool_0814']['letters'] == 10 + 60 + 75 - 20 and O['pool_0814']['per_cell'] == {'1B': 75, '1A': 40, '0B': 10} and O['pool_0139']['letters'] == 425 and O['G2_ink_visible'] and O['G3_paint_present']
print('FAKE ANALYSE', 'PASS' if ok else 'FAIL', '\n got', got, '\n exp', EXP, '\n pool', O['pool_0814'], 'G2', O['G2_ink_visible'], 'G3', O['G3_paint_present'])
