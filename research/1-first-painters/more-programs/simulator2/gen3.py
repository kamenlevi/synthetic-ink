"""lab sim2 crop bank, v3 = gen2.py (e5dda9a2) unchanged + stage 'p2' (INPUTS_A3: lab sim2's blind P2 prediction): P2T / P2R = today's S paint at the scroll's cap dressed by
lab p2's p2grain.dress(ink, D, cell, side) with side 'train' / 'read' (its README's usual recipe), one variant at a time with only that bank side in memory; 'p2' waits for
LABS/LAB_SIM2_0211/P2_GO (the checker's CHECKED of INPUTS_A3) and asserts every crop paired with group 1, as 'pv' does.
gen2.py's text follows: crop bank, v2 = gen.py's stages unchanged + (a) memmaps flushed and re-opened every 40 crops (keeps the process under 4 GB), (b) optional stage 'pv':

and CUE-ONLY C3 / C4 = the version's own change with the stroke paint left out (paintv.apply on a zero stroke paint, same law and rng), labels = the stroke.
'pv' runs only when LABS/LAB_SIM2_0211/PV_GO exists (the checker's CHECKED of INPUTS_A2); it waits up to --wait minutes for it, else ends without it.
'pv' asserts that every index j gives the SAME unpainted crop and labels as the stored group 1 (X0.npy, Y.npy), so versions are paired with today's paint crop by crop.
"""
import os, sys, json, time, argparse
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, crops as K
ap = argparse.ArgumentParser(); ap.add_argument('cell'); ap.add_argument('N', type=int); ap.add_argument('out'); ap.add_argument('--stages', default='core'); ap.add_argument('--wait', type=float, default=45); ap.add_argument('--p2var', default='P2T,P2R'); a = ap.parse_args()
cell, N, OUT = a.cell, a.N, a.out; os.makedirs(OUT, exist_ok=True); ST_ = a.stages.split(',')
import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
t00 = time.time(); log = lambda *z: print(time.strftime('%H:%M:%S'), f'{time.time() - t00:7.1f}s', *z, flush=True)
pins = K.check(); A, G, T, MX = K.A, K.G, K.T, K.MX
_units = A.units
def units_cached(px, D, names, cache=None): return _units(px, D, names, cache=f'{OUT}/units_{cell}.pkl')
A.units = units_cached
px, a2 = K.frozen(); w = K.world(cell); D, ink = w['D'], w['ink']; V0 = ink.V; plain = ink.plain_by
log('world', cell, len(w['W']), 'windows', len(set(D.seg[n] for n in w['W'])), 'places')
C = G.C
DOSES = dict(L=T.DOSE['L'], V10=.10, V13=.13, H=T.DOSE['H']); assert abs(DOSES['L'] - .0678125) < 1e-6 and abs(DOSES['H'] - .16995) < 1e-4
CAP = {'0B': 'H', '1B': 'L'}[cell]                                                                    # V2.json strength of the cell's scroll = gate4 S = (80)'s cap
P2D = 'LABS/LAB_P2_0211'; P2SIDE = {'P2T': 'train', 'P2R': 'read', 'S2T': 'train', 'S2R': 'read', 'C2T': 'train', 'C2R': 'read'}; P2M = {}   # P2* = P2 as handed 13:58 (28d21100); S2* = released same-scroll P2; C2* = its cue line
C2PIN = {}                                                                                            # cue line (INPUTS_A3b): filled with lab p2's filed md5s before any use; empty = refused
P2PIN = {'p2grain.py': '28d211000b59b3b713468e28e22f8f62', 'SPLIT_P2.json': '69b63d54e02ff942213c195888de87a7', 'P2BANK_0B.npz': '64a5c9203403bfb8e84f764d73b96f79', 'P2BANK_1B.npz': 'f8729960a46c8057a6d93c98704ab2ff'}
NX = K.NX; PVF = f'{NX}/paintv.py'; LAWF = f'{NX}/PAINT_LAWS.json'
def state(v):
    ink.__dict__.pop('use', None); ink.by = plain; ink.V = V0; ink.__class__ = G.Ink; ink.kind = (1, 0, 0)
    if v in DOSES: d = DOSES[v]; ink.V = dict(V0, S={k: dict(q, t=d, ts=d / 2) for k, q in V0['S'].items()})
    elif v == 'M': ink.__class__ = MX.Mixed
    elif v == 'W': ink.kind = (0, 0, 0)
    elif v in ('P3', 'P4', 'P34', 'C3', 'C4'): state(CAP); dress(ink, {'C3': 'P3', 'C4': 'P4'}.get(v, v), cell, cue=v[0] == 'C')
    elif v in P2SIDE: state(CAP); P2M[v].dress(ink, D, cell, P2SIDE[v])
    else: raise ValueError(v)
#
un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool)
def dress(ink, ver, cell, cue=False):
    import importlib.util
    assert A.md5f(PVF) == 'd1d31ccffa5a1e5e343e3be18be60683' and A.md5f(LAWF) == '8ed3a8ce321b065876023f03bbc919a2', 'REFUSED: other painter or laws'
    sp = importlib.util.spec_from_file_location('paintv', PVF); PV = importlib.util.module_from_spec(sp); sp.loader.exec_module(PV)
    law, use0, zero = json.load(open(LAWF))[cell], type(ink).use, np.zeros((17, 160, 160), np.float32); assert ver in ('P3', 'P4', 'P34')
    def use(r, mix, cm):
        i, e, k, f = use0(ink, r, mix, cm); g = np.random.default_rng([2718, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)]); e = np.zeros_like(np.asarray(e, np.float32)) if cue else e; return i, PV.apply(ver, law, zero, un(ink.K, i), un(ink.M, i), np.asarray(e, np.float32), ink.iqr[ink.w[i]], ink.q0, g), k, f
    ink.use = use; return ink
def raw(pool, name, v):
    k = list(pool.w).index(name); m, q = pool.st[k]; u = np.asarray(v, np.float64) * q + m; r = np.rint(u); assert np.abs(u - r).max() < 2e-3 and r.min() >= 0 and r.max() <= 255, 'not an exact uint8 crop'; return r.astype(np.uint8), (float(m), float(q))
class Bank:
    """memmaps re-opened every 40 rows so that written pages leave this process"""
    def __init__(s, name, shape, dt, mode='w+'): s.f = f'{OUT}/{name}.npy'; s.a = np.lib.format.open_memmap(s.f, mode=mode, dtype=dt, shape=shape) if mode == 'w+' else np.load(s.f, mmap_mode=mode); s.n = 0
    def __setitem__(s, j, v):
        s.a[j] = v; s.n += 1
        if s.n % 40 == 0: s.a.flush(); del s.a; s.a = np.load(s.f, mmap_mode='r+')
    def done(s): s.a.flush(); del s.a
S3 = (N, 17, 128, 128)
if 'core' in ST_:
    state('L'); p = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=0); VAR = ['L', 'V10', 'V13', 'H', 'M', 'W']
    X0 = Bank('X0', S3, np.uint8); XV = {v: Bank(f'X_{v}', S3, np.uint8) for v in VAR}; Y = Bank('Y', (N, 128, 128), np.uint8); ST = np.zeros((N, 2)); PL, WN, LET = [], [], []
    for j in range(N):
        ref = None
        for v in VAR:
            state(v); x, l, x0, meta = p.one(np.random.default_rng([9917, 1, j])); arr, st = raw(p, meta[0], x); a0, _ = raw(p, meta[0], x0)
            if ref is None: ref = (a0, l, meta); X0[j] = a0; Y[j] = l; ST[j] = st; PL.append(D.seg[meta[0]]); WN.append(meta[0]); LET.append(int(meta[1]))
            else: assert np.array_equal(ref[0], a0) and np.array_equal(ref[1], l) and ref[2][:2] == meta[:2], f'REFUSED: variant {v} moved letter or spot at {j}'
            XV[v][j] = arr
        if j % 40 == 0: log('group 1', j, '/', N)
    for b in [X0, Y, *XV.values()]: b.done()
    np.savez(f'{OUT}/meta1.npz', st=ST, place=np.array(PL), win=np.array(WN), letter=np.array(LET)); log('group 1 done')
    state('L'); ink.kind = (1, 1, 2); ink.V = V0; pB = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=2)
    XB0, XB, YB = Bank('XB0', S3, np.uint8), Bank('X_B', S3, np.uint8), Bank('YB', (N, 128, 128), np.uint8); ST, PL, WN = np.zeros((N, 2)), [], []
    for j in range(N):
        x, l, x0, meta = pB.one(np.random.default_rng([9917, 2, j])); arr, ST[j] = raw(pB, meta[0], x); XB[j] = arr; a0, _ = raw(pB, meta[0], x0); XB0[j] = a0; YB[j] = l; PL.append(D.seg[meta[0]]); WN.append(meta[0])
        if j % 80 == 0: log('B', j, '/', N)
    for b in (XB0, XB, YB): b.done()
    np.savez(f'{OUT}/metaB.npz', st=ST, place=np.array(PL), win=np.array(WN)); log('B done')
    pR = C.make(a2, px, D, w['TU'], w['W'], 1, src=w['src']); XR, YR = Bank('X_R', S3, np.uint8), Bank('YR', (N, 128, 128), np.uint8); ST, PL, WN = np.zeros((N, 2)), [], []
    for j in range(N):
        x, l, x0, meta = pR.one(np.random.default_rng([9917, 3, j])); arr, ST[j] = raw(pR, meta[0], x); XR[j] = arr; YR[j] = l; PL.append(D.seg[meta[0]]); WN.append(meta[0])
        if j % 80 == 0: log('R', j, '/', N)
    for b in (XR, YR): b.done()
    np.savez(f'{OUT}/metaR.npz', st=ST, place=np.array(PL), win=np.array(WN)); log('R done')
    nb = -(-N // 8) * 8; XBL, YBL = Bank('X_BL', (nb, 17, 128, 128), np.float16), Bank('YBL', (nb, 128, 128), np.uint8); PL = []
    for k in range(nb // 8):
        Xb, Yb = a2.Pool.batch(p, np.random.default_rng([9917, 4, k]))
        for i in range(8): XBL[8 * k + i] = Xb[8 + i]; YBL[8 * k + i] = Yb[8 + i]
        r = np.random.default_rng([9917, 4, k])                                                       # replay a2.Pool.batch's draws (7 uniforms + 3 normals a crop) for the blank crops' windows
        for j in range(16):
            u = r.random(7); r.standard_normal(3)
            if j >= 8: PL.append(D.seg[p.w[int(p.spots[int(u[1] * len(p.spots))][0])]])
    for b in (XBL, YBL): b.done()
    np.savez(f'{OUT}/metaBL.npz', place=np.array(PL)); log('BL done')
if 'pv' in ST_:
    go = 'LABS/LAB_SIM2_0211/PV_GO'; t = time.time()
    while not os.path.exists(go) and time.time() - t < a.wait * 60: time.sleep(30)
    if not os.path.exists(go): log('PV_GO not there after', a.wait, 'min: stage pv NOT run')
    else:
        log('PV_GO found:', open(go).read().strip()[:200]); state('L'); p = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=0); X0s, Ys = np.load(f'{OUT}/X0.npy', mmap_mode='r'), np.load(f'{OUT}/Y.npy', mmap_mode='r')
        PVAR = ['P3', 'P4', 'P34', 'C3', 'C4']; XP = {v: Bank(f'X_{v}', S3, np.uint8) for v in PVAR}
        for j in range(N):
            for v in PVAR:
                state(v); x, l, x0, meta = p.one(np.random.default_rng([9917, 1, j])); arr, _ = raw(p, meta[0], x); a0, _ = raw(p, meta[0], x0)
                assert np.array_equal(a0, X0s[j]) and np.array_equal(l, Ys[j]), f'REFUSED: version {v} is not paired with group 1 at {j}'
                XP[v][j] = arr
            if j % 40 == 0: log('pv', j, '/', N)
        for b in XP.values(): b.done()
        log('pv done')
if 'p2' in ST_:
    PV2 = a.p2var.split(','); new = any(v[:2] in ('S2', 'C2') for v in PV2); assert not (new and any(v[:2] == 'P2' for v in PV2)), 'REFUSED: old and released P2 in one run'
    cue = any(v.startswith('C2') for v in PV2); go = 'LABS/LAB_SIM2_0211/' + ('A3B_GO' if new else 'P2_GO'); t = time.time()
    while not os.path.exists(go) and time.time() - t < a.wait * 60: time.sleep(30)
    if not os.path.exists(go): log(os.path.basename(go), 'not there after', a.wait, 'min: stage p2 NOT run')
    else:
        import importlib.util, gc
        PIN = P2PIN
        if new: C2PIN.update(json.load(open('LABS/LAB_SIM2_0211/A3BPIN.json'))); PIN = C2PIN                # INPUTS_A3b's md5s, read only after A3B_GO
        need = ['p2grain.py', 'SPLIT_P2.json', f'P2BANK_{cell}.npz'] + (['p2cue.py', 'SPLIT_P2CUE.json', f'P2CUE_{cell}.npz'] if cue else [])
        for f in need: assert f in PIN and A.md5f(f'{P2D}/{f}') == PIN[f], f'REFUSED: {f} is not the CHECKED file'
        sp = importlib.util.spec_from_file_location('p2grain', f'{P2D}/p2grain.py'); P2G = importlib.util.module_from_spec(sp); sp.loader.exec_module(P2G); P2M.update(P2T=P2G, P2R=P2G, S2T=P2G, S2R=P2G)
        if cue:
            sys.modules['p2grain'] = P2G; sp = importlib.util.spec_from_file_location('p2cue', f'{P2D}/p2cue.py'); P2C = importlib.util.module_from_spec(sp); sp.loader.exec_module(P2C); P2M.update(C2T=P2C, C2R=P2C)
        log(os.path.basename(go), 'found:', open(go).read().strip()[:200]); state('L'); p = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=0); X0s, Ys = np.load(f'{OUT}/X0.npy', mmap_mode='r'), np.load(f'{OUT}/Y.npy', mmap_mode='r')
        for v in PV2:                                                                                   # one variant at a time: only its bank side stays in memory
            XP = Bank(f'X_{v}', S3, np.uint8)
            for j in range(N):
                state(v); x, l, x0, meta = p.one(np.random.default_rng([9917, 1, j])); arr, _ = raw(p, meta[0], x); a0, _ = raw(p, meta[0], x0)
                assert np.array_equal(a0, X0s[j]) and np.array_equal(l, Ys[j]), f'REFUSED: version {v} is not paired with group 1 at {j}'
                XP[j] = arr
                if j % 40 == 0: log('p2', v, j, '/', N)
            XP.done(); P2M[v]._LAW.clear(); state('L'); gc.collect(); log('p2', v, 'done')
json.dump(dict(cell=cell, N=N, stages=ST_, pins=pins, p2pins=P2PIN if 'p2' in ST_ else None, c2pins=C2PIN or None, p2var=a.p2var, code={f: A.md5f(f'{H}/{f}') for f in ('gen3.py', 'crops.py')}, doses=DOSES, cap=CAP, sec=time.time() - t00), open(f'{OUT}/DONE_{"_".join(ST_)}' + ('' if a.p2var == 'P2T,P2R' else '_' + a.p2var.replace(',', '_')) + '.json', 'w'), indent=1); log('ALL DONE')
