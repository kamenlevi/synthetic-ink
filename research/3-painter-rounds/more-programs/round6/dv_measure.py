"""lab diverse dv_measure.py: painted letters of the D build and of Round 2's U paint ON THE SAME BUILD, as per-letter view rows in lab variety's format (difftable.view_stats 1b560b63,
imported unchanged; shape rows on the own component; canon = variety.canon of the own component), for checks (c) TABLE v2.1 means and (d) the variety checker, and for the R-N calibration.
Pairs: pair i of batch k = z.paint.duo(default_rng([sm, 8686, k, i])), i = 0, 1 (MixB / MixD's own first two pair draws), both views. Arm U = dials off (dv.OFF: = Round 2 exactly), arm D = the dials file.

       dv_measure.py SIDE views DIALS.json TAG --k0 K0 --k1 K1 [--arms U,D]   -> out/VIEWS_<TAG>.json + _canon.npy (refuses if it exists)
SIDE = A (mirror, cell DVA1's build: R2.CELL 'P4A', HOSTS_P4M) or B (tonight, DVB4's build: R2.CELL 'P4B', HOSTS_P4v3). CPU, nice >= 15, <= 4 threads."""
import os, sys, json, time, argparse, hashlib, resource
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('PROXY_GB', '4')
LB = 'LABS/'; FA = 'LABS/first_painters/'; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{HERE}/out'; P4 = f'{FA}/data/teach/paris4'
sys.path[:0] = [HERE, f'{LB}/difftable', f'{LB}/variety']
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
COM = dict(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', items=f'{P4}/items', r10=f'{P4}/r2/R10.json')
SIDES = {'A': dict(cell='DVA1', kit=f'{P4}/kits/kit_P4A', hosts=f'{LB}/p4mirror/big/HOSTS_P4M.npz', cfile=f'{LB}/p4mirror/out/C_PUBF_M.json'),
         'B': dict(cell='DVB4', kit=f'{P4}/kits/kit_P4B', hosts=f'{P4}/g2/HOSTS_P4v3.npz', cfile=f'{P4}/podkit_g2b/g2/C_PUBF.json')}
SEED, CELL = 511, '0B'
import numpy as np, cv2
_argv = sys.argv; sys.argv = [sys.argv[0]]; import dv_run as DR; sys.argv = _argv
import dv, difftable as DT, variety as VA, train3arms11 as Q1
cv2.setNumThreads(4)
class Painter:
    def __init__(s, side, dials_file):
        Z = SIDES[side]; a = argparse.Namespace(**COM, kit=Z['kit'], hosts=Z['hosts'], cfile=Z['cfile']); s.side, s.cell = side, Z['cell']
        cg5, px, a2, run = DR.A.frozen(); DR.stem3.add(px, a2); cv2.setNumThreads(4); sp = json.load(open(a.split)); t = time.time()
        s.Don, s.dmd5 = DR.load_dials(dials_file, False, DR.CELLS[s.cell]['side']); s.z, s.F, s.info = DR.build(a, px, a2, CELL, SEED, sp, s.cell, dict(dv.OFF))
        s.pool = s.z.paint; s.ink = s.pool.ink_; s.px, s.X15 = px, DR.X15; s.sm = DR.M.ts(CELL, SEED); s.comp = np.asarray(s.ink.I)[:, 2]; nd = s.Don.get('Nd'); s.comp = s.comp if nd is None else np.r_[s.comp, dv.NEWID + np.arange(len(np.load(nd['path'])['meta']))]          # v7 Nd: ids of the added letters
        if s.Don.get('Rp'): s.comp = dv.NEWID + np.arange(100000)          # round 4 ladder: each donor letter is its own component
        md5f(DR.mcell.__file__) and None; print(f'build {time.time() - t:.0f} s; F {s.F}; RSS {rss():.1f} GB; info {s.info}', flush=True)
        J = json.load(open(VA.IDX)); s.place = {w['win']: w['place'] for w in J['windows']}
    def set(s, arm): s.info_dv = dv.install(s.pool, s.ink, s.px, s.X15, dict(dv.OFF) if arm == 'U' else s.Don)
    def pair(s, k, i):
        s.X15.LOG = []
        try: s.pool.duo(np.random.default_rng([s.sm, 8686, k, i])); E = s.X15.LOG
        finally: s.X15.LOG = None
        len(E) == 1 or sys.exit(f'pair ({k}, {i}) logged {len(E)} entries'); return E[0]
    def views(s, e, arm):
        ea, eb = np.asarray(e['ea'], bool), np.asarray(e['eb'], bool); la = np.full(ea.shape, 255, np.uint8); la[ea] = 1; la[eb] = 0; lb = np.full(ea.shape, 255, np.uint8); lb[eb] = 1; lb[ea] = 0
        NB = [k_ for k_, _ in e['NB']]; out = []; d = e['dv']
        for side, K, Do, u, l, s_, it, kk, tr, pp in (('a', e['Ka'], e['Ea'], e['ua'], la, e['s'], d['ia'], d['ka'], d['tra'], d['pa']), ('b', e['Kb'], e['Eb'], e['ub'], lb, e['sb'], d['jb'], d['kb'], d['trb'], d['pb'])):
            K = np.asarray(K, bool); o = DT.view_stats(e['B'], u, Do, K, l, np.asarray(e['box']), NB, int(s_) if s_ is not None else -1, Q1, DT.SurfE); o.pop('_prof', None)
            Kown = dv.own_comp(K); Kb_ = Kown[np.ix_(Kown.any(1), Kown.any(0))]
            o.update(arm=arm, view=side, host=str(e['w']), place=s.place.get(str(e['w']), str(e['w'])), item=int(it), comp=int(s.comp[int(it)]), sc=str(s.ink.sc[int(it)]), s4=int(s_), k=(None if kk is None else float(kk)),
                     tr=tr, pp=(None if pp is None else {q: v for q, v in pp.items() if q != 'gaps'} | dict(ngaps=len(pp['gaps']))), n_neigh=len(NB), _canon=VA.canon(Kown), _hash=hashlib.md5(np.packbits(Kb_).tobytes() + str(Kb_.shape).encode()).hexdigest())
            out.append(o)
        return out
def unit(P):
    """fe3_dv with Round 2's parameters == fe3 on logged Round 2 draws (Ea built as duo_fe2 builds it)"""
    X15 = P.X15; P.set('U'); n = 0
    for k in range(3):
        e = P.pair(90000 + k, 0)
        for K, D_, m, s_ in ((e['Ka'], None, e['ma'], e['s']),):
            pass
        # recompute view a's paint from the item's own change: Ea[:, ma] = e_item; the LOG keeps the change Da only, so re-draw the item through ink.use on the same stream
        r = np.random.default_rng([P.sm, 8686, 90000 + k, 0]); i, ei, _, _ = P.ink.use(r, False, X15.CM_FE2)
        if int(i) != int(e['i']): continue
        Ea = dv._E_of(ei, e['ma']); D1 = X15.fe3(e['B'], Ea, e['ma'], e['s'], e['Ka']); p0 = dict(A=tuple(X15.A_FE3), j=0, g=1.0, m=float(X15.M_FE2), z=0.0, gaps=[])
        D2 = dv.fe3_dv(e['B'], dv.k_of(Ea, e['ma'], X15), e['ma'], e['s'], e['Ka'], p0, X15)
        (np.array_equal(D1, D2) and np.array_equal(D1, e['Ea'])) or sys.exit(f'UNIT FAIL at {k}: fe3_dv != fe3 (max {np.abs(D1 - D2).max()}) or != logged'); n += 1
    print(f'UNIT fe3_dv(Round 2 parameters) == fe3 == logged change, bitwise: {n} letters PASS', flush=True)
GRIDS = [('X', ['core dose', 'dCV FINE s+1', 'dCV MIDDLE s+1', 'dCV FINE s+2', 'dCV MIDDLE s+2'], [dict(Xlam=v) for v in (0.5, 1.0, 2.0)]),
         ('T', ['dCV FINE s+1', 'dCV MIDDLE s+1', 'dCV FINE s+2', 'dCV MIDDLE s+2'], [dict(Tv=v, Tz=z) for v in (0.0, 0.1, 0.2) for z in (0.0, 0.1, 0.2, 0.4) if v or z]),
         ('E', [f'EDGE {b}' for b in ('<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11')], [dict(Eb=v) for v in (0.15, 0.3, 0.5)]),
         ('D', ['depth o=-1', 'depth o=+0', 'depth o=+1', 'depth o=+2', 'depth o=+3', 'depth o=+4'], [dict(Dc=c, Dq=q) for c in (None, 200.0, 50.0, 20.0) for q in (0.0, 0.1, 0.2, 0.3) if c is not None or q])]
WIDTH = dict(Xlam=1, Tv=1, Tz=1, Eb=1, Dq=1)
def width(d): return sum(v for k_, v in d.items() if k_ in WIDTH and v) + (0 if d.get('Dc') is None else 1.0 / d['Dc'])
RS = ('LABS/variety/out/REAL_SPREAD.json', 'db9f687d4b6feb65f234c8ccff83ccee')
def e4x(r):
    """the same row on the painter's own frame E4 (= s4), beside (the checker 13:1x)"""
    if r.startswith('depth o='): return VA._pf('depth', VA.OFFS.index(int(r.split('=')[1])), 'E4')
    if r.startswith('EDGE '): return VA._pf('edge', VA.BN.index(r[5:]), 'E4')
    if r == 'core dose': return VA._pf('dose', None, 'E4')
    i, b = int(r[-1]) - 1, ('FINE', 'MIDDLE').index(r.split()[1]); return lambda v: (np.nan if v.get('E4') is None or v['frames'].get('E4', -1) < 0 else float(np.asarray(v['E4']['dcv'], float)[i, b]))
def calib(P, base, k0, n, vmd5, half, side, tag):
    """R-N (PF0_DIVERSE 3): per dial, in order X, T, E, D, on top of the base (shapes + papyrus picked) and the dials already picked; bound = max(real hi, Round 2's painted SD).
    Round 2's SD: side A = REAL_SPREAD db9f687d rows[r].paint.U.sd (the U cells' brightness, E3 frame; T beside); side B = this build's own U draws (no filed Round 2 spread on P4A-side hosts; disclosed)."""
    vf = f'{LB}/variety/variety.py'; md5f(vf) == vmd5 and md5f(VA.__file__) == vmd5 or sys.exit(f'REFUSED: variety.py is not {vmd5}'); B = json.load(open(VA.BANDS))['rows'][half]; RW = {r[0]: r for r in VA.ROWS}
    md5f(RS[0]) == RS[1] or sys.exit('REFUSED: REAL_SPREAD changed'); RSJ = json.load(open(RS[0]))['rows']
    def sds(D, rows):
        P.Don = D; P.set('D' if D is not None else 'U'); V = [o for k in range(k0, k0 + n) for o in P.views(P.pair(k, 0), 'X')]
        if D is None: json.dump(dict(k0=k0, n=n, side=side, values={r: [RW[r][4](v) for v in V] for r in rows}, values_E4={r: [e4x(r)(v) for v in V] for r in rows}), open(f'{OUT}/CALIB_{tag}_U.json', 'w'), default=float)
        return ({r: VA.gstat('noisy', np.array([RW[r][4](v) for v in V], float), None) for r in rows}, {r: VA.gstat('noisy', np.array([e4x(r)(v) for v in V], float), None) for r in rows},
                float(np.mean([v['frames'].get('E3', -1) >= 0 and v.get('E3') is not None and v['E3']['dose'] == 0 for v in V])))
    allrows = sorted({r for _, rows, _ in GRIDS for r in rows}); su, su4, z0 = sds(None, allrows); umd5 = md5f(f'{OUT}/CALIB_{tag}_U.json'); print('U draws file', umd5, flush=True)
    r2 = {r: RSJ[r]['paint']['U']['sd'] for r in allrows} if side == 'A' else su; bound = {r: max(B[r]['hi'], r2[r]) for r in allrows}
    print('own U SD (E3)', {r: round(v, 4) for r, v in su.items()}, '\nRound 2 SD used', {r: round(v, 4) for r, v in r2.items()}, '\nbound', {r: round(v, 4) for r, v in bound.items()}, f'\nU zero-dose share on E3 {z0:.3f}', flush=True)
    picked = dict(base); log = []
    for name, rows, grid in GRIDS:
        ok = []
        for g in grid:
            D = dict(picked, **g); s_, s4_, zz = sds(D, rows); good = all(s_[r] <= bound[r] for r in rows); log.append(dict(dial=name, setting=g, sd=s_, sd_E4=s4_, zero_dose_E3=zz, within=good))
            print(name, g, {r: round(v, 4) for r, v in s_.items()}, 'E4', {r: round(v, 4) for r, v in s4_.items()}, 'WITHIN' if good else 'ABOVE', flush=True)
            if good: ok.append(g)
        best = max(ok, key=width) if ok else None
        if best: picked.update(best)
        print(f'PICK {name}: {best}', flush=True)
    return dict(U_draws_file=f'CALIB_{tag}_U.json', U_draws_md5=umd5, U_sd_own_E3=su, U_sd_own_E4=su4, U_zero_dose_E3=z0, round2_sd=r2, round2_sd_source=('REAL_SPREAD db9f687d paint.U' if side == 'A' else 'own U draws on the side B build'), real_spread_T={r: RSJ[r]['paint']['T']['sd'] for r in allrows},
                real_hi={r: B[r]['hi'] for r in allrows}, bound=bound, log=log, picked={k_: picked[k_] for k_ in ('Xlam', 'Tv', 'Tz', 'Eb', 'Dc', 'Dq')})
def main():
    p = argparse.ArgumentParser(); p.add_argument('side', choices=['A', 'B']); p.add_argument('cmd', choices=['smoke', 'views', 'calib']); p.add_argument('dials'); p.add_argument('tag', nargs='?')
    p.add_argument('--k0', type=int, default=0); p.add_argument('--k1', type=int, default=2); p.add_argument('--arms', default='U,D'); p.add_argument('--n', type=int, default=200); p.add_argument('--variety-md5'); a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.cmd in ('views', 'calib'):
        a.tag or sys.exit('no TAG'); f = f'{OUT}/VIEWS_{a.tag}' if a.cmd == 'views' else f'{OUT}/CALIB_{a.tag}'; os.path.exists(f + '.json') and sys.exit(f'{f}.json exists: one reading')
    t = time.time(); P = Painter(a.side, a.dials)
    if a.cmd == 'smoke':
        unit(P)
        for arm in ('U', 'D'):
            P.set(arm); print('install', arm, {q: v for q, v in P.info_dv.items() if q != 'dials'}, flush=True)
            for k in range(2):
                e = P.pair(90100 + k, 0); V = P.views(e, arm); print(f'SMOKE {arm} k {k}: host {e["w"]} item {e["i"]} dv {e["dv"]["ia"]},{e["dv"]["jb"]} tra {e["dv"]["tra"]} s {e["s"]},{e["sb"]} keys {len(V[0])} frames {V[0]["frames"]}; {time.time() - t:.0f} s', flush=True)
        print(f'peak RSS {rss():.1f} GB'); return
    if a.cmd == 'calib':
        a.variety_md5 or sys.exit('--variety-md5'); R = calib(P, P.Don, 100000, a.n, a.variety_md5, {'A': 'P4B', 'B': 'P4A'}[a.side], a.side, a.tag)
        R.update(side=a.side, base_dials_file=P.dmd5, k0=100000, n=a.n, code=dict(dv_measure=md5f(os.path.abspath(__file__))) | DR.code(), sec=time.time() - t)
        json.dump(R, open(f'{OUT}/CALIB_{a.tag}.json', 'w'), indent=1, default=float); print('CALIB', a.tag, md5f(f'{OUT}/CALIB_{a.tag}.json'), R['picked']); return
    arms = a.arms.split(','); V, Cn = [], []
    for arm in arms:
        P.set(arm)
        for k in range(a.k0, a.k1):
            for i in range(2):
                for o in P.views(P.pair(k, i), arm): o.update(k=k, pair=i); Cn.append(o.pop('_canon')); V.append(o)
            if k % 50 == 49: print(f'{arm} k {k + 1}: {len(V)} views; {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True)
    np.save(f + '_canon.npy', np.stack(Cn).astype(np.float32))
    J = dict(views=V, side=a.side, cell=P.cell, dials=P.Don, dials_file=P.dmd5, arms=arms, k0=a.k0, k1=a.k1, seed=SEED, sm=int(P.sm), F=P.F, code=dict(dv_measure=md5f(os.path.abspath(__file__))) | DR.code(), canon=md5f(f + '_canon.npy'), sec=time.time() - t)
    json.dump(J, open(f + '.json.tmp', 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else float(v) if isinstance(v, (np.floating, np.integer)) else str(v))); os.replace(f + '.json.tmp', f + '.json')
    print(f'VIEWS_{a.tag}.json {md5f(f + ".json")}; {len(V)} views; {time.time() - t:.0f} s; peak RSS {rss():.1f} GB', flush=True)
if __name__ == '__main__': main()
