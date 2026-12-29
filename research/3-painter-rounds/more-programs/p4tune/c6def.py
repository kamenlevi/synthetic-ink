"""
QUESTION: does a PAINT-AWARE ring measure (an ink map in, not labels), with BASICS' geometry, reproduce BASICS' real ring on the real P4B letters when given the teacher's ink map?
THE MEASURE (ring_ink, written here, independent of basics.py): for a letter K (bool, its bbox) placed at window position own = (y0, x0) of K's bbox, canvas = K's bbox +- 24 px clipped to the window;
  ring = 1 iff the ink map >= THETA anywhere on the canvas outside dilate(K, 5x5 square) (BASICS' kernel). THETA = 128 (the teacher's ink rule: methodB VC ink = t >= 128). Own site only (paint has no NEAR sites).
REFERENCE: BASICS' own real() (basics.py 9ab417d2, unchanged) on the same letters, as methodB bcf84ffc's 'targets VC P4B' runs it: methodB's View(P4B windows, 'VC') and table() (imported unchanged), then
  run_targets' adapter lines with its tr2 output dir moved into p4tune/big (nothing written outside p4tune). BASICS' ring = d_K_other_ink finite (label > 0 outside dilate(K, 5) on its common canvas over own + NEAR sites).
PREREQUISITE (else STOP, no gate read): this run's BASICS list equals the filed big/T_P4_VC_P4B.json cd2ef462 (p4mirror; the source of C_PUBF_M's 0.450) row for row: same count, same (w, place), s within 1e-6, and the
  same d_K_other_ink finiteness.
GATE ((269) 3 (a), fixed here before the run): |share(ring_ink) - share(BASICS)| <= 0.03 on (i) all P4B letters and (ii) the 40-letter C sample (C_PUBF_M 961b7e80's rows). Both must pass.
Reported, no gate: per-letter agreement (2 x 2 table), THETA = 64 beside, and why disagreements arise (canvas: BASICS' common canvas vs own-site canvas).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
os.environ['FE3HOST_THREADS'] = '4'
import sys, json, time, hashlib
LB = 'LABS/'; HERE = os.path.dirname(os.path.abspath(__file__)); FH = f'{LB}/fe3host'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
TFILE, CFILE = f'{LB}/p4mirror/big/T_P4_VC_P4B.json', f'{LB}/p4mirror/out/C_PUBF_M.json'
PIN = {f'{FH}/methodB.py': 'bcf84ffc2c3a05ca441e41df45c4304d', f'{LB}/basics/basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', TFILE: 'cd2ef46231bf393febfba976e37e91d3', CFILE: '961b7e800153699b4f2927e23072c677'}
THETA, BESIDE, MRG = 128, 64, 24
def ring_ink(K, own, ink, theta):
    """the paint-aware ring: K bool (its bbox), own = K bbox's top-left in the window, ink = the window's ink map; canvas = bbox +- 24 clipped to the window; ink >= theta outside dilate(K, 5)"""
    import numpy as np, cv2
    H, W = ink.shape; y0, x0 = own[0] - MRG, own[1] - MRG; Kf = np.zeros((K.shape[0] + 2 * MRG, K.shape[1] + 2 * MRG), bool); Kf[MRG:MRG + K.shape[0], MRG:MRG + K.shape[1]] = K
    a, b, c, d = max(0, -y0), min(Kf.shape[0], H - y0), max(0, -x0), min(Kf.shape[1], W - x0); Kc = Kf[a:b, c:d]; I = np.asarray(ink[y0 + a:y0 + b, x0 + c:x0 + d])
    oth = (I >= theta) & ~cv2.dilate(Kc.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); return bool(oth.any())
if __name__ == '__main__':
    out = sys.argv[1]; os.path.exists(out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    for f_, m_ in PIN.items():
        if md5f(f_) != m_: sys.exit(f'REFUSED: {f_} is not {m_}')
    sys.path[:0] = [FH]; import numpy as np
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import methodB as MBd; sys.argv = _argv
    MBd.pins(True); t0 = time.time(); px = MBd.E.A.frozen()[1]; W = MBd.windows('P4B'); V = MBd.View(W, 'VC'); z, K, C, drop = MBd.table(px, V); print('table', len(K), 'letters', C, drop, round(time.time() - t0), 's', flush=True)
    d = f'{HERE}/../big/c6def_tr2view'; os.makedirs(d, exist_ok=True); np.savez(f'{d}/TR2_i.npz', l4=z['l4']); T2, BS = MBd.T2, MBd.BS          # run_targets' adapter lines, output dir inside p4tune
    T2.load_letters = lambda which, md5=None: (which == 'i' or sys.exit('adapter: unexpected load_letters call')) and (z, K); T2.OUT = d; T2.cg5.Pack = lambda *a, **k: V; T2.no_h1 = lambda names: (len(set(names)), 0)
    Lb, db = BS.real(); print('BASICS real', len(Lb), db, round(time.time() - t0), 's', flush=True)
    TB = json.load(open(TFILE))['basics']; fin = lambda o: o.get('d_K_other_ink') is not None and np.isfinite(float(o['d_K_other_ink']))
    pre = len(Lb) == len(TB) and all(int(a['w']) == int(b['w']) and str(a['place']) == str(b['place']) and abs(float(a['s']) - float(b['s'])) < 1e-6 and fin(a) == fin(b) for a, b in zip(Lb, TB))
    pre or sys.exit(f'STOP: this run\'s BASICS list differs from the filed T_P4_VC_P4B ({len(Lb)} vs {len(TB)} rows); no gate read')
    sel = np.isfinite(z['l4']); rows = []          # BASICS' own iteration order and keep rule (basics.real L137-147), to align ring_ink with Lb row for row
    for w in sorted(set(z['w'][sel].tolist())):
        H, Wd = V.sv[w].shape[1], V.sv[w].shape[2]
        for q in np.flatnonzero(sel & (z['w'] == w)):
            k = K[q]; own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
            def uncut(p): oy, ox = p[0] - MRG, p[1] - MRG; return max(0, -oy) <= MRG and min(k.shape[0] + 2 * MRG, H - oy) >= MRG + k.shape[0] and max(0, -ox) <= MRG and min(k.shape[1] + 2 * MRG, Wd - ox) >= MRG + k.shape[1]
            if not uncut(own) or not [p for p in near if uncut(p)]: continue
            rows.append((int(w), int(q), own))
    len(rows) == len(Lb) or sys.exit(f'STOP: alignment {len(rows)} vs {len(Lb)}')
    all(abs(float(z['surf'][q]) - float(o['s'])) < 1e-9 and int(w) == int(o['w']) for (w, q, _), o in zip(rows, Lb)) or sys.exit('STOP: alignment (w, s) differs')
    rb = np.array([fin(o) for o in Lb]); ri = np.array([ring_ink(K[q], own, V.t[w], THETA) for w, q, own in rows]); r64 = np.array([ring_ink(K[q], own, V.t[w], BESIDE) for w, q, own in rows])
    CS = [int(l['row']) for l in json.load(open(CFILE))['sample']['letters']]; len(CS) == 40 or sys.exit('STOP: C sample is not 40 rows'); cs = np.zeros(len(rb), bool); cs[CS] = True
    def part(m): return dict(n=int(m.sum()), basics=float(rb[m].mean()), ring_ink=float(ri[m].mean()), diff=float(ri[m].mean() - rb[m].mean()), PASS=bool(abs(ri[m].mean() - rb[m].mean()) <= 0.03),
                             table=dict(both=int((rb & ri & m).sum()), basics_only=int((rb & ~ri & m).sum()), ink_only=int((~rb & ri & m).sum()), neither=int((~rb & ~ri & m).sum())), theta64=float(r64[m].mean()))
    allm = np.ones(len(rb), bool); O = dict(tool='c6def.py', filed='(269) b383b180 3 (a)', theta=THETA, margin=MRG, kernel='5x5 square', prerequisite_PASS=pre, letters=len(rb), all=part(allm), C40=part(cs),
                                          c_file_G6=json.load(open(CFILE))['C']['G6'], code={'c6def.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()}, sec=time.time() - t0)
    O['PASS'] = O['all']['PASS'] and O['C40']['PASS']
    json.dump(O, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out)
    print('C6DEF', 'PASS' if O['PASS'] else 'FAIL', 'all', round(O['all']['basics'], 4), round(O['all']['ring_ink'], 4), 'C40', round(O['C40']['basics'], 4), round(O['C40']['ring_ink'], 4), out, md5f(out), flush=True)
