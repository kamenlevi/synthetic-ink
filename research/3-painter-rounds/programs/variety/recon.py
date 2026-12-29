"""lab variety recon.py: RECON (RECON_TASK.md 619ce37f; the test rulesf3cdc45 1): the label-based context share (lab variety) and (274c)'s ring share on the SAME painted letters, and what each counts.

BUILD AND DRAWS: lab c6's audit_c6.py 18074be3 World (imported unchanged; its train3c6 2b10a508 / c6dial fe209731 copies in c6/code), = train3p4r2 6dacd7bb build(..., 'T1R0') + dial, seed 511; pair i of batch k
  exactly as MixB draws it; k = 0..999, i = 0, 1 (4 000 letters), the draws of C6_C0 / C6_C1 check / C6T_C1 check. Passes: P_FE3 0 (= T and U: labels, outlines and the ring do not depend on F), 0.299 (C6T = C6's build
  at P_typ, train3c6t 4c104362), 0.505 (C6, P*); F_T for letters and neighbours. audit_c6.letters(..., dose=False, ring=True) gives, per view, (274c)'s two filed measures unchanged:
    ring        = c6def eae2c55c ring_ink: TEACHER ink map DP.T(w) >= 128 with every outline painted in that view (its full label K and every neighbour K) set to 255, canvas = K bbox +- 24 px clipped to the WINDOW,
                  outside dilate(K, 5x5), K = the FULL donor label (lab == 1, fragments included);
    basics      = BASICS rule (2): window label (paint pool, BEFORE (255f) strict) == 1 (> 0 and != 255) outside dilate(K, 5) in K bbox +- 24 clipped to the window, K full;  basics_rule1 = label > 0 (counts 255).
  Added here, per view, on the same e / nb:
    lb          = lab variety's filed context (difftable 1b560b63 view_stats' lines, other_ink / canvas imported): canvas = Kown bbox +- 24 clipped to the 160 px TILE; other ink = (box > 0) & (box != 255)
                  (box = the paint pool's window label AFTER strict) outside dilate(Kown, 5), | donor fragments (K & ~Kown) outside dilate(Kown), | every neighbour K outside dilate(Kown); Kown = K's largest 8-component.
    lb_nofrag   = the same with the full K as the letter (fragments are the letter's own, as the ring and BASICS take them).
    ring_frag   = ring_ink with Kown as the letter (fragments, painted 255 in the map, become other ink).
    frag        = the letter has fragment px (K & ~Kown) in canvas(Kown) outside dilate(Kown); frag_px; frag_paint = share of fragment px with |own paint D| > 0 on any layer; frag_lab1 = share labelled 1 in the view.
    paint_ctx   = brightness, not labels: any px in canvas(Kown) outside the letter's own support supp(Kown) (sd < 11) whose rendered value differs from the bare host (fragment and neighbour paint).
    box255      = canvas(Kown) holds window-label 255 px; lb_255 = lb with label 255 counted as ink (box > 0).
  IDENTITY CHECKS (else STOP): P 0 ring / basics shares = C6_C0's 0.089 / 0.089; P 0.299 ring = C6T_C1's 0.32025; P 0.505 ring = C6_C1 check's; lb at P 0, k < 600 = RESULT_VARIETY's arm-T ctx per view
  (PAINT_VARIETY shards, view by view). REAL (P4B, filed, no compute): BASICS d_K_other_ink finite (T_P4_VC_P4B cd2ef462) and c6def ring_ink (C6DEF_P4B 3ece1e30).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('PROXY_GB', '4')
import sys, json, time, glob, hashlib, argparse
LB = 'LABS/'; FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'; C6C = f'{LB}/c6/code'; HERE = f'{LB}/variety'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{C6C}/audit_c6.py': '18074be33a468b7be70e8970be49e7c4', f'{C6C}/train3c6.py': '2b10a50834c9365a51bc0eb4ed271364', f'{C6C}/c6dial.py': 'fe209731e053ca66d95b4d8b25dc95ba', f'{NX}/train3c6t.py': '4c1043623c77c89a4cd1b9b66024dab1',
       f'{LB}/difftable/difftable.py': '1b560b6327e3d17584551c0b7872dca0', f'{LB}/c6/out/C6_C0.json': None, f'{LB}/c6/out/C6_C1.json': None, f'{LB}/c6t/out/C6T_C1.json': None,
       f'{LB}/p4tune/out/C6DEF_P4B.json': '3ece1e3009f40c6dd4bdd097f1d571e2', f'{LB}/p4mirror/big/T_P4_VC_P4B.json': 'cd2ef46231bf393febfba976e37e91d3'}
for f_, m_ in PIN.items():
    if m_ and md5f(f_) != m_: sys.exit(f'REFUSED: {f_} is not {m_}')
sys.path[:0] = [C6C, NX, f'{LB}/difftable']
_argv = sys.argv; sys.argv = [sys.argv[0]]; import audit_c6 as AC; sys.argv = _argv
import difftable as DT
import numpy as np, cv2
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
cv2.setNumThreads(4)
ARGS = dict(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', kit=f'{FA}/data/teach/paris4/kits/kit_P4A',
            items=f'{FA}/data/teach/paris4/items', hosts=f'{LB}/p4mirror/big/HOSTS_P4M.npz', cfile=f'{LB}/p4mirror/out/C_PUBF_M.json', r10=f'{FA}/data/teach/paris4/r2/R10.json')
PASSES = (('T/U', 0.0), ('C6T', 0.299), ('C6', 0.505)); KS = range(0, 1000)
SMOKE = bool(os.environ.get('RECON_SMOKE'))          # code test only: k 90 000-90 001, output marked, identity checks skipped, numbers never read
if SMOKE: KS = range(90000, 90002)
D5 = np.ones((5, 5), np.uint8)
def dil(K): return cv2.dilate(np.asarray(K, np.uint8), D5).astype(bool)
def own_comp(K):
    nc, cc, st_, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); return cc == (1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))) if nc > 1 else K
def lb_of(box, Kl, extra, NBK):
    """view_stats' context lines with Kl as the letter: other_ink(box, Kl) | extra (outside dilate(Kl)) | neighbours outside dilate(Kl), in canvas(Kl)"""
    d = dil(Kl); oth = DT.other_ink(box, Kl) | (extra & ~d)
    for m_ in NBK: oth |= np.asarray(m_, bool) & ~d
    return bool((DT.canvas(Kl) & oth).any())
def measures(W, e, nb):
    rows = AC.letters(W, e, nb, dose=False, ring=True); i, w = int(e['i']), str(e['w']); ty, tx = int(W.ink.I[i][7]), int(W.ink.I[i][8]); T = W.t(w); Hh, Ww = T.shape
    y0, y1, x0, x1 = max(ty - 24, 0), min(ty + 184, Hh), max(tx - 24, 0), min(tx + 184, Ww); NBK = [np.asarray(n['K'], bool) for n in nb]; NK = np.zeros((160, 160), bool)
    for m_ in NBK: NK |= m_
    box = np.asarray(e['box']); B = np.asarray(e['B'], np.int16)
    ea, eb = np.asarray(e['ea'], bool), np.asarray(e['eb'], bool); la = np.full(ea.shape, 255, np.uint8); la[ea] = 1; la[eb] = 0; lb_ = np.full(ea.shape, 255, np.uint8); lb_[eb] = 1; lb_[ea] = 0
    for o, (K, Do, U, l) in zip(rows, ((e['Ka'], e['Ea'], e['ua'], la), (e['Kb'], e['Eb'], e['ub'], lb_))):
        K = np.asarray(K, bool); Ko = own_comp(K); Fr = K & ~Ko; cvo = DT.canvas(Ko); do_ = dil(Ko)
        o['lb'] = lb_of(box, Ko, Fr, NBK); o['lb_nofrag'] = lb_of(box, K, np.zeros_like(K), NBK)
        o['lb_255'] = bool((cvo & (((box > 0) & ~do_) | (Fr & ~do_) | (NK & ~do_))).any())
        fin = Fr & cvo & ~do_; o['frag'] = bool(fin.any()); o['frag_px'] = int(Fr.sum())
        P = np.abs(np.asarray(Do, np.float64)).sum(0) > 0; o['frag_paint'] = float(P[Fr].mean()) if Fr.any() else None; o['frag_lab1'] = float((l[Fr] == 1).mean()) if Fr.any() else None
        chg = (np.asarray(U, np.int16) != B).any(0); o['paint_ctx'] = bool((chg & cvo & ~AC.X15.supp(Ko)).any())          # supp = train3arms15's own (w_fe(K) > 0, sd < 11)
        o['box255'] = bool((cvo & (box == 255)).any()); o['box_vals'] = sorted(int(v) for v in np.unique(box[cvo]))[:8]
        sub = np.array(T[y0:y1, x0:x1]); pm = K | NK; sub[ty - y0:ty - y0 + 160, tx - x0:tx - x0 + 160][pm] = 255
        Kc, own = AC.placed(Ko, ty, tx, Hh, Ww); o['ring_frag'] = AC.CD.ring_ink(Kc, (own[0] - y0, own[1] - x0), sub, AC.CD.THETA)
        o['n_neigh'] = len(nb); o['host'] = w
    return rows
def summ(L, key):
    x = [o[key] for o in L if o[key] is not None]; pl = [o['place'] for o in L if o[key] is not None]; ci, npl = AC.place_ci(np.asarray(x, float), pl); return dict(share=float(np.mean(x)), place95=ci, n=len(x))
if __name__ == '__main__':
    out = sys.argv[1]; os.path.exists(out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); t0 = time.time()
    a = argparse.Namespace(**ARGS, todo='T1R0:511', steps=19200, dry=False); W = AC.World(a); print(f'build {time.time() - t0:.0f} s; F_T {W.F:.6f}', flush=True)
    W.selfcheck() or sys.exit('STOP: self-check'); R = {}; KEYS = ('ring', 'basics', 'basics_rule1', 'lb', 'lb_nofrag', 'lb_255', 'ring_frag', 'frag', 'paint_ctx', 'box255')
    for arm, P in PASSES:
        W.dial(P, W.F, W.F); L = []
        for k in KS:
            for i in range(2):
                e, nb, _ = W.pair(k, i)
                for o in measures(W, e, nb): o.update(k=k, pair=i); L.append(o)
        R[arm] = dict(P_FE3=P, letters=len(L), **{q: summ(L, q) for q in KEYS}, frag_paint=summ(L, 'frag_paint'), frag_lab1=summ(L, 'frag_lab1'),
                      lb_given_frag=summ([o for o in L if o['frag']], 'lb'), lb_given_nofrag=summ([o for o in L if not o['frag']], 'lb'), ring_given_frag=summ([o for o in L if o['frag']], 'ring'),
                      neigh_share=float(np.mean([o['n_neigh'] > 0 for o in L])), box_vals=sorted({v for o in L for v in o['box_vals']}), table_lb_vs_ring=dict(both=int(sum(o['lb'] and o['ring'] for o in L)), lb_only=int(sum(o['lb'] and not o['ring'] for o in L)), ring_only=int(sum(o['ring'] and not o['lb'] for o in L)), neither=int(sum(not o['lb'] and not o['ring'] for o in L))))
        R[arm]['_views'] = [{q: o[q] for q in ('k', 'pair', 'view', 'place', 'item', 'lb', 'ring', 'frag', 'lb_nofrag', 'ring_frag', 'paint_ctx', 'box255', 'frag_px', 'frag_paint', 'n_neigh')} for o in L]
        print(arm, P, {q: round(R[arm][q]['share'], 4) for q in KEYS}, 'frag_paint', round(R[arm]['frag_paint']['share'], 4), f'{time.time() - t0:.0f} s', flush=True)
    # identity checks against the filed audits and against RESULT_VARIETY's arm-T views
    c0 = json.load(open(f'{LB}/c6/out/C6_C0.json'))['c0']; c1 = json.load(open(f'{LB}/c6/out/C6_C1.json')); c6t = json.load(open(f'{LB}/c6t/out/C6T_C1.json'))['check']
    c1r = c1.get('check', {}).get('ring') if isinstance(c1.get('check'), dict) else None
    ID = dict(T_ring=(R['T/U']['ring']['share'], c0['ring']), T_basics=(R['T/U']['basics']['share'], c0['basics']), C6T_ring=(R['C6T']['ring']['share'], c6t['ring']), C6_ring=(R['C6']['ring']['share'], c1r))
    ok = all(abs(a_ - b_) < 1e-9 for a_, b_ in ID.values() if b_ is not None) and not SMOKE
    V = [v for f in sorted(glob.glob(f'{HERE}/out/PAINT_VARIETY_k*_*.json')) for v in json.load(open(f))['views'] if v['arm'] == 'T']; Vm = {(v['k'], v['pair'], v['view']): v['ctx'] for v in V}
    mine = {(o['k'], o['pair'], o['view']): float(o['lb']) for o in R['T/U']['_views'] if o['k'] < 600}; same = sum(abs(Vm[q] - mine[q]) < 1e-12 for q in mine); ID['variety_T_ctx_views_equal'] = (same, len(mine))
    ok = ok and same == len(mine) == len(Vm)
    real_T = json.load(open(f'{LB}/p4mirror/big/T_P4_VC_P4B.json'))['basics']; cd = json.load(open(f'{LB}/p4tune/out/C6DEF_P4B.json'))['all']
    REAL = dict(n=len(real_T), basics_label_share=float(np.mean([np.isfinite(o['d_K_other_ink']) for o in real_T])), ring_ink_share=cd['ring_ink'], c6def_basics=cd['basics'], c6def_table=cd['table'], frag='n/a: a real letter is one component (cg5 L75 & papyrus); no donor label')
    J = dict(tool='recon.py', SMOKE=SMOKE, code=md5f(os.path.abspath(__file__)), pins={os.path.basename(f): (m or md5f(f)) for f, m in PIN.items()}, ks=[KS.start, KS.stop], passes=PASSES, real_P4B=REAL, arms=R, identity=ID, identity_PASS=bool(ok), sec=time.time() - t0)
    json.dump(J, open(out + '.tmp', 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)); os.replace(out + '.tmp', out)
    print('IDENTITY', 'PASS' if ok else 'FAIL', ID, flush=True); print('RECON', out, md5f(out), f'{time.time() - t0:.0f} s', flush=True)
