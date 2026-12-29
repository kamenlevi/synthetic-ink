"""
WHAT IT MEASURES: the paint ACTUALLY DRAWN in the painted slots of the trainer's own batch object z (z.at(k), k = 0..K-1), through train3arms15's LOG hook (one entry per swap pair: host tile B, rendered
  tiles ua / ub, outlines Ka / Kb, FE3 surfaces s / sb, window label box, host window w, item i). Each pair gives two painted letters (view a: Ka on ua; view b: Kb on ub). Per painted letter:
  dose (G8)  = basics.py 9ab417d2 dose(R, B, CORE, r), unchanged: mean over layers r+1, r+2 of log mean(R) - log mean(B) over CORE = din > 4 (basics.geo), r = the view's FE3 surface (nan if r < 0);
               paint vs its own bare host, as basics.syn_view (lab basics' synthetic definition).
  shape (G5) = basics.shape_stats(K) (area = shape[0]; bbox, components, angle, stroke width reported).
  context (G6) = the painter lab's filed paint-context measure, measure_ctxq_frag.py c460075f (the q_frag that (202) matched to .44), its lines copied: main = largest 8-connected part of K; fragments = K - main;
               context = host real ink (box > 0, != 255) outside main dilated 5 x 5, outside K, inside canvas(main) (K's bbox +- 24 px), OR any fragment pixel.
  depth rows (G9, reported only): prof = log mean(R) - log mean(B) over K per layer 0..16, E4 = r.
  Estimators: meas_targets.py a041169f targets(), unchanged, on these rows with place = the host window (scroll tag 'PAINT'); G6 = share of letters with context. Per-letter dose quartiles (25 / 50 / 75 %) beside.
  Paint share of ink-labelled px over the K batches: painted slots' (y == 1) px / all (y == 1) px.
GATES (fixed here, before any number; (259) 4 (3)): G6 |v - target| <= 0.03; G8 |v / target - 1| <= 0.05; quartiles (C6SD only) |q / target_q - 1| <= 0.10 each. G5 reported, no gate.

  PUBF-M0: G8 within 5 % of M0's 0.11016, G6 within 0.03 of M0's 198/449; PUBF-C: G8 within 5 % of C_PUBF's G8 (1461f236), G6 within 0.03 of 198/449 (PUBF-C does not move G6). Any miss -> report the gap, stop.

Importable: rows, share = draw(z, X15, K, painted, npairs); S = summary(rows); gate(S, target, quart=None)."""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
LB = 'LABS/'; NX = 'LABS/first_painters/code/proxy4/next'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{LB}/basics/basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', f'{LB}/fe3host/meas_targets.py': 'a041169f267119a30e0a7c1dbb9e1fe3', f'{NX}/measure_ctxq_frag.py': 'c460075f3b56b3784738976992c59cdb'}
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path[:0] = [NX, f'{LB}/basics', f'{LB}/fe3host']
import numpy as np, cv2
import basics as BS
import meas_targets as MT
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'      # basics sets 4 at import; this tool keeps 1
cv2.setNumThreads(1)
TOL = dict(G6=0.03, G8=0.05, Q=0.10)
M0 = {'G5': 1380.5114741012742, 'G6': 198 / 449, 'G8': 0.11015919997499535}
CTX_M = 24
def canvas(K):
    """= train3arms15.canvas (K's bbox +- 24 px on the tile), re-typed"""
    ys, xs = np.nonzero(K); c = np.zeros(K.shape, bool); c[max(ys.min() - CTX_M, 0):ys.max() + CTX_M + 1, max(xs.min() - CTX_M, 0):xs.max() + CTX_M + 1] = True; return c
def context(K, box):
    """measure_ctxq_frag c460075f's per-view lines: (host context, has fragments)"""
    nl, lab, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); mi = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); main = lab == mi; fr = K & ~main
    host = bool((((box > 0) & (box != 255)) & ~cv2.dilate(main.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~K & canvas(main)).any()); return host, bool(fr.any()), nl - 1
def view(B, R, K, r, box):
    K = np.asarray(K, bool); Bf = np.asarray(B, np.float64); Rf = np.asarray(R, np.float64); din, dout, sd, C = BS.geo(K); host, frag, parts = context(K, np.asarray(box))
    dz = BS.dose(Rf, Bf, C, int(r)) if r >= 0 else np.nan
    prof = [BS.lm(Rf, z, K) - BS.lm(Bf, z, K) for z in range(Rf.shape[0])] if K.any() else [np.nan] * Rf.shape[0]
    return dict(dose=None if not np.isfinite(dz) else float(dz), shape=BS.shape_stats(K), core_px=int(C.sum()), ctx=bool(host or frag), ctx_host=host, ctx_frag=frag, parts=int(parts), r=int(r), prof=prof)
def draw(z, X15, K, painted, npairs, k0=0):
    """z.at(k) for k in k0..k0+K-1 with X15.LOG on; -> per-letter rows and the paint share of ink px. Asserts npairs LOG entries per batch."""
    rows, pi, ai = [], 0, 0
    for k in range(k0, k0 + K):
        X15.LOG = []; Xb, Yb = z.at(k); E = X15.LOG; X15.LOG = None
        len(E) == npairs or sys.exit(f'REFUSED: batch {k} logged {len(E)} pairs, expected {npairs}')
        y = np.asarray(Yb); ink1 = (y == 1).reshape(len(y), -1).sum(1); pi += int(ink1[list(painted)].sum()); ai += int(ink1.sum())
        for p, e in enumerate(E):
            for v, Kx, Rx, rx in (('a', e['Ka'], e['ua'], e['s']), ('b', e['Kb'], e['ub'], e['sb'])):
                o = view(e['B'], Rx, Kx, rx, e['box']); o.update(k=k, pair=p, view=v, place=str(e['w']), item=int(e['i']), partner=int(e['key'][0])); rows.append(o)
    return rows, dict(painted_ink_px=pi, all_ink_px=ai, share=pi / ai if ai else None)
def summary(rows):
    Rb = [dict(place=o['place'], scroll='PAINT', shape=o['shape'], dose=o['dose'], d_K_other_ink=1.0 if o['ctx'] else None) for o in rows]
    Rd = [dict(place=o['place'], prof=o['prof'], E4=o['r'] if o['r'] >= 0 else None) for o in rows]
    T = MT.targets(dict(basics=Rb, depth=Rd)); d = np.array([o['dose'] for o in rows if o['dose'] is not None], float); a = np.array([o['shape'][0] for o in rows], float)
    sh = np.array([o['shape'] for o in rows], float)
    return dict(n_letters=len(rows), n_dose=int(len(d)), n_places=T['n_places'], G5=T['G5']['v'], G6=T['G6']['v'], G8=T['G8']['v'], G5_ci95=T['G5']['ci95'], G6_ci95=T['G6']['ci95'], G8_ci95=T['G8']['ci95'],
                G8_letter_mean=float(d.mean()), G8_quartiles=[float(np.percentile(d, q)) for q in (25, 50, 75)], G5_letter_mean=float(a.mean()), G5_quartiles=[float(np.percentile(a, q)) for q in (25, 50, 75)],
                ctx_host=float(np.mean([o['ctx_host'] for o in rows])), ctx_frag=float(np.mean([o['ctx_frag'] for o in rows])),
                outline=dict(bbox_h=float(np.nanmean(sh[:, 1])), bbox_w=float(np.nanmean(sh[:, 2])), parts=float(np.nanmean(sh[:, 3])), width=float(np.nanmean(sh[:, 5]))),
                G9={k: T['G9'][k]['v'] for k in ('-1', '+0', '+1', '+2')}, G9_sum=T['G9']['sum']['v'])
def gate(S, target, quart=None):
    """target: dict with G6 / G8 (G5 not gated); quart: target per-letter dose quartiles (C6SD only). -> dict of PASS / FAIL with numbers"""
    o = {}
    if 'G6' in target: o['G6'] = dict(v=S['G6'], target=target['G6'], diff=S['G6'] - target['G6'], tol=TOL['G6'], PASS=abs(S['G6'] - target['G6']) <= TOL['G6'])
    if 'G8' in target: o['G8'] = dict(v=S['G8'], target=target['G8'], rel=S['G8'] / target['G8'] - 1, tol=TOL['G8'], PASS=abs(S['G8'] / target['G8'] - 1) <= TOL['G8'])
    if quart is not None: rq = [a / b - 1 for a, b in zip(S['G8_quartiles'], quart)]; o['Q'] = dict(v=S['G8_quartiles'], target=list(quart), rel=rq, tol=TOL['Q'], PASS=all(abs(x) <= TOL['Q'] for x in rq))
    o['PASS'] = all(v['PASS'] for v in o.values()); return o
def code(): return {'audit_p4t.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()}
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'todo', 'out')]; p.add_argument('--k', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    F_MD5 = 'dc2cce0382a953c206605679209bc3e9'; md5f(f'{NX}/train3p4f.py') == F_MD5 or sys.exit('REFUSED: train3p4f.py is not dc2cce03')
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4f as F; sys.argv = _argv
    P4, X15, T3, A, M, L = F.P4, F.X15, F.T3, F.A, F.M, F.L
    arm, s = a.todo.split(':'); s = int(s); c = '0B'; arm in F.ARMS and s in P4.SEEDS or sys.exit('REFUSED: arm / seed'); t0 = time.time()
    cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); sp = json.load(open(a.split))
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                          # train3p4f's own lines, in its order
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); hr = F.remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    X15.MODE = 'FE3'; X15.F_FE3 = Fv = F.f_fe3(arm, F.CF[0]); pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = F.strict(pp, DP); z = X15.MixB(real, X15.swapped(pp, ink, px, M.ts(c, s)), M.ts(c, s))
    print('built', arm, s, 'F_FE3', round(Fv, 6), round(time.time() - t0), 's', flush=True)
    rows, share = draw(z, X15, a.k, range(12, 16), 2); S = summary(rows)
    tgt = dict(G6=M0['G6'], G8=M0['G8'] if arm == 'PUBFM0' else json.load(open(F.CF[0]))['C']['G8']); G = gate(S, tgt)
    O = dict(tool='audit_p4t', mode='validation (train3p4f cell)', arm=arm, seed=s, k=a.k, F_FE3=Fv, hosts=F.HOSTS_MD5, strict_blank_removed=nbd, summary=S, paint_share=share, target=tgt, gate=G, code=code() | {'train3p4f.py': F_MD5},
             rows=[{k_: v for k_, v in o.items() if k_ != 'prof'} for o in rows], sec=time.time() - t0)
    json.dump(O, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
    print('AUDIT', arm, s, 'G5', round(S['G5'], 1), 'G6', round(S['G6'], 4), 'G8', round(S['G8'], 5), 'q', [round(x, 4) for x in S['G8_quartiles']], 'share', round(share['share'], 4), 'GATE', 'PASS' if G['PASS'] else 'FAIL', {k_: v['PASS'] for k_, v in G.items() if k_ != 'PASS'}, a.out, flush=True)
