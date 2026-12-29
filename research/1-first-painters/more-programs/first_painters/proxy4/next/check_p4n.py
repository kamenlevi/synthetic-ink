"""
Built ONCE, in train3p4n.build's order: world, PUB's RP pool, the P4 world; then REFERENCES taken BEFORE any paint pool exists (so an in-place label edit by strict() would show):
  PUB[k]   = PUB's RP batch (real slots 0-7, blank 8-15);   PUB40[k] = train3p40's Union40 batch (train3p4n.pub40 = train3p40's own lines).
Then the host remap, PUBF-C's F_FE3, the paint pool + strict, and: C1[k] = train3arms15.MixB (= PUBF-C's batch); C2 / CMOST = train3p4n.MixD; CP40 = MixB over the SAME Union40 object.
IDENTITY (every k, per slot, byte-equal arrays x and y):
  (i)   MixD(8, 4, 2)[k] == C1[k] (the re-typed pair lines);           (ii)  C1[0:12] == PUB[0:12] (re-check of AUDIT_v4's PUB line, now for all K);
  (iii) C2[0:12] == C1[0:12], C2[12:14] == PUB[12:14], C2[14:18] == C1[12:16];   (iv) CMOST[0:2] == PUB[0:2], CMOST[2:6] == PUB[8:12], CMOST[6:10] == C1[12:16];
  (v)   CP40[0:12] == PUB40[0:12] (taken before the paint pool existed), CP40[12:16] == C1[12:16].
SHARES per arm over the K batches (labelled px only): painted ink px / all ink px (y == 1) = the paint share ((256a) 4: base 8.4 %); painted / all crops; blank crops / all crops.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4n as N; sys.argv = _argv
FL, P4, X, X15, T3, A, C, M, L, stem3, CF = N.FL, N.P4, N.X, N.X15, N.T3, N.A, N.C, N.M, N.L, N.stem3, N.CF
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
def slots(b): return [(h(b[0][j]), h(b[1][j])) for j in range(len(b[0]))]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts', 'json_out')]; p.add_argument('--k', type=int, default=200); p.add_argument('--cfile', default=CF[0]); a = p.parse_args()
    os.path.exists(a.json_out) and sys.exit('REFUSED: output exists'); md5f(a.cfile) == CF[1] or sys.exit('REFUSED: not C_PUBF 1461f236')
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split)); s = int(a.todo.split(':')[1]); c = '0B'; assert s in P4.SEEDS; a.arm = 'CHECK'; t0 = time.time(); K = a.k
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None); DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s)
    PUB = [slots(real.at(k)) for k in range(K)]; print('PUB refs', K, round(time.time() - t0), 's', flush=True)
    u40, info40 = N.pub40(a, px, a2, c, s, real, DP, TUP, WP, srcP); PUB40 = [slots(u40.at(k)) for k in range(K)]; print('PUB40 refs', K, info40['letters'], 'letters', round(time.time() - t0), 's', flush=True)
    hr = FL.remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    X15.MODE = 'FE3'; X15.F_FE3 = F = FL.f_fe3('PUBFC', a.cfile); pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = FL.strict(pp, DP); sm = M.ts(c, s); paint = X15.swapped(pp, ink, px, sm)
    Z = dict(C1=X15.MixB(real, paint, sm), D842=N.MixD(real, paint, sm, 8, 4, 2), C2=N.MixD(real, paint, sm, *N.LAYOUT['C2']), CMOST=N.MixD(real, paint, sm, *N.LAYOUT['CMOST']), CP40=X15.MixB(u40, paint, sm))
    PAINTED = dict(C1=range(12, 16), C2=range(14, 22), CMOST=range(6, 16), CP40=range(12, 16)); BLANK = dict(C1=range(8, 12), C2=range(8, 14), CMOST=range(2, 6), CP40=range(8, 12))
    fail = {q: [] for q in ('i', 'ii', 'iii', 'iv', 'v')}; px_ink = {q: [0, 0] for q in PAINTED}; shapes = {}
    def chk(q, k, ok, what):
        if not ok and len(fail[q]) < 20: fail[q].append(dict(k=k, what=what))
        return ok
    for k in range(K):
        B = {q: z.at(k) for q, z in Z.items()}; S_ = {q: slots(b) for q, b in B.items()}; shapes = {q: list(b[0].shape) for q, b in B.items()}
        chk('i', k, S_['D842'] == S_['C1'], 'MixD(8,4,2) != C1'); chk('ii', k, S_['C1'][0:12] == PUB[k][0:12], 'C1[0:12] != PUB')
        chk('iii', k, S_['C2'][0:12] == S_['C1'][0:12] and S_['C2'][12:14] == PUB[k][12:14] and S_['C2'][14:18] == S_['C1'][12:16], 'C2 slot map')
        chk('iv', k, S_['CMOST'][0:2] == PUB[k][0:2] and S_['CMOST'][2:6] == PUB[k][8:12] and S_['CMOST'][6:10] == S_['C1'][12:16], 'CMOST slot map')
        chk('v', k, S_['CP40'][0:12] == PUB40[k][0:12] and S_['CP40'][12:16] == S_['C1'][12:16], 'CP40 slot map')
        for q in PAINTED:
            y = np.asarray(B[q][1]); ink1 = (y == 1).reshape(len(y), -1).sum(1); px_ink[q][0] += int(ink1[list(PAINTED[q])].sum()); px_ink[q][1] += int(ink1.sum())
        if k % 20 == 0: print('k', k, {q: len(v) for q, v in fail.items()}, round(time.time() - t0), 's', flush=True)
    n = {q: shapes[q][0] for q in PAINTED}
    O = dict(rule='(256a) 4 / (256b); train3p4n identity + paint shares', seed=s, k=K, F_FE3=F, strict_blank_removed=nbd, hosts=FL.HOSTS_MD5, c_file=CF[1], info40=info40, host_windows=hr['host_windows'], shapes=shapes,
             identity={q: dict(pass_=not v, first_fails=v) for q, v in fail.items()}, PASS=all(not v for v in fail.values()),
             paint_share_of_ink_px={q: dict(painted=v[0], all=v[1], share=v[0] / v[1] if v[1] else None) for q, v in px_ink.items()},
             crops={q: dict(n=n[q], painted=len(PAINTED[q]), blank=len(BLANK[q]), real=n[q] - len(PAINTED[q]) - len(BLANK[q]), painted_share=len(PAINTED[q]) / n[q], blank_share=len(BLANK[q]) / n[q]) for q in PAINTED},
             code={'check_p4n.py': md5f(os.path.abspath(__file__))} | N.code(), sec=time.time() - t0)
    json.dump(O, open(a.json_out + '.tmp', 'w'), indent=1); os.replace(a.json_out + '.tmp', a.json_out)
    print('CHECK', 'PASS' if O['PASS'] else 'FAIL', {q: v['pass_'] for q, v in O['identity'].items()}, {q: round(v['share'], 4) for q, v in O['paint_share_of_ink_px'].items()}, a.json_out, md5f(a.json_out), flush=True)
