"""
REF[k] = slot md5s (x and y) of PUBF-C's MixB.at(k), k < K, taken BEFORE any dial is installed. Then, each with the dial installed and removed again:
  (i)   IDENTITY: Dial(const 1) -> Phased(MixB).at(k) == REF[k], every slot, every k < K (byte-equal x and y).
  (ii)  BAND sanity (k < 20): band 0.8 1.2 -> slots 0-11 == REF; slots 12-15 differ in x for most batches; y (labels) == REF (brightness never moves a label); per-use factors in [0.8, 1.2].
  (iii) SWITCH sanity (k < 20, switch 10): modes const 1 / const 1.2 -> k < 10 == REF (all slots); k >= 10: slots 0-11 and all y == REF, slots 12-15 x differ.
  (iv)  REVERT: after uninstall, MixB.at(k) == REF for k < 5.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, NX]
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
F_MD5 = 'dc2cce0382a953c206605679209bc3e9'; md5f(f'{NX}/train3p4f.py') == F_MD5 or sys.exit('REFUSED: train3p4f.py is not dc2cce03')
import numpy as np, cv2
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4f as F; sys.argv = _argv
import dial_bright as DB
P4, X15, T3, A, M, L = F.P4, F.X15, F.T3, F.A, F.M, F.L
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
def slots(b): return [(h(b[0][j]), h(b[1][j])) for j in range(len(b[0]))]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'seed', 'out')]; p.add_argument('--k', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); s = int(a.seed); c = '0B'; K = a.k; t0 = time.time()
    cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); hr = F.remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    X15.MODE = 'FE3'; X15.F_FE3 = Fv = F.f_fe3('PUBFC', F.CF[0]); pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = F.strict(pp, DP); z = X15.MixB(real, X15.swapped(pp, ink, px, M.ts(c, s)), M.ts(c, s))
    REF = [slots(z.at(k)) for k in range(K)]; print('REF', K, round(time.time() - t0), 's', flush=True); O = dict(seed=s, k=K, F_FE3=Fv, hosts=F.HOSTS_MD5, strict_blank_removed=nbd)
    d = DB.Dial(X15, ink, Fv, s, ['const 1']); zi = d.install(z); bad = [k for k in range(K) if slots(zi.at(k)) != REF[k]]; d.uninstall()
    O['identity'] = dict(PASS=not bad, first_fails=bad[:20], uses_logged=len(d.rows), views=sorted({r['view'] for r in d.rows}), info=d.info()); print('IDENTITY', not bad, round(time.time() - t0), 's', flush=True)
    d = DB.Dial(X15, ink, Fv, s, ['band 0.8 1.2']); zb = d.install(z); B = [slots(zb.at(k)) for k in range(20)]; d.uninstall()
    O['band'] = dict(real_equal=all(B[k][:12] == REF[k][:12] for k in range(20)), y_equal=all([q[1] for q in B[k]] == [q[1] for q in REF[k]] for k in range(20)),
                     paint_x_differs=sum(any(B[k][j][0] != REF[k][j][0] for j in range(12, 16)) for k in range(20)), factors=[min(r['factor'] for r in d.rows), max(r['factor'] for r in d.rows)], uses=len(d.rows))
    O['band']['PASS'] = O['band']['real_equal'] and O['band']['y_equal'] and O['band']['paint_x_differs'] >= 15 and 0.8 <= O['band']['factors'][0] and O['band']['factors'][1] <= 1.2
    d = DB.Dial(X15, ink, Fv, s, ['const 1', 'const 1.2'], switch=10); zs = d.install(z); Sw = [slots(zs.at(k)) for k in range(20)]; d.uninstall()
    O['switch'] = dict(before_equal=all(Sw[k] == REF[k] for k in range(10)), after_real_y_equal=all(Sw[k][:12] == REF[k][:12] and [q[1] for q in Sw[k]] == [q[1] for q in REF[k]] for k in range(10, 20)),
                       after_paint_x_differs=sum(any(Sw[k][j][0] != REF[k][j][0] for j in range(12, 16)) for k in range(10, 20)), phases=sorted({(r['phase'], r['factor']) for r in d.rows}))
    O['switch']['PASS'] = O['switch']['before_equal'] and O['switch']['after_real_y_equal'] and O['switch']['after_paint_x_differs'] >= 8
    O['revert'] = dict(PASS=all(slots(z.at(k)) == REF[k] for k in range(5)) and X15.F_FE3 == Fv and 'use' not in vars(ink))
    O['PASS'] = all(O[q]['PASS'] for q in ('identity', 'band', 'switch', 'revert')); O['band_table_head'] = dict(list(DB.Dial(X15, ink, Fv, s, ['band 0.8 1.2']).table().items())[:10])
    O['code'] = {'check_bright.py': md5f(os.path.abspath(__file__)), 'dial_bright.py': md5f(f'{HERE}/dial_bright.py'), 'train3p4f.py': F_MD5}; O['sec'] = time.time() - t0
    json.dump(O, open(a.out + '.tmp', 'w'), indent=1, default=str); os.replace(a.out + '.tmp', a.out)
    print('CHECK_BRIGHT', 'PASS' if O['PASS'] else 'FAIL', {q: O[q]['PASS'] for q in ('identity', 'band', 'switch', 'revert')}, a.out, md5f(a.out), flush=True)
