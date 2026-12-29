"""lab readereye6 PF0 bridge (no new information): is0a_readereye2.py's scoring path with the T3 reader set re-scores T3__RP__1B__s131 on the first N RF hosts and must equal
out/RF__T3__RP__1B__s131.npz (READEREYE5, readereye2.py b8ea91a5) bitwise on every version (BARE, N2, MOVED_f, PLACM_f, OWN, OWNQ). Prints only max |d| and finite-pattern mismatches.
Also: the A3 loader's pins (a3_pins) and the 0A split guard (no_a3_train) on the RF host windows."""
import os, sys
os.environ.update(IS0A_SET='T3', RE_READERS='131', RE2_ARM='RF'); os.environ.setdefault('RE_THREADS', '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import is0a_readereye2 as Q
R, np, H, PH = Q.R, Q.np, Q.H, Q.PH
N = int(os.environ.get('IS0A_BRIDGE_N', '40'))
H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); todo = o[:280]; sub = todo[:N]
px, torch, P, nms, load_ = Q.setup_is0a(); PH.windows(P); H.T2.no_h1([P.names[int(z['w'][zi['ix'][i]])] for i in todo]); Q.no_a3_train(P, [int(z['w'][zi['ix'][i]]) for i in todo]); print('split guard: all 280 RF host windows are 0A test, none in / sharing a place with 0A training', flush=True)
Q.a3_pins(); print('A3 pins: RESULT_MAIN e0c03712 out_md5 == pinned .pt / .zip md5s == files on disk, stem3 2e1ba3f2: OK', flush=True)
nm = nms[0]; Rr = Q.per_reader2(px, torch, P, load_(nm), nm, z, K, zi, sub)
S0 = np.load(f'{R.OUT}/RF__{nm}.npz'); V0 = list(S0['vers']); V1 = list(R.VERS); V0 == V1 or sys.exit(f'versions differ {V0} {V1}')
for v in V1:
    a, b = Rr['SC'][V1.index(v)][sub], S0['SC'][V0.index(v)][sub]; fin = np.isfinite(a) == np.isfinite(b); d = np.abs(a - b)[np.isfinite(a) & np.isfinite(b)]
    print(f'BRIDGE {nm} {v}: {int(np.isfinite(a).sum())} of {N} hosts scored; largest |d| {d.max() if d.size else 0:.3g}; bitwise equal {int((d == 0).sum())} of {d.size}; finite-pattern mismatches {int((~fin).sum())}', flush=True)
