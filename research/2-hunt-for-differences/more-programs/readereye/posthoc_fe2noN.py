"""post-hoc, beside, no word (the judge's FE2-noN item; FE2-noN = pass R2, no neighbours in this harness): R'(FE2-noN), R'(FE2-noN) - R'(FE2) (= 0 by identity), R'(FE3) - R'(FE2-noN),
joint place bootstrap (d1_lines.draws, 4000, seed 196, 95 %) on SCORE, hosts finite for FE2, FE3 and MOVED - PLACM. Reads already-read files only."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import d1_lines as D
L = D.L; np = L.np
Z2, _ = L.load('R2'); Z3, _ = L.load('R3'); ZR, _ = L.load('RE'); rd = sorted(ZR); V2, V3, VR = (list(Z[rd[0]]['vers']) for Z in (Z2, Z3, ZR)); _, _, zi, place, _ = L.R.load()
kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True; sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
f2 = sc(Z2, V2, 'FE2') - sc(Z2, V2, 'BARE'); f3 = sc(Z3, V3, 'FE3') - sc(Z3, V3, 'BARE'); den = sc(ZR, VR, 'MOVED') - sc(ZR, VR, 'PLACM'); m = kp & np.isfinite(f2) & np.isfinite(f3) & np.isfinite(den)
((a2, B2), (a3, B3)), dsh = D.draws([f2[m], f3[m]], den[m], place[m])
print(f"FE2-noN (post hoc, beside, no word; {int(m.sum())} hosts, {len(set(place[m]))} places): R'(FE2-noN) = {a2:.2f} [{D.q(B2)[0]:.2f}, {D.q(B2)[1]:.2f}]; R'(FE2-noN) - R'(FE2) = 0 (identity: pass R2 has no neighbours); R'(FE3) - R'(FE2-noN) = {a3 - a2:+.2f} [{D.q(B3 - B2)[0]:+.2f}, {D.q(B3 - B2)[1]:+.2f}]")
