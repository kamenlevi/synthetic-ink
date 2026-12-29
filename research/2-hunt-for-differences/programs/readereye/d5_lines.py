"""lab readereye V5 / V6 reading ((214) 841d83a8; ADDENDUM_D5_READEREYE2.md). One reading: refuses if logs/d5_lines.txt exists.
V5 / V6 / V5P / V6P from out/D5, V3 from out/D1, V1 from out/R3, MOVED / PLACM / BARE from out/RE; same 8 readers and hosts (asserted); BARE bridges D5 / D1 / R3 vs RE on SC (STOP > 1e-3).
SCORE, readers averaged per host. DECIDER on hosts where V5, V6 and MOVED - PLACM are finite: R'(V5) - R'(V6), R' = sum(V - BARE) / sum(MOVED - PLACM) (D1's R'), joint place bootstrap
(4000, seed 196, 95 %): PROFILE MATTERS if the lower end > 0, else NOT SHOWN; control MOVED - PLACM > 0 at 95 %, else READERS BLIND (no word).
Beside, no word: R'(V5), R'(V6); on hosts also finite for V1 / V3: R'(V5) - R'(V3), R'(V5) - R'(V1); (B) v3 form R'v3 = sum(VxP - PLACM) / sum(MOVED - PLACM) for V5 / V6 and their difference."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'd5_lines.txt')
def main():
    os.path.exists(OUTF) and L.stop('V5 / V6 has already been read: no second reading')
    Z5, _ = L.load('D5'); ZD, _ = L.load('D1'); Z3, _ = L.load('R3'); ZR, _ = L.load('RE'); rd = sorted(ZR); all(sorted(Z) == rd for Z in (Z5, ZD, Z3)) or L.stop('readers differ')
    all(np.array_equal(Z[r]['todo'], ZR[r]['todo']) for Z in (Z5, ZD, Z3) for r in rd) or L.stop('hosts differ')
    V5_, VD, V3_, VR = (list(Z[rd[0]]['vers']) for Z in (Z5, ZD, Z3, ZR)); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    br = max(max(float(np.nanmax(np.abs(Z[r]['SC'][Vv.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd) for Z, Vv in ((Z5, V5_), (ZD, VD), (Z3, V3_)))
    sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    b5 = sc(Z5, V5_, 'BARE'); v5, v6 = sc(Z5, V5_, 'V5') - b5, sc(Z5, V5_, 'V6') - b5; v3 = sc(ZD, VD, 'V3') - sc(ZD, VD, 'BARE'); v1 = sc(Z3, V3_, 'FE3') - sc(Z3, V3_, 'BARE')
    pl = sc(ZR, VR, 'PLACM'); den = sc(ZR, VR, 'MOVED') - pl; w5, w6 = sc(Z5, V5_, 'V5P') - pl, sc(Z5, V5_, 'V6P') - pl
    m = kp & np.isfinite(v5) & np.isfinite(v6) & np.isfinite(den); out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f'V5 / V6 ((214) 841d83a8), SCORE, {len(rd)} readers averaged: {int(m.sum())} hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; bridge largest |BARE - BARE(RE)| = {br:.3g}')
    br > 1e-3 and L.stop('BARE bridge > 1e-3: no word')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0; P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    ((r5, B5), (r6, B6)), dsh = D1.draws([v5[m], v6[m]], den[m], place[m]); P(f'  draws with denominator <= 0: {dsh:.1%}')
    d = D1.q(B5 - B6); P(f"  DECIDER R'(V5) - R'(V6) = {r5 - r6:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] -> {'no word (READERS BLIND)' if blind else 'PROFILE MATTERS' if d[0] > 0 else 'NOT SHOWN'}")
    for nm, r, B in (('V5 (re-profiled)', r5, B5), ('V6 (uniform, same dose)', r6, B6)): P(f"  beside: R'({nm}) = {r:.2f} [{D1.q(B)[0]:.2f}, {D1.q(B)[1]:.2f}], no word")
    m3 = m & np.isfinite(v3) & np.isfinite(v1); ((a5, C5), (a3, C3), (a1, C1)), _ = D1.draws([v5[m3], v3[m3], v1[m3]], den[m3], place[m3])
    P(f"  beside ({int(m3.sum())} hosts): R'(V5) - R'(V3) = {a5 - a3:+.2f} [{D1.q(C5 - C3)[0]:+.2f}, {D1.q(C5 - C3)[1]:+.2f}]; R'(V5) - R'(V1) = {a5 - a1:+.2f} [{D1.q(C5 - C1)[0]:+.2f}, {D1.q(C5 - C1)[1]:+.2f}]; R'(V3) {a3:.2f}, R'(V1) {a1:.2f} on these hosts")
    mv = kp & np.isfinite(w5) & np.isfinite(w6) & np.isfinite(den); ((u5, E5), (u6, E6)), _ = D1.draws([w5[mv], w6[mv]], den[mv], place[mv])
    P(f"  beside (B) v3 form ({int(mv.sum())} hosts): R'v3(V5) = {u5:.2f} [{D1.q(E5)[0]:.2f}, {D1.q(E5)[1]:.2f}]; R'v3(V6) = {u6:.2f} [{D1.q(E6)[0]:.2f}, {D1.q(E6)[1]:.2f}]; R'v3(V5) - R'v3(V6) = {u5 - u6:+.3f} [{D1.q(E5 - E6)[0]:+.3f}, {D1.q(E5 - E6)[1]:+.3f}]")
    pr = []
    for r_ in rd:
        f = lambda v: Z5[r_]['SC'][V5_.index(v)] - Z5[r_]['SC'][V5_.index('BARE')]; d_ = ZR[r_]['SC'][VR.index('MOVED')] - ZR[r_]['SC'][VR.index('PLACM')]
        pr.append(f'{r_.split("__")[-1]} {np.nansum(f("V5")[m]) / np.nansum(d_[m]):.2f}/{np.nansum(f("V6")[m]) / np.nansum(d_[m]):.2f}')
    P("  beside: R' per reader V5/V6 (points): " + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
