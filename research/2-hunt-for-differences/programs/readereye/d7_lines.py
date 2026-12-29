"""lab readereye V7 / V8 reading ((216) f0654c6d (c), decider as amended by (217) 6fddf9c0; ADDENDUM_D7_READEREYE2.md). One reading: refuses if logs/d7_lines.txt exists.
V1 / V7 / V8 / V1P / V7P / V8P from out/D7 (V1 = FE3 re-scored in the same pass), V3 from out/D1, FE3 from out/R3 (bridge only), MOVED / PLACM / BARE from out/RE; same 8 readers and hosts (asserted).
Bridges (STOP > 1e-3, before any word): BARE of D7 / D1 vs RE; V1 (D7) vs FE3 (R3), both on SC.
SCORE, readers averaged per host; R' = sum(V - BARE) / sum(MOVED - PLACM) (D1's R'); joint place bootstrap (4000, seed 196, 95 %) on hosts where V1, V7, V8 and MOVED - PLACM are finite.
DECIDER (217): R'(V7) - R'(V1): PLATEAU HELPS iff lower end > 0, else NOT SHOWN. Control MOVED - PLACM > 0 at 95 %, else READERS BLIND (no word).
Beside (217): R'(V7) with (203)'s words against 1 (SAME AS REAL / WEAKER / STRONGER / UNRESOLVED, r_lines.word).
MECHANISM LINE (217), gating nothing: R'(V7) - R'(V8): lower > 0 -> outside ink counts more per unit; upper < 0 -> readers mainly use the core; else about the same per unit.
Beside, no word: R'(V1), R'(V8) (with (203)'s words printed as numbers only); R'(V7) - R'(V3) on hosts also finite for V3; (B) v3 R'v3 = sum(VxP - PLACM) / sum(MOVED - PLACM) for V1 / V7 / V8, R'v3(V7) - R'v3(V1); R' per reader."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'd7_lines.txt')
def main():
    os.path.exists(OUTF) and L.stop('V7 / V8 has already been read: no second reading')
    Z7, _ = L.load('D7'); ZD, _ = L.load('D1'); Z3, _ = L.load('R3'); ZR, _ = L.load('RE'); rd = sorted(ZR); all(sorted(Z) == rd for Z in (Z7, ZD, Z3)) or L.stop('readers differ')
    all(np.array_equal(Z[r]['todo'], ZR[r]['todo']) for Z in (Z7, ZD, Z3) for r in rd) or L.stop('hosts differ')
    V7_, VD, V3_, VR = (list(Z[rd[0]]['vers']) for Z in (Z7, ZD, Z3, ZR)); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    br = max(max(float(np.nanmax(np.abs(Z[r]['SC'][Vv.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd) for Z, Vv in ((Z7, V7_), (ZD, VD)))
    b1 = max(float(np.nanmax(np.abs(Z7[r]['SC'][V7_.index('V1')] - Z3[r]['SC'][V3_.index('FE3')]))) for r in rd)
    n1 = sum(int((np.isfinite(Z7[r]['SC'][V7_.index('V1')]) != np.isfinite(Z3[r]['SC'][V3_.index('FE3')])).sum()) for r in rd)
    sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    b7 = sc(Z7, V7_, 'BARE'); v1, v7, v8 = (sc(Z7, V7_, v) - b7 for v in ('V1', 'V7', 'V8')); v3 = sc(ZD, VD, 'V3') - sc(ZD, VD, 'BARE')
    pl = sc(ZR, VR, 'PLACM'); den = sc(ZR, VR, 'MOVED') - pl; w1, w7, w8 = (sc(Z7, V7_, v) - pl for v in ('V1P', 'V7P', 'V8P'))
    m = kp & np.isfinite(v1) & np.isfinite(v7) & np.isfinite(v8) & np.isfinite(den); out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f'V7 / V8 ((216) f0654c6d (c), decider (217) 6fddf9c0), SCORE, {len(rd)} readers averaged: {int(m.sum())} hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %')
    P(f'  bridges: largest |BARE - BARE(RE)| = {br:.3g}; largest |V1(D7) - FE3(R3)| = {b1:.3g} (finite-pattern mismatches {n1})')
    (br > 1e-3 or b1 > 1e-3 or n1) and L.stop('bridge > 1e-3: no word')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0; P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    ((r1, B1), (r7, B7), (r8, B8)), dsh = D1.draws([v1[m], v7[m], v8[m]], den[m], place[m]); P(f'  draws with denominator <= 0: {dsh:.1%}')
    d = D1.q(B7 - B1); P(f"  DECIDER R'(V7) - R'(V1) = {r7 - r1:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] -> {'no word (READERS BLIND)' if blind else 'PLATEAU HELPS' if d[0] > 0 else 'NOT SHOWN'}")
    lo, hi = D1.q(B7); P(f"  beside (217): R'(V7) = {r7:.2f} [{lo:.2f}, {hi:.2f}] -> {'no word (READERS BLIND)' if blind else RL.word(lo, hi)} ((203)'s words, against 1)")
    e = D1.q(B7 - B8); P(f"  MECHANISM LINE (gates nothing) R'(V7) - R'(V8) = {r7 - r8:+.3f} [{e[0]:+.3f}, {e[1]:+.3f}] -> {'outside ink counts more per unit' if e[0] > 0 else 'readers mainly use the core' if e[1] < 0 else 'about the same per unit'}")
    for nm, r, B in (('V1 (FE3, same pass)', r1, B1), ('V8 (FE3 x c, V7 dose)', r8, B8)): P(f"  beside: R'({nm}) = {r:.2f} [{D1.q(B)[0]:.2f}, {D1.q(B)[1]:.2f}], no word")
    m3 = m & np.isfinite(v3); ((a7, C7), (a3, C3), (a8, C8)), _ = D1.draws([v7[m3], v3[m3], v8[m3]], den[m3], place[m3])
    P(f"  beside ({int(m3.sum())} hosts): R'(V7) - R'(V3) = {a7 - a3:+.2f} [{D1.q(C7 - C3)[0]:+.2f}, {D1.q(C7 - C3)[1]:+.2f}]; R'(V8) - R'(V3) = {a8 - a3:+.2f} [{D1.q(C8 - C3)[0]:+.2f}, {D1.q(C8 - C3)[1]:+.2f}]; R'(V3) {a3:.2f} on these hosts")
    mv = kp & np.isfinite(w1) & np.isfinite(w7) & np.isfinite(w8) & np.isfinite(den); ((u1, E1), (u7, E7), (u8, E8)), _ = D1.draws([w1[mv], w7[mv], w8[mv]], den[mv], place[mv])
    P(f"  beside (B) v3 form ({int(mv.sum())} hosts): R'v3(V1) = {u1:.2f} [{D1.q(E1)[0]:.2f}, {D1.q(E1)[1]:.2f}]; R'v3(V7) = {u7:.2f} [{D1.q(E7)[0]:.2f}, {D1.q(E7)[1]:.2f}]; R'v3(V8) = {u8:.2f} [{D1.q(E8)[0]:.2f}, {D1.q(E8)[1]:.2f}]; R'v3(V7) - R'v3(V1) = {u7 - u1:+.3f} [{D1.q(E7 - E1)[0]:+.3f}, {D1.q(E7 - E1)[1]:+.3f}]; R'v3(V7) - R'v3(V8) = {u7 - u8:+.3f} [{D1.q(E7 - E8)[0]:+.3f}, {D1.q(E7 - E8)[1]:+.3f}]")
    pr = []
    for r_ in rd:
        f = lambda v: Z7[r_]['SC'][V7_.index(v)] - Z7[r_]['SC'][V7_.index('BARE')]; d_ = ZR[r_]['SC'][VR.index('MOVED')] - ZR[r_]['SC'][VR.index('PLACM')]
        pr.append(f'{r_.split("__")[-1]} ' + '/'.join(f'{np.nansum(f(v)[m]) / np.nansum(d_[m]):.2f}' for v in ('V1', 'V7', 'V8')))
    P("  beside: R' per reader V1/V7/V8 (points): " + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
