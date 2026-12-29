"""lab readereye3 R1 + V9 reading ((220) 0474be09; ADDENDUM_D9_READEREYE3.md). One reading: refuses if logs/d9_lines.txt exists.
V1 / V9 / V1P / V9P from out/D9 (V1 = FE3 re-scored in the same pass), V3 from out/D1, FE3 from out/R3 (bridge only), MOVED / PLACM / BARE from out/RE; same 8 readers and hosts (asserted).
Per-host d = rint(E4) - rint(E2_host) from logs/R1_D9.json (reader-free, written by 'RE2_ARM=D9 readereye2.py check' with the same code md5 as the D9 npz; asserted).
Bridges (STOP > 1e-3, before any word): BARE of D9 / D1 vs RE; V1 (D9) vs FE3 (R3) on SC, plus finite-pattern mismatches; PLUMBING ((220) 5.2): SC(V9) - SC(V1) at d == 0 hosts, every reader.
SCORE, readers averaged per host; R' = sum(V - BARE) / sum(MOVED - PLACM) (D1's R'); joint place bootstrap (4000, seed 196, 95 %) on hosts where V1, V9 and MOVED - PLACM are finite.
DECIDER (220): R'(V9) - R'(V1): REGISTRATION HELPS iff lower end > 0, else NOT SHOWN. Control MOVED - PLACM > 0 at 95 %, else READERS BLIND (no word).
Beside (220): R'(V9) with (203)'s words against 1 (r_lines.word). Beside, no word: R'(V1); R'(V9) - R'(V3) (V3 from out/D1, hosts also finite for V3);
(B) v3 R'v3 = sum(VxP - PLACM) / sum(MOVED - PLACM) for V1P / V9P and their difference; R'(V1), R'(V9), R'(V9) - R'(V1) split by |d| in {0, 1, 2, >= 3} (joint draws within each class);
share of V1's summed response from |d| <= 1 hosts (against their share of hosts); R' per reader V1 / V9."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; HERE = os.path.dirname(os.path.abspath(__file__)); OUTF = os.path.join(HERE, 'logs', 'd9_lines.txt'); R1F = os.path.join(HERE, 'logs', 'R1_D9.json')
def main():
    os.path.exists(OUTF) and L.stop('V9 has already been read: no second reading')
    Z9, m9 = L.load('D9'); ZD, _ = L.load('D1'); Z3, _ = L.load('R3'); ZR, _ = L.load('RE'); rd = sorted(ZR); all(sorted(Z) == rd for Z in (Z9, ZD, Z3)) or L.stop('readers differ')
    all(np.array_equal(Z[r]['todo'], ZR[r]['todo']) for Z in (Z9, ZD, Z3) for r in rd) or L.stop('hosts differ')
    R1 = json.load(open(R1F)); R1['code'] == m9[rd[0]]['code'] or L.stop('R1_D9.json is not from the code that scored D9')
    V9_, VD, V3_, VR = (list(Z[rd[0]]['vers']) for Z in (Z9, ZD, Z3, ZR)); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    dh = np.full(len(place), np.nan)
    for r_ in R1['rows']:
        if r_.get('d') is not None: dh[r_['i']] = r_['d']
    br = max(max(float(np.nanmax(np.abs(Z[r]['SC'][Vv.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd) for Z, Vv in ((Z9, V9_), (ZD, VD)))
    b1 = max(float(np.nanmax(np.abs(Z9[r]['SC'][V9_.index('V1')] - Z3[r]['SC'][V3_.index('FE3')]))) for r in rd)
    n1 = sum(int((np.isfinite(Z9[r]['SC'][V9_.index('V1')]) != np.isfinite(Z3[r]['SC'][V3_.index('FE3')])).sum()) for r in rd)
    z0 = kp & (dh == 0); pb = max(float(np.nanmax(np.abs(Z9[r]['SC'][V9_.index('V9')][z0] - Z9[r]['SC'][V9_.index('V1')][z0]))) for r in rd)
    sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    b9 = sc(Z9, V9_, 'BARE'); v1, v9 = (sc(Z9, V9_, v) - b9 for v in ('V1', 'V9')); v3 = sc(ZD, VD, 'V3') - sc(ZD, VD, 'BARE')
    pl = sc(ZR, VR, 'PLACM'); den = sc(ZR, VR, 'MOVED') - pl; w1, w9 = (sc(Z9, V9_, v) - pl for v in ('V1P', 'V9P'))
    m = kp & np.isfinite(v1) & np.isfinite(v9) & np.isfinite(den); out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f'R1 + V9 ((220) 0474be09), SCORE, {len(rd)} readers averaged: {int(m.sum())} hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; code {m9[rd[0]]["code"]}')
    P(f'  bridges: largest |BARE - BARE(RE)| = {br:.3g}; largest |V1(D9) - FE3(R3)| = {b1:.3g} (finite-pattern mismatches {n1}); plumbing largest |V9 - V1| at d == 0 ({int(z0.sum())} hosts, every reader) = {pb:.3g}')
    (br > 1e-3 or b1 > 1e-3 or n1 or pb > 1e-3) and L.stop('bridge / plumbing > 1e-3: no word')
    np.isfinite(dh[m]).all() or L.stop('a scored host has no d in R1_D9.json')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0; P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    ((r1, B1), (r9, B9)), dsh = D1.draws([v1[m], v9[m]], den[m], place[m]); P(f'  draws with denominator <= 0: {dsh:.1%}')
    d = D1.q(B9 - B1); P(f"  DECIDER R'(V9) - R'(V1) = {r9 - r1:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] -> {'no word (READERS BLIND)' if blind else 'REGISTRATION HELPS' if d[0] > 0 else 'NOT SHOWN'}")
    lo, hi = D1.q(B9); P(f"  beside (220): R'(V9) = {r9:.2f} [{lo:.2f}, {hi:.2f}] -> {'no word (READERS BLIND)' if blind else RL.word(lo, hi)} ((203)'s words, against 1)")
    P(f"  beside, no word: R'(V1) (FE3, same pass) = {r1:.2f} [{D1.q(B1)[0]:.2f}, {D1.q(B1)[1]:.2f}]")
    m3 = m & np.isfinite(v3); ((a9, C9), (a3, C3)), _ = D1.draws([v9[m3], v3[m3]], den[m3], place[m3])
    P(f"  beside ({int(m3.sum())} hosts): R'(V9) - R'(V3) = {a9 - a3:+.3f} [{D1.q(C9 - C3)[0]:+.3f}, {D1.q(C9 - C3)[1]:+.3f}]; R'(V3) {a3:.2f}, R'(V9) {a9:.2f} on these hosts")
    mv = kp & np.isfinite(w1) & np.isfinite(w9) & np.isfinite(den); ((u1, E1), (u9, E9)), _ = D1.draws([w1[mv], w9[mv]], den[mv], place[mv])
    P(f"  beside (B) v3 form ({int(mv.sum())} hosts): R'v3(V1P) = {u1:.2f} [{D1.q(E1)[0]:.2f}, {D1.q(E1)[1]:.2f}]; R'v3(V9P) = {u9:.2f} [{D1.q(E9)[0]:.2f}, {D1.q(E9)[1]:.2f}]; R'v3(V9P) - R'v3(V1P) = {u9 - u1:+.3f} [{D1.q(E9 - E1)[0]:+.3f}, {D1.q(E9 - E1)[1]:+.3f}]")
    ad = np.abs(dh)
    for nm, sel in (('|d| = 0', ad == 0), ('|d| = 1', ad == 1), ('|d| = 2', ad == 2), ('|d| >= 3', ad >= 3)):
        mm = m & sel
        if mm.sum() < 2: P(f"  split {nm}: {int(mm.sum())} hosts (too few for draws)"); continue
        ((s1_, S1), (s9_, S9)), dz = D1.draws([v1[mm], v9[mm]], den[mm], place[mm])
        P(f"  split {nm}: {int(mm.sum())} hosts, {len(set(place[mm]))} places: R'(V1) {s1_:.2f} [{D1.q(S1)[0]:.2f}, {D1.q(S1)[1]:.2f}]; R'(V9) {s9_:.2f} [{D1.q(S9)[0]:.2f}, {D1.q(S9)[1]:.2f}]; V9 - V1 {s9_ - s1_:+.3f} [{D1.q(S9 - S1)[0]:+.3f}, {D1.q(S9 - S1)[1]:+.3f}] (draws den <= 0: {dz:.1%})")
    le1 = m & (ad <= 1); P(f"  beside: share of V1's summed response (V1 - BARE) from |d| <= 1 hosts: {v1[le1].sum() / v1[m].sum():.2f} (their share of hosts {le1.sum() / m.sum():.2f}, of MOVED - PLACM {den[le1].sum() / den[m].sum():.2f})")
    pr = []
    for r_ in rd:
        f = lambda v: Z9[r_]['SC'][V9_.index(v)] - Z9[r_]['SC'][V9_.index('BARE')]; d_ = ZR[r_]['SC'][VR.index('MOVED')] - ZR[r_]['SC'][VR.index('PLACM')]
        pr.append(f'{r_.split("__")[-1]} ' + '/'.join(f'{np.nansum(f(v)[m]) / np.nansum(d_[m]):.2f}' for v in ('V1', 'V9')))
    P("  beside: R' per reader V1/V9 (points): " + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
