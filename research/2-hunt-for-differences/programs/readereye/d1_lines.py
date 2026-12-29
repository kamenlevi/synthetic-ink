"""lab readereye D1 reading ((210) 7b8dc370 section 3 D1; ADDENDUM_D1_READEREYE2.md). One reading: refuses if logs/d1_lines.txt exists.
V1 = FE3 from out/R3 (pass R3, read 02:23), V2 / V3 / V4 from out/D1, MOVED / PLACM / BARE from out/RE; same 8 readers and hosts (asserted), BARE bridges D1 vs RE and R3 vs RE on SC (STOP > 1e-3).
On SCORE, readers averaged per host, on the hosts where V1, V2, V3 and MOVED - PLACM are all finite (matched):
  R'(Vx) = sum(Vx - BARE) / sum(MOVED - PLACM), joint place bootstrap (4000, seed 196, 95 %), word per (203) (r_lines.word), control MOVED - PLACM > 0 else READERS BLIND;
  R'(V2) - R'(V1) and R'(V3) - R'(V1) from the same draws; 'clearly beats' = the difference's lower end > 0; (210)'s outcome printed from these two.
  BESIDE (not in (210)): V4 = FE3 on the PLACM-pasted host, R'(V4) = sum(V4 - PLACM) / sum(MOVED - PLACM) on its own finite hosts, and R'(V4) - R'(V1) on hosts finite for both."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL
np = L.np; OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'd1_lines.txt')
def draws(nums, den, place, nb=4000, seed=196):
    P_ = sorted(set(place)); g = np.searchsorted(P_, place); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float)
    sd = W @ np.bincount(g, weights=den, minlength=len(P_)); return [(float(x.sum() / den.sum()), (W @ np.bincount(g, weights=x, minlength=len(P_))) / sd) for x in nums], float((sd <= 0).mean())
q = lambda B: (np.quantile(B, .025), np.quantile(B, .975))
def main():
    os.path.exists(OUTF) and L.stop('D1 has already been read: no second reading')
    ZD, mD = L.load('D1'); Z3, _ = L.load('R3'); ZR, _ = L.load('RE'); rd = sorted(ZD); (rd == sorted(Z3) == sorted(ZR)) or L.stop('readers differ')
    all(np.array_equal(ZD[r]['todo'], ZR[r]['todo']) and np.array_equal(Z3[r]['todo'], ZR[r]['todo']) for r in rd) or L.stop('hosts differ')
    VD, V3_, VR = (list(Z[rd[0]]['vers']) for Z in (ZD, Z3, ZR)); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZD[rd[0]]['todo']] = True
    br = max(max(float(np.nanmax(np.abs(Z[r]['SC'][Vv.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd) for Z, Vv in ((ZD, VD), (Z3, V3_)))
    sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    bD, b3, bR = sc(ZD, VD, 'BARE'), sc(Z3, V3_, 'BARE'), sc(ZR, VR, 'BARE')
    v1, v2, v3 = sc(Z3, V3_, 'FE3') - b3, sc(ZD, VD, 'V2') - bD, sc(ZD, VD, 'V3') - bD; den = sc(ZR, VR, 'MOVED') - sc(ZR, VR, 'PLACM'); v4 = sc(ZD, VD, 'V4') - sc(ZR, VR, 'PLACM')
    m = kp & np.isfinite(v1) & np.isfinite(v2) & np.isfinite(v3) & np.isfinite(den); out = []
    P = lambda x: (out.append(x), print(x, flush=True))
    P(f'D1 ((210) 7b8dc370), SCORE, 8 readers averaged: {int(m.sum())} matched hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; bridge largest |BARE - BARE(RE)| = {br:.3g}')
    br > 1e-3 and L.stop('BARE bridge > 1e-3: no word')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0
    P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    (r1, B1), (r2, B2), (r3, B3) = (dr := draws([v1[m], v2[m], v3[m]], den[m], place[m]))[0]; P(f'  draws with denominator <= 0: {dr[1]:.1%}')
    for nm, r, B in (('V1 (FE3 as is)', r1, B1), ('V2 (FE3 window at s+0..+3)', r2, B2), ('V3 (FE3 x 1.5 E)', r3, B3)):
        lo, hi = q(B); P(f"  R'({nm}) = {r:.2f} [{lo:.2f}, {hi:.2f}] -> {'no word (READERS BLIND)' if blind else RL.word(lo, hi)}")
    d2, d3 = q(B2 - B1), q(B3 - B1); w2, w3 = d2[0] > 0, d3[0] > 0
    P(f"  R'(V2) - R'(V1) = {r2 - r1:+.2f} [{d2[0]:+.2f}, {d2[1]:+.2f}] -> {'V2 CLEARLY BEATS V1' if w2 else 'not clearly'}")
    P(f"  R'(V3) - R'(V1) = {r3 - r1:+.2f} [{d3[0]:+.2f}, {d3[1]:+.2f}] -> {'V3 CLEARLY BEATS V1' if w3 else 'not clearly'}")
    P('  (210) outcome: ' + ('BOTH: checker fix first, then the strength measurement' if w2 and w3 else 'HARNESS FRAME: fix the checker (depth-registered MOVED), paint unchanged first' if w2 else 'STRENGTH: FE4 = FE3 with level re-pinned from a reader-free TR2 (i) measurement' if w3 else 'NEITHER: cause unknown; FE3 WEAKER stands') + ('' if not blind else ' [READERS BLIND: no outcome]'))
    m4 = kp & np.isfinite(v4) & np.isfinite(den); m14 = m & np.isfinite(v4)
    (r4, B4), = draws([v4[m4]], den[m4], place[m4])[0]; lo, hi = q(B4)
    (a1, C1), (a4, C4) = draws([v1[m14], v4[m14]], den[m14], place[m14])[0]; e4 = q(C4 - C1)
    P(f"  BESIDE V4 (FE3 on the PLACM-pasted host, - PLACM; tests (203)'s additivity): R'(V4) = {r4:.2f} [{lo:.2f}, {hi:.2f}] ({int(m4.sum())} hosts), beside, no word; R'(V4) - R'(V1) = {a4 - a1:+.2f} [{e4[0]:+.2f}, {e4[1]:+.2f}] ({int(m14.sum())} hosts)")
    pr = []
    for r_ in rd:
        f = lambda Z, Vv, v: Z[r_]['SC'][Vv.index(v)]; d_ = f(ZR, VR, 'MOVED') - f(ZR, VR, 'PLACM'); x = [f(Z3, V3_, 'FE3') - f(Z3, V3_, 'BARE'), f(ZD, VD, 'V2') - f(ZD, VD, 'BARE'), f(ZD, VD, 'V3') - f(ZD, VD, 'BARE')]
        pr.append(f'{r_.split("__")[-1]} ' + '/'.join(f'{np.nansum(y[m]) / np.nansum(d_[m]):.2f}' for y in x))
    P("  beside: R' per reader V1/V2/V3 (point): " + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
