"""lab readereye D3 reading ((211) 2b347fd0; ADDENDUM_D3_READEREYE2.md). One reading: refuses if logs/d3_lines.txt exists.
A_kM / A_kP (ablation k of the MOVED / PLACM paste) from out/D3, MOVED / PLACM / BARE from out/RE; same 8 readers and hosts (asserted); BARE bridge D3 vs RE on SC (STOP > 1e-3).
On SCORE, readers averaged per host, on hosts where all eight ablated versions and MOVED - PLACM are finite (matched):
  DECIDING per k: Q_k = sum(A_kM - A_kP) / sum(MOVED - PLACM), joint place bootstrap (4000, seed 196, 95 %), words of (211): KEY PROPERTY (upper < .5), NOT NEEDED (interval includes 1 and lower > .5), else UNRESOLVED;
  control MOVED - PLACM > 0 at 95 %, else READERS BLIND (no words). Beside, no word: R'_A = sum(A_kM - BARE) / sum(MOVED - PLACM); Q_k per reader (points)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'd3_lines.txt')
def word(lo, hi): return 'KEY PROPERTY' if hi < .5 else 'NOT NEEDED' if lo <= 1 <= hi and lo > .5 else 'UNRESOLVED'
NAMES = {1: 'A1 per-layer mean in K (no texture)', 2: 'A2 low-pass sigma 1.5 px', 3: 'A3 residual phase-randomized', 4: 'A4 depth flattened s+0..+3'}
def main():
    os.path.exists(OUTF) and L.stop('D3 has already been read: no second reading')
    ZD, _ = L.load('D3'); ZR, _ = L.load('RE'); rd = sorted(ZD); rd == sorted(ZR) or L.stop('readers differ'); all(np.array_equal(ZD[r]['todo'], ZR[r]['todo']) for r in rd) or L.stop('hosts differ')
    VD, VR = list(ZD[rd[0]]['vers']), list(ZR[rd[0]]['vers']); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZD[rd[0]]['todo']] = True
    br = max(float(np.nanmax(np.abs(ZD[r]['SC'][VD.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd)
    sc = lambda Z, Vv, v: np.stack([Z[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    den = sc(ZR, VR, 'MOVED') - sc(ZR, VR, 'PLACM'); A = {v: sc(ZD, VD, v) for v in VD}; m = kp & np.isfinite(den)
    for v in VD: m &= np.isfinite(A[v])
    out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f'D3 ((211) 2b347fd0), SCORE, {len(rd)} readers averaged: {int(m.sum())} matched hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; bridge largest |BARE - BARE(RE)| = {br:.3g}')
    br > 1e-3 and L.stop('BARE bridge > 1e-3: no word')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0; P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    nums = [A[f'A{j}M'][m] - A[f'A{j}P'][m] for j in (1, 2, 3, 4)] + [A[f'A{j}M'][m] - A['BARE'][m] for j in (1, 2, 3, 4)]
    res, dsh = D1.draws(nums, den[m], place[m]); P(f'  draws with denominator <= 0: {dsh:.1%}')
    for j in (1, 2, 3, 4):
        r, B = res[j - 1]; lo, hi = D1.q(B); ra, BA = res[j + 3]; la, ha = D1.q(BA)
        P(f"  Q_{j} ({NAMES[j]}) = {r:.2f} [{lo:.2f}, {hi:.2f}] -> {'no word (READERS BLIND)' if blind else word(lo, hi)};   beside R'_A{j} = {ra:.2f} [{la:.2f}, {ha:.2f}], no word")
    pr = []
    for r_ in rd:
        f = lambda Z, Vv, v: Z[r_]['SC'][Vv.index(v)]; d_ = f(ZR, VR, 'MOVED') - f(ZR, VR, 'PLACM')
        pr.append(f'{r_.split("__")[-1]} ' + '/'.join(f'{np.nansum((f(ZD, VD, f"A{j}M") - f(ZD, VD, f"A{j}P"))[m]) / np.nansum(d_[m]):.2f}' for j in (1, 2, 3, 4)))
    P('  beside: Q_1/Q_2/Q_3/Q_4 per reader (points): ' + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
