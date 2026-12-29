"""lab readereye pass 2 reading ((196)(B) v2; PF0_READEREYE2.md). Paint arm from out/<R2|R3>__<reader>.npz (BARE + arm), MOVED / PLACM / BARE from out/RE__<reader>.npz (same 8 readers, same 280 hosts).
Bridge: per reader, largest |BARE(pass 2) - BARE(RE)| on SC only (printed; the part-insertion baseline is not bridged; differences are always taken within one file).
Prints, readers averaged per host, place bootstrap 95 % (4000, seed 196), on SCORE (primary) and FULL (beside):
  control MOVED - PLACM (> 0 at 95 %, else READERS BLIND); R = (arm - BARE) / (MOVED - BARE) ((196)(B) as ruled); R' = (arm - BARE) / (MOVED - PLACM) (ink-only).
  The word is given on the denominator the judge's (B) v2 names (argument 'ruled' or 'ink'), with (196)(B)'s words; the other is printed beside.
(203) 24918dee freezes (B) v2: R' on SCORE decides (argument 'ink'); beside: old R, R' per reader, R' on FULL.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL
np = L.np
def den_share(num, den, place, nb=4000, seed=196):
    """the checker 01:28 (2): the share of the joint place-bootstrap draws (same seed and draws as r_lines.boot_ratio) whose denominator sum is <= 0"""
    ok = np.isfinite(num) & np.isfinite(den); den, pl = den[ok], place[ok]; P_ = sorted(set(pl)); g = np.searchsorted(P_, pl); sd = np.bincount(g, weights=den, minlength=len(P_))
    W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float); return float(((W @ sd) <= 0).mean())
def main(tag, den):
    Z2, m2 = L.load(tag); ZR, mR = L.load('RE'); rd = sorted(Z2); rd == sorted(ZR) or L.stop('readers differ from RE'); all(np.array_equal(Z2[r]['todo'], ZR[r]['todo']) for r in rd) or L.stop('hosts differ from RE')
    arm = m2[rd[0]]['arm']; V2 = list(Z2[rd[0]]['vers']); VR = list(ZR[rd[0]]['vers']); I2 = list(Z2[rd[0]]['igv']); IR = list(ZR[rd[0]]['igv'])
    _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[Z2[rd[0]]['todo']] = True
    br = max(float(np.nanmax(np.abs(Z2[r]['SC'][V2.index('BARE')] - ZR[r]['SC'][VR.index('BARE')]))) for r in rd)
    print(f'(196)(B) v2 ((203)), pass {tag}, arm {arm}' + (' [BESIDE: FE2 is read beside FE3, PF0_READEREYE2]' if arm == 'FE2' else ' [DECIDING]') + f': {int(kp.sum())} hosts, {len(set(place[kp]))} places, {len(rd)} readers averaged; 95 % place bootstrap; bridge: largest |BARE score (pass 2) - BARE score (RE)| = {br:.3g}', flush=True)
    br > 1e-3 and L.stop('BARE bridge > 1e-3: no word')
    SC2 = np.stack([Z2[r]['SC'] for r in rd]).mean(0); SCR = np.stack([ZR[r]['SC'] for r in rd]).mean(0); PA2 = np.stack([Z2[r]['PA'] for r in rd]).mean(0); PAR = np.stack([ZR[r]['PA'] for r in rd]).mean(0)
    meas = dict(SCORE=(lambda v: (SC2[V2.index(v)] - SC2[V2.index('BARE')]) if v == arm else (SCR[VR.index(v)] - SCR[VR.index('BARE')])),
                FULL=(lambda v: PA2[I2.index(v), :, 0] if v == arm else PAR[IR.index(v), :, 0]))
    for nm, f in meas.items():
        c = RL.boot_mean((f('MOVED') - f('PLACM'))[kp], place[kp]); blind = not c[1] > 0; pb = RL.boot_mean(f(arm)[kp], place[kp])
        print(f'  [{nm}] control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}; {arm} - BARE {pb[0]:+.4f} [{pb[1]:+.4f}, {pb[2]:+.4f}]')
        for dn, d in (('ruled', f('MOVED')), ('ink', f('MOVED') - f('PLACM'))):
            r, lo, hi, n, npl = RL.boot_ratio(f(arm)[kp], d[kp], place[kp]); lab = "R = /(MOVED - BARE)" if dn == 'ruled' else "R' = /(MOVED - PLACM)"
            w = ('no word (READERS BLIND)' if blind else RL.word(lo, hi)) if (dn == den and nm == 'SCORE') else 'beside, no word'
            print(f'  [{nm}] {lab}: {r:.2f} [{lo:.2f}, {hi:.2f}] ({n} hosts, {npl} places; draws with denominator <= 0: {den_share(f(arm)[kp], d[kp], place[kp]):.1%}) -> {w}', flush=True)
    # beside ((203)): R' per reader on SCORE
    out = []
    for r_ in rd:
        a2 = Z2[r_]['SC'][V2.index(arm)] - Z2[r_]['SC'][V2.index('BARE')]; mv = ZR[r_]['SC'][VR.index('MOVED')] - ZR[r_]['SC'][VR.index('PLACM')]
        r, lo, hi, n, npl = RL.boot_ratio(a2[kp], mv[kp], place[kp]); out.append(f'{r_.split("__")[-1]} {r:.2f} [{lo:.2f}, {hi:.2f}]')
    print("  beside: R' per reader (SCORE): " + '; '.join(out), flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
