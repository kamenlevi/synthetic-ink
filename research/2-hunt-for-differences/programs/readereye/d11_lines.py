"""lab readereye4 V11 reading ((221) f10507b7 section 4.1; ADDENDUM_D11_READEREYE4.md). One reading: refuses if logs/d11_lines.txt exists.
V1 / V11 / V11Q from out/D11 (V1 = FE3 re-scored in the same pass; V11 = BARE + (MOVED_vol - PLACM_vol) on K; V11Q = PLACM_vol + the same delta = MOVED bitwise), FE3 from out/R3 (bridge only),
MOVED / PLACM / BARE from out/RE; V3 (D1), V5 (D5), V7 (D7), V9 (D9) for the re-based beside line; same 8 readers and hosts (asserted). Dose tertiles from logs/PF0_D11.json (same code md5 as D11; asserted).
Bridges (STOP > 1e-3, before any word): BARE of D11 vs RE; V1 (D11) vs FE3 (R3) on SC, plus finite-pattern mismatches; PLUMBING ((221) 4.1): SC(V11Q) - SC(MOVED of RE), every reader, every host
where V11Q is finite (and V11Q finite only where MOVED is), and R'(V11Q) = sum(V11Q - PLACM) / sum(MOVED - PLACM) must be 1 within 1e-3.
SCORE, readers averaged per host; R' = sum(V - BARE) / sum(MOVED - PLACM) (D1's R'); joint place bootstrap (4000, seed 196, 95 %) on hosts where V1, V11 and MOVED - PLACM are finite.
Control MOVED - PLACM > 0 at 95 %, else READERS BLIND (no word).
LINE (1) R'(V11): METHOD SOUND iff lower end > .6; METHOD-LIMITED iff upper end < .6; else UNRESOLVED ((221) 4.1). Beside: (2) R'(V1) / R'(V11) (joint draws); (3) R'(V11) - R'(V1) (joint draws) and
the raw SCORE mean V11 - V1 (place bootstrap). Beside, no word: clipping counts (PF0); R'(V11) by the letter's dose tertile (PF0_D11.json edges, joint draws within each tertile); R'(X) / R'(V11) for
X = V1, V3 (x1.5, D1), V5 (D5), V7 (D7), V9 (D9) on hosts also finite for X; R' per reader V1 / V11."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; HERE = os.path.dirname(os.path.abspath(__file__)); OUTF = os.path.join(HERE, 'logs', 'd11_lines.txt'); PF0F = os.path.join(HERE, 'logs', 'PF0_D11.json')
DRY = os.environ.get('D11_DRY')          # dry test only: a scratch dir holding made-up out/ files; the reading then goes to <DRY>/d11_lines.txt
if DRY: L.OUT = os.path.join(DRY, 'out'); OUTF = os.path.join(DRY, 'd11_lines.txt')
def word(lo, hi): return 'METHOD SOUND' if lo > .6 else 'METHOD-LIMITED' if hi < .6 else 'UNRESOLVED'
def main():
    os.path.exists(OUTF) and L.stop('V11 has already been read: no second reading')
    Z, mz = L.load('D11'); ZR, _ = L.load('RE'); Z3, _ = L.load('R3'); ZX = {t: L.load(t)[0] for t in ('D1', 'D5', 'D7', 'D9')}; rd = sorted(ZR)
    all(sorted(Y) == rd for Y in [Z, Z3] + list(ZX.values())) or L.stop('readers differ')
    all(np.array_equal(Y[r]['todo'], ZR[r]['todo']) for Y in [Z, Z3] + list(ZX.values()) for r in rd) or L.stop('hosts differ')
    PF = json.load(open(PF0F)); PF['code'] == mz[rd[0]]['code'] or L.stop('PF0_D11.json is not from the code that scored D11')
    VV, VR, V3_ = (list(Y[rd[0]]['vers']) for Y in (Z, ZR, Z3)); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    dose = np.full(len(place), np.nan)
    for r_ in PF['rows']:
        if r_.get('dose') is not None: dose[r_['i']] = r_['dose']
    gs = lambda Y, Vv, r, v: Y[r]['SC'][Vv.index(v)]
    br = max(float(np.nanmax(np.abs(gs(Z, VV, r, 'BARE') - gs(ZR, VR, r, 'BARE')))) for r in rd)
    b1 = max(float(np.nanmax(np.abs(gs(Z, VV, r, 'V1') - gs(Z3, V3_, r, 'FE3')))) for r in rd); n1 = sum(int((np.isfinite(gs(Z, VV, r, 'V1')) != np.isfinite(gs(Z3, V3_, r, 'FE3'))).sum()) for r in rd)
    pq = max(float(np.nanmax(np.abs(gs(Z, VV, r, 'V11Q') - gs(ZR, VR, r, 'MOVED')))) for r in rd); nq = sum(int((np.isfinite(gs(Z, VV, r, 'V11Q')) & ~np.isfinite(gs(ZR, VR, r, 'MOVED'))).sum()) for r in rd)
    sc = lambda Y, Vv, v: np.stack([Y[r]['SC'][Vv.index(v)] for r in rd]).mean(0)
    b = sc(Z, VV, 'BARE'); v1, v11 = (sc(Z, VV, v) - b for v in ('V1', 'V11')); pl = sc(ZR, VR, 'PLACM'); den = sc(ZR, VR, 'MOVED') - pl; vq = sc(Z, VV, 'V11Q') - pl
    mq = kp & np.isfinite(vq) & np.isfinite(den); rq = float(vq[mq].sum() / den[mq].sum())
    m = kp & np.isfinite(v1) & np.isfinite(v11) & np.isfinite(den); out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f"V11 ((221) f10507b7 4.1), SCORE, {len(rd)} readers averaged: {int(m.sum())} hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; code {mz[rd[0]]['code']}" + (' [DRY TEST, made-up input]' if DRY else ''))
    P(f'  bridges: largest |BARE - BARE(RE)| = {br:.3g}; largest |V1(D11) - FE3(R3)| = {b1:.3g} (finite-pattern mismatches {n1}); plumbing largest |V11Q - MOVED(RE)| = {pq:.3g} (V11Q finite where MOVED is not: {nq}); R\'(V11Q) = {rq:.6f} on {int(mq.sum())} hosts')
    (br > 1e-3 or b1 > 1e-3 or n1 or pq > 1e-3 or nq or abs(rq - 1) > 1e-3) and L.stop('bridge / plumbing > 1e-3: no word')
    c = RL.boot_mean(den[m], place[m]); blind = not c[1] > 0; P(f'  control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}')
    ((r1, B1), (r11, B11)), dsh = D1.draws([v1[m], v11[m]], den[m], place[m]); P(f'  draws with denominator <= 0: {dsh:.1%}')
    lo, hi = D1.q(B11); P(f"  LINE (1) R'(V11) = (V11 - BARE) / (MOVED - PLACM) = {r11:.3f} [{lo:.3f}, {hi:.3f}] -> {'no word (READERS BLIND)' if blind else word(lo, hi)}")
    rr = B1 / B11; bad = float(np.mean(B11 <= 0)); P(f"  LINE (2), beside: R'(V1) / R'(V11) = {r1 / r11:.3f} [{D1.q(rr)[0]:.3f}, {D1.q(rr)[1]:.3f}] (draws with R'(V11) <= 0: {bad:.1%}); R'(V1) = {r1:.3f} [{D1.q(B1)[0]:.3f}, {D1.q(B1)[1]:.3f}]")
    cd = RL.boot_mean((v11 - v1)[m], place[m]); P(f"  LINE (3), beside: R'(V11) - R'(V1) = {r11 - r1:+.3f} [{D1.q(B11 - B1)[0]:+.3f}, {D1.q(B11 - B1)[1]:+.3f}]; raw SCORE mean V11 - V1 = {cd[0]:+.4f} [{cd[1]:+.4f}, {cd[2]:+.4f}]")
    js = [r_ for r_ in PF['rows'] if r_.get('dose') is not None]; lo_, hi_ = sum(r_['lo'] for r_ in js), sum(r_['hi'] for r_ in js); nv = sum(r_['nvox'] for r_ in js)
    P(f'  beside: clipping in V11 (PF0): low {lo_}, high {hi_} of {nv} voxels ({(lo_ + hi_) / nv:.2%}); hosts with any clip {sum((r_["lo"] + r_["hi"]) > 0 for r_ in js)} of {len(js)}')
    e1, e2 = PF['edges']
    for nm, sel in ((f'dose < {e1:.1f}', dose < e1), (f'{e1:.1f} <= dose < {e2:.1f}', (dose >= e1) & (dose < e2)), (f'dose >= {e2:.1f}', dose >= e2)):
        mm = m & sel; ((t11, T11),), dz = D1.draws([v11[mm]], den[mm], place[mm])
        P(f"  beside, dose tertile {nm}: {int(mm.sum())} hosts, {len(set(place[mm]))} places: R'(V11) {t11:.3f} [{D1.q(T11)[0]:.3f}, {D1.q(T11)[1]:.3f}] (draws den <= 0: {dz:.1%})")
    for t, v in (('D1', 'V3'), ('D5', 'V5'), ('D7', 'V7'), ('D9', 'V9')):
        Y = ZX[t]; Vy = list(Y[rd[0]]['vers']); bx = max(float(np.nanmax(np.abs(gs(Y, Vy, r, 'BARE') - gs(ZR, VR, r, 'BARE')))) for r in rd); bx > 1e-3 and L.stop(f'{t} BARE bridge > 1e-3')
        x = sc(Y, Vy, v) - sc(Y, Vy, 'BARE'); mx = m & np.isfinite(x); ((ax, AX), (a11, A11)), _ = D1.draws([x[mx], v11[mx]], den[mx], place[mx]); rx = AX / A11
        P(f"  beside, re-based: R'({v}, {t}) / R'(V11) = {ax / a11:.3f} [{D1.q(rx)[0]:.3f}, {D1.q(rx)[1]:.3f}] on {int(mx.sum())} hosts (R'({v}) {ax:.3f}, R'(V11) {a11:.3f} there)")
    pr = []
    for r_ in rd:
        f = lambda v: gs(Z, VV, r_, v) - gs(Z, VV, r_, 'BARE'); d_ = gs(ZR, VR, r_, 'MOVED') - gs(ZR, VR, r_, 'PLACM')
        pr.append(f'{r_.split("__")[-1]} ' + '/'.join(f'{np.nansum(f(v)[m]) / np.nansum(d_[m]):.2f}' for v in ('V1', 'V11')))
    P("  beside: R' per reader V1/V11 (points): " + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
