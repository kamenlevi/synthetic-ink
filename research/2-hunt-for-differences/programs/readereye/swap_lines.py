"""lab readereye4 SWAP reading ((223) ee5f3f4d section 3; ADDENDUM_SWAP_READEREYE4.md). One reading: refuses if logs/swap_lines.txt exists. Existing scores only (out/RE, readereye 96c47a32), no new painting.
SCORE, readers averaged per host (as every filed line), on the RE hosts where BARE, PLACM and MOVED are finite for all 8 readers. Joint place bootstrap: the multinomial place weights of d1_lines.draws (4000, seed 196, 95 %),
one weight matrix shared by all lines; each line = (W @ place sums of x) / (W @ place host counts) = the host mean.
LINE: SC(PLACM) - SC(BARE): SWAP INVISIBLE iff the 95 % interval lies within +-.005; SWAP VISIBLE iff it excludes 0 with |point| >= .005; otherwise UNRESOLVED ((223) 3).
Beside, no word: SC(MOVED) - SC(BARE); the reference MOVED - PLACM; (PLACM - BARE) / (MOVED - PLACM) from the same draws; the same lines on D11's 275 hosts (logs/PF0_D11.json v1 & v11);
PLACM - BARE per reader (that reader's host means, same weights)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L
np = L.np; HERE = os.path.dirname(os.path.abspath(__file__)); OUTF = os.path.join(HERE, 'logs', 'swap_lines.txt'); BAND = .005
def wts(place, nb=4000, seed=196):
    P_ = sorted(set(place)); g = np.searchsorted(P_, place); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float); return g, W, len(P_)
def mean_draws(x, g, W, nP): return float(x.mean()), (W @ np.bincount(g, weights=x, minlength=nP)) / (W @ np.bincount(g, minlength=nP).astype(float))
q = lambda B: (np.quantile(B, .025), np.quantile(B, .975))
def word(pt, lo, hi): return 'SWAP INVISIBLE' if (lo >= -BAND and hi <= BAND) else 'SWAP VISIBLE' if ((lo > 0 or hi < 0) and abs(pt) >= BAND) else 'UNRESOLVED'
def main():
    os.path.exists(OUTF) and L.stop('SWAP has already been read: no second reading')
    ZR, mr = L.load('RE'); rd = sorted(ZR); VR = list(ZR[rd[0]]['vers']); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    S = {v: np.stack([ZR[r]['SC'][VR.index(v)] for r in rd]) for v in ('BARE', 'PLACM', 'MOVED')}; A = {v: S[v].mean(0) for v in S}
    m = kp & np.isfinite(A['BARE']) & np.isfinite(A['PLACM']) & np.isfinite(A['MOVED'])
    PF = json.load(open(os.path.join(HERE, 'logs', 'PF0_D11.json'))); m11 = np.zeros(len(place), bool)
    for r_ in PF['rows']:
        if r_['v1'] and r_['v11']: m11[r_['i']] = True
    out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f"SWAP ((223) ee5f3f4d 3), SCORE from out/RE (code {mr[rd[0]]['code']}), {len(rd)} readers averaged: {int(m.sum())} hosts, {len(set(place[m]))} places; joint place bootstrap 4000, seed 196, 95 %; band +-{BAND}")
    for tag, mm in (('', m), (" beside, D11's 275 hosts:", m & m11)):
        g, W, nP = wts(place[mm]); x = {k: A[a][mm] - A[b][mm] for k, a, b in (('PB', 'PLACM', 'BARE'), ('MB', 'MOVED', 'BARE'), ('MP', 'MOVED', 'PLACM'))}; D = {k: mean_draws(v, g, W, nP) for k, v in x.items()}
        pt, B = D['PB']; lo, hi = q(B)
        if not tag: P(f'  LINE SC(PLACM) - SC(BARE) = {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {word(pt, lo, hi)}')
        else: P(f'  {tag} ({int(mm.sum())} hosts) SC(PLACM) - SC(BARE) = {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] (no word)')
        P(f"  {'beside' if not tag else '   '}: SC(MOVED) - SC(BARE) = {D['MB'][0]:+.4f} [{q(D['MB'][1])[0]:+.4f}, {q(D['MB'][1])[1]:+.4f}]; reference MOVED - PLACM = {D['MP'][0]:+.4f} [{q(D['MP'][1])[0]:+.4f}, {q(D['MP'][1])[1]:+.4f}]; (PLACM - BARE) / (MOVED - PLACM) = {pt / D['MP'][0]:.2f} [{q(B / D['MP'][1])[0]:.2f}, {q(B / D['MP'][1])[1]:.2f}]")
    g, W, nP = wts(place[m]); pr = []
    for j, r in enumerate(rd):
        xr = S['PLACM'][j][m] - S['BARE'][j][m]; pt, B = mean_draws(xr, g, W, nP); pr.append(f'{r.split("__")[-1]} {pt:+.4f} [{q(B)[0]:+.4f}, {q(B)[1]:+.4f}]')
    P('  beside, per reader SC(PLACM) - SC(BARE): ' + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
