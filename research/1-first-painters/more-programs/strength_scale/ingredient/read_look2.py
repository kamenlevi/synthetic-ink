"""lab ingredient look 2 reader (the test rules-2; PF0 amendment 4 item 2 and item 10). Read ONCE, when RP 1A's four files are complete.
Look 2 = look 1's scores (1B's four RP readers on 1A's half: run_p1/P1__T3__RP__1B__s13*.npz, X_h1a) plus RP 1A's four readers on 1B's half
(OUT1A/P1A__<reader>.npz, X_h1b): 925 letters on 40 places. D1-D3 decided at 99.58 % (one-sided .025 / 6); report-only lines 97.5 %.
RESAMPLING, STRATIFIED BY CELL (each cell's readers score only the other half): cell k (k = 0: 1A's half, 1B's readers; k = 1: 1B's half,
1A's readers) gets its own draws, ingstats.Boot(places_k, 4, 4000, seed (9402, k)): places resampled within the cell, readers within the
cell. For a line L, per draw d:
  per_k[d, r] = sum_p W_k[d, p] m_k[r, p] / D_k[d], with W_k[d, p] = (place count in draw d) x sqrt(items of p), D_k[d] = sum_p W_k[d, p]
  v_k[d] = reader-count-weighted mean over r of per_k[d, r]    (exactly ingstats.Boot.level within the cell)
  v[d] = (D_0[d] v_0[d] + D_1[d] v_1[d]) / (D_0[d] + D_1[d])   (the pooled place-weighted mean; at the point: every place of both cells by sqrt(N))
A share = v(kill)[d] / v(base)[d] inside each draw, on the items both lines have (per cell). Words name the look: 'NECESSARY (look 2: both cells)';
each cell's own line beside (report-only); 'rests mainly on one cell' if one cell's NEC - BT point is <= 0 where look 2 says NECESSARY.
Controls (102) 2: C5 unchanged; C0 = look 1's replay (C0.json) AND RP 1A's W-vs-forward check for each reader (OUT1A/C0_1A__<reader>.json, all four); C4 = the filed plants (look 1's
files), as (101) 4; C1 and C2 on look 2's own letters, each cell beside. A word from look 1 stands whatever look 2 shows.
"""
import json, os, sys, glob, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ingstats as ST, read_ingredient as RI
LV, BANDS, BN, PAINT, TAG, c2p = RI.LV, RI.BANDS, RI.BN, RI.PAINT, RI.TAG, RI.c2p
LOOK2 = 'look 2: both cells'; CELLS = ("1A's half, 1B's readers", "1B's half, 1A's readers")
def level_den(B, L):
    """ingstats.Boot.level, also returning D[d] = sum over the cell's places of (count x sqrt(N))"""
    R, n = L.shape; G = len(B.u); m = np.full((R, G), np.nan); N = np.zeros(G)
    for p in range(G):
        k = B.g == p; v = L[:, k]; ok = np.isfinite(v).all(0)
        if ok.any(): m[:, p] = v[:, ok].mean(1); N[p] = ok.sum()
    w = np.sqrt(N); have = N > 0; W = B.cp[:, have] * w[have]; num = W @ np.nan_to_num(m[:, have]).T; den = W.sum(1, keepdims=True)
    per = num / np.maximum(den, 1e-12); return (per * B.cr).sum(1) / B.cr.sum(1), den[:, 0]
class Look2:
    def __init__(s, comps): s.B = [ST.Boot(c, 4, ST.NB, (9402, k)) for k, c in enumerate(comps)]
    def level(s, Ls):
        """Ls = [L_0, L_1] (readers, items) per cell -> pooled value per draw, and each cell's own value per draw"""
        vd = [level_den(b, L) for b, L in zip(s.B, Ls)]; num = sum(v * d for v, d in vd); den = sum(d for _, d in vd)
        return num / np.maximum(den, 1e-12), [v for v, _ in vd]
    def share(s, nums, dens):
        """per draw: pooled num / pooled den, on the items both lines have within each cell"""
        cm = [ST.common(n, d) for n, d in zip(nums, dens)]; vn, _ = s.level([c[0] for c in cm]); vd, _ = s.level([c[1] for c in cm])
        return np.where(np.abs(vd) > 1e-9, vn / np.where(np.abs(vd) > 1e-9, vd, 1), np.nan)
def load_cell(pat, k):
    F = sorted(glob.glob(pat)); len(F) == 4 or sys.exit(f'{pat}: {len(F)} of 4 reader files: not complete, not read')
    Z = [np.load(f) for f in F]; M = [json.loads(str(z['meta'])) for z in Z]
    len({json.dumps(m['code'], sort_keys=True) for m in M}) == 1 or sys.exit('readers ran different code')
    all(np.array_equal(z[f'row_{k}'], Z[0][f'row_{k}']) and np.array_equal(z[f'comp_{k}'], Z[0][f'comp_{k}']) for z in Z) or sys.exit(f'readers scored different {k} items')
    S = {r: {str(v): z[f'X_{k}'][q] for q, v in enumerate(z[f'ver_{k}'])} for r, z in enumerate(Z)}
    return F, Z, M, S, Z[0][f'comp_{k}'].astype(str)
def main(out1, out1a):
    pr = lambda *a: print(*a, flush=True); md5 = RI.md5
    F0, Z0, M0, S0, c0 = load_cell(f'{out1}/P1__T3__RP__1B__s13*.npz', 'h1a'); F1, Z1, M1, S1, c1 = load_cell(f'{out1a}/P1A__*.npz', 'h1b')
    not (set(c0) & set(c1)) or sys.exit('a place is in both cells'); S = [S0, S1]; LK = Look2([c0, c1])
    R = {'tag': TAG, 'look': LOOK2, 'files': {os.path.basename(f): md5(f) for f in F0 + F1}, 'code': [M0[0]['code'], M1[0]['code']], 'test rules': 'the test rulesb9dc6'}
    pr(f'lab ingredient LOOK 2 (both cells): what frozen real-ink readers rely on in faint 0814 letters | {TAG}')
    pr(f'  cell 0 ({CELLS[0]}): {len(c0)} letters, {len(set(c0))} places | cell 1 ({CELLS[1]}): {len(c1)} letters, {len(set(c1))} places | together {len(c0) + len(c1)} on {len(set(c0)) + len(set(c1))}')
    for f, m in zip(F0 + F1, M0 + M1): pr(f'  {os.path.basename(f)} md5 {md5(f)} | weights {m["weights"][:8]}')
    pr('1. WHAT DECIDES THE INSTRUMENT (the test rules')
    toy = json.load(open(f'{HERE}/logs/toy_test_v3.json')); c5 = bool(toy['all_pass'] and toy['code']['toy_test.py'] == '4a622b9c0e0b942adaa4d2c88d44d877')
    c0a = json.load(open(f'{out1}/C0.json')); C0B = [json.load(open(f)) for f in sorted(glob.glob(f'{out1a}/C0_1A__*.json'))]; len(C0B) == 4 or sys.exit(f'{len(C0B)} of 4 C0_1A files')
    c0b = {'pass': all(c['pass'] for c in C0B), 'max_d': max(c['max_d'] for c in C0B), 'readers': [c['reader'] for c in C0B]}; c0ok = bool(c0a['pass'] and c0b['pass'])
    pr(f'  C5 toy v3 as filed: {"PASS" if c5 else "FAIL"} | C0 look 1 replay: {"PASS" if c0a["pass"] else "FAIL"} | C0 RP 1A (W path vs full forward, own training half): {"PASS" if c0b["pass"] else "FAIL"} {c0b.get("max_d")}')
    Zp = Z0; Sp = {r: {str(v): z['X_plant'][q] for q, v in enumerate(z['ver_plant'])} for r, z in enumerate(Zp)}; Bp = ST.Boot(Zp[0]['comp_plant'].astype(str), 4)
    Spp = {r: dict(own=Sp[r]['plant'], ownfill=Sp[r]['plantfill'], target=Sp[r]['pspot'], **{f'rm_{q}': Sp[r][f'prm_{q}'] for q in BANDS + ('bright',)}, **{f'bt_{q}': Sp[r][f'pbt_{q}'] for q in BANDS + ('bright',)}) for r in Sp}
    pbl = ST.line(Spp, 'own', 'ownfill'); pb = ST.rng_(Bp.level(pbl), .975); seen = bool(pb[1] > 0)
    psh = {q: ST.lines_for(Spp, q, Bp, pbl, .975)['share_975'] for q in BANDS} if seen else {}
    c4 = bool(psh['coarse'][0] >= .75 and psh['coarse'][1] > 0 and psh['fine'][0] <= .25 and psh['mid'][0] <= .25) if seen else None
    pr(f'  C4 the filed plants (1B readers): base {ST.fmt(pb)} -> ' + (('seen; ' + ', '.join(f'{BN[q]} {ST.fmt(v)}' for q, v in psh.items()) + f' -> {"PASS" if c4 else "FAIL"}') if seen else 'PLANT NOT SEEN (a finding; stops nothing)'))
    ctl = bool(c5 and c0ok and (c4 if seen else True)); note = '' if seen else ' | no real-reader plant check was possible'; R.update(C5=c5, C0=[c0a, c0b], C4=dict(base=pb, seen=seen, shares=psh, pass_=c4), instrument_ok=ctl)
    bl = [ST.line(s, 'own', 'ownfill') for s in S]; vb, vbc = LK.level(bl); base = ST.rng_(vb, .975); c1 = base[1] > 0; R['C1_base'] = dict(both=base, cells=[ST.rng_(v, .975) for v in vbc])
    pr(f'  C1 BASE own - ownfill, look 2 (97.5 %): {ST.fmt(base)} -> {"PASS" if c1 else "FAIL"} | cells: ' + ' / '.join(ST.fmt(ST.rng_(v, .975)) for v in vbc))
    R['bands'] = {}; pr(f'2. WORDS, {LOOK2} ({LV * 100:.2f} %: one-sided .025 / 6, three properties x two looks, filed 102) | {TAG}')
    for p in BANDS:
        nec = [ST.line(s, 'own', f'rm_{p}') for s in S]; bt = [ST.line(s, 'target', f'bt_{p}') for s in S]; cm = [ST.common(a, b) for a, b in zip(nec, bt)]; kill = [a - b for a, b in cm]
        vk, vkc = LK.level(kill); vbt, vbtc = LK.level(bt); sh = LK.share(kill, bl)
        o = dict(nec_minus_bt=ST.rng_(vk, LV), share=ST.rng_(sh, LV), share_975=ST.rng_(sh, .975), bare_twin=ST.rng_(vbt, .975), nec=ST.rng_(LK.level(nec)[0], .975),
                 cells=[dict(nec_minus_bt=ST.rng_(vkc[k], .975), share=ST.rng_(ST.share(LK.B[k], kill[k], bl[k]), .975), bare_twin=ST.rng_(vbtc[k], .975)) for k in (0, 1)])
        c2 = c2p(o['bare_twin'], base); w = ST.words(o, c1, ctl, c2)
        one = w == 'NECESSARY' and any(c['nec_minus_bt'][0] <= 0 for c in o['cells']); w = w + f' ({LOOK2})' + (': rests mainly on one cell' if one else '')
        o.update(word=w, c2=c2, note=note); R['bands'][p] = o
        pr(f'  {BN[p]}: {w}{note} | NEC - BT {ST.fmt(o["nec_minus_bt"])} | share {ST.fmt(o["share"])} (97.5 %: {ST.fmt(o["share_975"])}) | C2 bare twin {ST.fmt(o["bare_twin"])} {"PASS" if c2 else "OPERATION ARTEFACT"}')
        for k in (0, 1): pr(f'      cell {k} ({CELLS[k]}, report-only, 97.5 %): NEC - BT {ST.fmt(o["cells"][k]["nec_minus_bt"])} | share {ST.fmt(o["cells"][k]["share"])} | bare twin {ST.fmt(o["cells"][k]["bare_twin"])}')
    rk = sorted(BANDS, key=lambda p: -R['bands'][p]['share_975'][0]); R['ranked'] = rk
    pr("  RANKED (look 2; share of BASE, point and 97.5 % range) with the painter's line (the painter lab decides):")
    for p in rk: pr(f'    {BN[p]} {ST.fmt(R["bands"][p]["share_975"])} | {R["bands"][p]["word"]} | paint: {PAINT[p]}')
    f = f'{out1a}/READ_LOOK2.json'; json.dump(R, open(f, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); pr(f'saved {f} md5 {md5(f)}')
if __name__ == '__main__': main(*sys.argv[1:3])
