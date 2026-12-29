"""lab ingredient LOOK 3 reader (PF0_LOOK3.md; the judge the test rules; the judge the test rulesff916a: CELL 0 ALONE DECIDES, as filed: RP 1B on
1A's half, its base (own - ownfill), C1 on cell 0's non-bright letters, C2's bound and the calibration rung from cell 0. Printed beside,
report-only: cell 1 with the filed base and with the fill-free base own - t1, and the pooled lines; cell 1 uses cell 0's rung. Resampling as read_look2.py: stratified by cell; within a cell, places
(weighted by sqrt(letters)) and then readers; the cells pooled by their place weight. Tag: A's test letters (A scored them; A's faint hint came from them).
--calib  ONCE, when the 4 calibration files exist (bare twins only; no letter is scored). For each deciding edit E and ladder step s: the twin
  line t1 - T1_E@s on the first twins of the BRIGHT letters (2 readers per cell). C2 as (101) against BASE = own - ownfill of the DECIDING
  letters (b <= 0, with a twin) from the saved look-1 / look-2 scores of all 8 readers. The strength of E = the largest step whose twin line
  passes C2; if none, .25 and E is OPERATION ARTEFACT (calibration): no word. -> OUT/STRENGTHS.json
main  ONCE, when the 8 main files exist. Deciding letters: b <= 0 with a twin, both cells pooled; all letters with a twin beside (report-only).
  NEC = own - L_E, BT = the mean over the letter's twins of (t_k - Tk_E), DiD = NEC - BT; share = DiD / BASE.
  CONTROLS first: C0 (replay + edit path in every file), C5' (ops3 tests pass on this ops3.py), C1 BASE (97.5 % lower end above 0).
  WORDS as (101), one-sided .025 / 4 (Bonferroni over the four edits): NECESSARY (look 3) if DiD's lower end at LV4 = 1 - .025 / 4 is above 0;
  OPERATION ARTEFACT: NO WORD UNTIL AUDITED if C2 fails on BT (97.5 %); else NOT SHOWN NECESSARY AT THIS SIZE (look 3); ': rests mainly on one
  cell' where one cell's DiD point is <= 0. Beside each word: what the edit leaves of each band's power on real bare twins (L3_LETTERS.json
  'power_left', the checker 22:59): the edits overlap, so a word for one edit does not separate the bands. REPORT-ONLY: all letters; each cell; logits (the same lines on the pre-sigmoid map); Z_SHIFT +-2
  (the mean of both directions, letter and twin 1); SUFFICIENCY CLUE where the twin GAINS (BT's 97.5 % upper end below 0).
"""
import glob, json, os, sys
from statistics import NormalDist
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ingstats as ST, read_look2 as RL
EDITS = ('fine_xy', 'mid_xy', 'z_blur', 'qmatch'); LADDER = (1., .5, .25); LV4 = 1 - .025 / len(EDITS); Z4 = NormalDist().inv_cdf(LV4); TAG = RL.TAG
SAVED = HERE   # the folder of this study's saved look-1 / look-2 score files (tests point it elsewhere)
NAME = dict(fine_xy='XY FINE (under 6.3 px, plane only, blurred in place)', mid_xy='XY MIDDLE (6.3-25 px, plane only, removed in place)', z_blur='Z (blur across the layers only)',
            qmatch='SPREAD (per layer, quantile-matched to the bare ring, order kept)')
class Strat:
    """read_look2.Look2 with the readers per cell as a parameter"""
    def __init__(s, comps, nread, seed=9402): s.B = [ST.Boot(c, nread, ST.NB, (seed, k)) for k, c in enumerate(comps)]
    def level(s, Ls):
        vd = [RL.level_den(b, L) for b, L in zip(s.B, Ls)]; num = sum(v * d for v, d in vd); den = sum(d for _, d in vd); return num / np.maximum(den, 1e-12), [v for v, _ in vd]
    def share(s, nums, dens):
        cm = [ST.common(n, d) for n, d in zip(nums, dens)]; vn, _ = s.level([c[0] for c in cm]); vd, _ = s.level([c[1] for c in cm])
        return np.where(np.abs(vd) > 1e-9, vn / np.where(np.abs(vd) > 1e-9, vd, 1), np.nan)
def saved_cells(rows_by_cell):
    """this study's saved look-1 / look-2 own and ownfill for the given rows, all 8 readers: per cell {reader: {own, ownfill}}"""
    out = []
    for k, (pat, kk) in enumerate((('run_p1/P1__T3__RP__1B__s13*.npz', 'h1a'), ('run_1a/P1A__T3__RP__1A__s12*.npz', 'h1b'))):
        fs = sorted(glob.glob(f'{SAVED}/{pat}')); len(fs) == 4 or sys.exit(f'cell {k}: {len(fs)} saved files'); d = {}
        for r, f in enumerate(fs):
            z = np.load(f); v0 = [str(v) for v in z[f'ver_{kk}']]; pos = {int(x): q for q, x in enumerate(z[f'row_{kk}'])}
            d[r] = {v: np.array([z[f'X_{kk}'][v0.index(v), pos[x]] for x in rows_by_cell[k]]) for v in ('own', 'ownfill', 'target', 'tgtfill')}
        out.append(d)
    return out
def letters(out):
    J = json.load(open(f'{out}/L3_LETTERS.json')); return J, [{d['row']: d for d in J['cells'][str(k)]} for k in (0, 1)]
def calib(out):
    pr = lambda *a: print(*a, flush=True); md5 = RL.RI.md5; J, LET = letters(out); S, C, F = [], [], []
    for k, pat in enumerate(('T3__RP__1B__s13*', 'T3__RP__1A__s12*')):
        fs = sorted(f for f in glob.glob(f'{out}/L3C__{pat}.npz') if '__dry' not in f); len(fs) == 2 or sys.exit(f'cell {k}: {len(fs)} of 2 calibration files: not read')
        Z = [np.load(f) for f in fs]; all(np.array_equal(z['row'], Z[0]['row']) for z in Z) or sys.exit('readers scored different twins')
        S.append({r: {str(v): z['X'][q] for q, v in enumerate(z['ver'])} for r, z in enumerate(Z)}); C.append(Z[0]['comp'].astype(str)); F += fs
    dec = [sorted(r for r, d in LET[k].items() if d['b'] <= 0 and d['twins']) for k in (0, 1)]; SV = saved_cells(dec); comps = [np.array([LET[k][r]['comp'] for r in dec[k]]) for k in (0, 1)]
    vb, _ = Strat(comps[:1], 4).level([ST.line(SV[0], 'own', 'ownfill')]); base = ST.rng_(vb, .975); LK, LK1 = Strat(C[:1], 2), Strat(C[1:], 2)   # (116): cell 0 decides
    pr(f'lab ingredient LOOK 3 CALIBRATION (bare twins of bright letters only; no letter scored) | {TAG}')
    for f in F: pr(f'  {os.path.basename(f)} md5 {md5(f)}')
    pr(f'  (116): CELL 0 decides the rung. twins: cell 0 {len(C[0])} (cell 1 {len(C[1])}, beside) | BASE cell 0 (deciding letters {len(dec[0])}, saved scores, 4 readers, 97.5 %) {ST.fmt(base)}')
    R = dict(strength={}, lines={}, base=base, artefact=[], files={os.path.basename(f): md5(f) for f in F}, letters=md5(f'{out}/L3_LETTERS.json'))
    for e in EDITS:
        R['lines'][e] = {}; pick = None
        for s in LADDER:
            v, _ = LK.level([ST.line(S[0], 't1', f'T1_{e}@{s}')]); t = ST.rng_(v, .975); c2 = RL.RI.c2p(t, base); v1, _ = LK1.level([ST.line(S[1], 't1', f'T1_{e}@{s}')]); t1 = ST.rng_(v1, .975)
            R['lines'][e][str(s)] = dict(twin=t, c2=c2, cell1_twin_beside=t1)
            pr(f'  {NAME[e]} at {s}: cell 0 twin drop {ST.fmt(t)} -> C2 {"PASS" if c2 else "fails"} | cell 1 beside {ST.fmt(t1)}'); pick = s if (pick is None and c2) else pick
        if pick is None: pick = LADDER[-1]; R['artefact'].append(e)
        R['strength'][e] = pick; pr(f'    -> strength {pick}' + (' (no step passes: OPERATION ARTEFACT (calibration), no word)' if e in R['artefact'] else ''))
    f = f'{out}/STRENGTHS.json'; json.dump(R, open(f + '.tmp', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); os.replace(f + '.tmp', f); pr(f'saved {f} md5 {md5(f)}')
def main(out):
    pr = lambda *a: print(*a, flush=True); md5 = RL.RI.md5; J, LET = letters(out); SG = json.load(open(f'{out}/STRENGTHS.json')); S, C, M, F, Bm = [], [], [], [], []
    for k, pat in enumerate(('T3__RP__1B__s13*', 'T3__RP__1A__s12*')):
        fs = sorted(f for f in glob.glob(f'{out}/L3__{pat}.npz') if '__dry' not in f); len(fs) == 4 or sys.exit(f'cell {k}: {len(fs)} of 4 main files: not complete, not read')
        Z = [np.load(f) for f in fs]; Mk = [json.loads(str(z['meta'])) for z in Z]; len({json.dumps(m['code'], sort_keys=True) for m in Mk}) == 1 or sys.exit('readers ran different code')
        all(np.array_equal(z['row'], Z[0]['row']) for z in Z) or sys.exit('readers scored different letters')
        S.append(Z); C.append(Z[0]['comp'].astype(str)); M.append(Mk); F += fs; Bm.append(Z[0]['b'] <= 0)
    RW = [[int(x) for x in S[k][0]['row']] for k in (0, 1)]; SV = saved_cells(RW)
    FL = [np.array([LET[k][x]['twins'][0][2] == 'filed' for x in RW[k]]) for k in (0, 1)]                 # NET: letters whose t1 is the filed target
    for k in (0, 1):
        Sk = {}
        for r, z in enumerate(S[k]):
            d = {str(v): z['X'][q] for q, v in enumerate(z['ver'])}; d.update({'LG_' + str(v): z['XL'][q] for q, v in enumerate(z['ver'])}); d['ownfill'] = SV[k][r]['ownfill']
            d['sv_target'], d['sv_tgtfill'] = SV[k][r]['target'], SV[k][r]['tgtfill']; Sk[r] = d
        S[k] = Sk
    not (set(C[0]) & set(C[1])) or sys.exit('a place is in both cells')
    def sub(Ls, dec): return [np.where(m[None], L, np.nan) for L, m in zip(Ls, Bm)] if dec else Ls
    def lines(e, s, dec, lg=''):
        nec = [np.stack([x[r][lg + 'own'] - x[r][f'{lg}L_{e}@{s}'] for r in sorted(x)]) for x in S]
        bt = [np.stack([np.nanmean([x[r][f'{lg}t{j}'] - x[r][f'{lg}T{j}_{e}@{s}'] for j in (1, 2)], 0) for r in sorted(x)]) for x in S]
        return sub(nec, dec), sub(bt, dec)
    LK, LK0, LK1 = Strat(C, 4), Strat(C[:1], 4), Strat(C[1:], 4); rng = lambda v: ST.rng_(v, .975)        # pooled (beside), CELL 0 (decides, (116)), cell 1 (beside)
    R = {'tag': TAG, 'look': 'look 3', 'test rules': '(111) 1; (116) 60ff916a: cell 0 alone decides', 'files': {os.path.basename(f): md5(f) for f in F}, 'strengths': SG['strength'], 'level': LV4, 'lines': {}}
    pr(f'lab ingredient LOOK 3 (in place; no other papyrus spliced in): what frozen real-ink readers rely on in faint 0814 letters | {TAG}')
    pr(f'  the judge FILED (116): CELL 0 ALONE DECIDES (RP 1B on 1A\'s half), as filed; cell 1 and the pooled lines beside, report-only')
    pr(f'  deciding letters (b <= 0, a twin): cell 0 {int(Bm[0].sum())} on {len(set(C[0][Bm[0]]))} places (cell 1 {int(Bm[1].sum())}, beside); all letters with a twin: {len(C[0])} + {len(C[1])}')
    for f in F: pr(f'  {os.path.basename(f)} md5 {md5(f)}')
    pr('1. CONTROLS (decide first)')
    c0 = all('C0 passed' in m['replay'] and m['edit_path_checks'] > 0 and m['edit_path_max_d'] < 1e-6 for Mk in M for m in Mk)
    tj = json.load(open(f'{HERE}/logs/test_look3_ops.json')); c5 = bool(tj['all_pass'] and tj['code']['ops3.py'] == md5(f'{HERE}/ops3.py') == M[0][0]['code']['ops3.py'])
    bf, b1 = sub([ST.line(x, 'own', 'ownfill') for x in S], True), sub([ST.line(x, 'own', 't1') for x in S], True)
    vb, _ = LK0.level([bf[0]]); base = rng(vb); c1 = base[1] > 0; ctl = bool(c0 and c5)
    net = [np.where((Bm[k] & FL[k])[None], np.stack([S[k][r]['own'] - S[k][r]['ownfill'] - (S[k][r]['sv_target'] - S[k][r]['sv_tgtfill']) for r in sorted(S[k])]), np.nan) for k in (0, 1)]
    bes = dict(cell1_fill=rng(LK1.level([bf[1]])[0]), cell1_own_minus_t1=rng(LK1.level([b1[1]])[0]), pooled_fill=rng(LK.level(bf)[0]),
               net_cell0=rng(LK0.level([net[0]])[0]), net_cell1=rng(LK1.level([net[1]])[0]), net_letters=[int((Bm[k] & FL[k]).sum()) for k in (0, 1)])   # NET: the judge (23:20), report-only
    R.update(C0=c0, C5=c5, C1=dict(base_cell0=base, beside=bes), calibration_artefact=SG['artefact'])
    pr(f'  C0 replay + edit path in all 8 files: {"PASS" if c0 else "FAIL"} | C5\' edit tests on ops3 {M[0][0]["code"]["ops3.py"][:8]}: {"PASS" if c5 else "FAIL"}')
    pr(f'  C1 BASE own - ownfill, CELL 0 deciding letters (97.5 %): {ST.fmt(base)} -> {"PASS" if c1 else "FAIL"} | beside: cell 1 own - ownfill {ST.fmt(bes["cell1_fill"])}, '
       f'cell 1 own - t1 (fill-free) {ST.fmt(bes["cell1_own_minus_t1"])}, pooled {ST.fmt(bes["pooled_fill"])}')
    pr(f'  beside, report-only (the judge 23:20): NET = (own - ownfill) - (target - tgtfill), saved scores, deciding letters whose first twin is the filed target '
       f'({bes["net_letters"][0]} / {bes["net_letters"][1]}): cell 0 {ST.fmt(bes["net_cell0"])}, cell 1 {ST.fmt(bes["net_cell1"])}')
    pr(f'2. WORDS (look 3, CELL 0 alone), deciding letters; {LV4 * 100:.3f} % (one-sided .025 / 4) | {TAG}')
    for e in EDITS:
        s = SG['strength'][e]; o = {'strength': s}
        nec, bt = lines(e, s, True); cm = [ST.common(a, b) for a, b in zip(nec, bt)]; did = [a - b for a, b in cm]
        ln, lt = lines(e, s, True, 'LG_'); lc = [ST.common(a, b) for a, b in zip(ln, lt)]; ldid = [a - b for a, b in lc]
        vd, _ = LK0.level([did[0]])
        d = dict(nec=rng(LK0.level([nec[0]])[0]), twin=rng(LK0.level([bt[0]])[0]), nec_minus_bt=ST.rng_(vd, LV4), did_975=rng(vd), share=rng(LK0.share([did[0]], [bf[0]])), logit_did=rng(LK0.level([ldid[0]])[0]))
        na, ba = lines(e, s, False); ca = ST.common(na[0], ba[0])
        bs = dict(cell1=dict(did=rng(LK1.level([did[1]])[0]), twin=rng(LK1.level([bt[1]])[0]), share_fill=rng(LK1.share([did[1]], [bf[1]])), share_own_t1=rng(LK1.share([did[1]], [b1[1]]))),
                  pooled_did=rng(LK.level(did)[0]), cell0_all_letters_did=rng(LK0.level([ca[0] - ca[1]])[0]), share_net_cell0=rng(LK0.share([did[0]], [net[0]])), share_net_cell1=rng(LK1.share([did[1]], [net[1]])))
        c2 = RL.RI.c2p(d['twin'], base) and e not in SG['artefact']; w = ST.words(d, c1, ctl, c2)
        if w == 'NECESSARY' or w.startswith('NOT SHOWN'): w += ' (look 3, cell 0)'
        o.update(deciding=d, beside=bs, word=w, c2=c2, sufficiency_clue=bool(d['twin'][2] < 0), smallest_visible=ST.smallest_visible(base, d['twin'], Z4)); R['lines'][e] = o
        pw = J.get('power_left', {}).get(f'{e}@{s}'); o['power_left'] = pw
        pr(f'  {NAME[e]}, strength {s}: {w}' + (f'  [leaves on bare twins: fine {pw["fine"]:.2f}, middle {pw["mid"]:.2f}, coarse {pw["coarse"]:.2f} of the power]' if pw else ''))
        pr(f'      letter drop {ST.fmt(d["nec"])} | twin drop {ST.fmt(d["twin"])} (C2 {"PASS" if c2 else "fails"}' + ('; SUFFICIENCY CLUE: the edit alone makes bare papyrus look more like ink' if o['sufficiency_clue'] else '') + ')')
        pr(f'      DiD {ST.fmt(d["nec_minus_bt"])} at {LV4 * 100:.2f} % (97.5 %: {ST.fmt(d["did_975"])}) | share of BASE {ST.fmt(d["share"])} | smallest share visible {o["smallest_visible"]:.2f} | logit DiD {ST.fmt(d["logit_did"])} (report-only)')
        pr(f'      beside, report-only: cell 1 DiD {ST.fmt(bs["cell1"]["did"])}, twin {ST.fmt(bs["cell1"]["twin"])}, share of own - ownfill {ST.fmt(bs["cell1"]["share_fill"])}, '
           f'share of own - t1 {ST.fmt(bs["cell1"]["share_own_t1"])} | pooled DiD {ST.fmt(bs["pooled_did"])} | cell 0 ALL letters DiD {ST.fmt(bs["cell0_all_letters_did"])} | '
           f'share of NET: cell 0 {ST.fmt(bs["share_net_cell0"])}, cell 1 {ST.fmt(bs["share_net_cell1"])}')
    zn = [np.stack([x[r]['own'] - (x[r]['L_z_up2@1.0'] + x[r]['L_z_dn2@1.0']) / 2 for r in sorted(x)]) for x in S]; zt = [np.stack([x[r]['t1'] - (x[r]['T1_z_up2@1.0'] + x[r]['T1_z_dn2@1.0']) / 2 for r in sorted(x)]) for x in S]
    zc = [ST.common(a, b) for a, b in zip(sub(zn, True), sub(zt, True))]; zd = [a - b for a, b in zc]
    R['z_shift'] = dict(cell0_did=rng(LK0.level([zd[0]])[0]), cell0_twin=rng(LK0.level([sub(zt, True)[0]])[0]), pooled_did=rng(LK.level(zd)[0]))
    pr(f'3. REPORT-ONLY: Z_SHIFT +-2 layers (mean of both directions; letter vs twin 1), deciding letters: cell 0 DiD {ST.fmt(R["z_shift"]["cell0_did"])}, twin drop {ST.fmt(R["z_shift"]["cell0_twin"])} | pooled DiD {ST.fmt(R["z_shift"]["pooled_did"])}')
    f = f'{out}/READ_L3.json'; json.dump(R, open(f, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); pr(f'saved {f} md5 {md5(f)}')
if __name__ == '__main__': calib(sys.argv[1]) if '--calib' in sys.argv[2:] else main(sys.argv[1])
