"""
(with the two 0814 npz: a print-only table of the mean per side and region, 0814 pooled as in analyse)"""
import hashlib, json, os, sys
PROPS = ('LEVEL', 'SPREAD', 'SKEW', 'SPECK', 'FINE', 'LAYERS', 'DEPTH', 'FIBRE')
PRED = dict(LEVEL='NO GAP or INK (small)', SPREAD='INK', SKEW='INK', SPECK='INK or BOTH', FINE='NO GAP', LAYERS='OPEN', DEPTH='INK', FIBRE='PAPYRUS or NO GAP')
TEACHER = ("Outlines were chosen by the teacher model, so 'INK' here means 'in the outlined stroke and not in the papyrus beside it'; "
           "a papyrus feature that the teacher took for ink would look the same (the checker, CHECKED 15:17).")
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
A, Y, stem = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]; here = os.path.dirname(os.path.abspath(__file__))
f3 = lambda v: f'{v:+.3f}'
rg = lambda r: f'{f3(r[0])} [{f3(r[1])}, {f3(r[2])}]'
L = []; P = L.append
P('lab core RESULT (report-only; CPU; no reader). What real 0814 ink carries in the stroke CORE that today\'s paint lacks, against two bare controls.')
P('REGROUPED AFTER THE FILED WORDS WERE SEEN (PREREG_AMENDMENT_1, CHECKED by the checker 15:53): letters grouped by their own scroll, m by scroll. The filed run (cells, both scrolls mixed) is CORE_RESULT_ASFILED.txt and stands as filed. If G2 fails on 0814 alone, (b) stays UNINFORMATIVE; no further regrouping (the checker).')
P('READ FIRST: ' + TEACHER + ' This qualifies every line below, G2 included: "bare" means "no labelled ink".')
P('Lines marked [ADDED AFTER] were added after the regrouped numbers were seen, on a fresh-context skeptic\'s review (16:4x); they change no word, gate or number above them.')
P(f'PREREG_CORE.md {md5f(os.path.join(here, "PREREG_CORE.md"))} + PREREG_AMENDMENT_1.md {md5f(os.path.join(here, "PREREG_AMENDMENT_1.md"))} (letters grouped by their own scroll, m by scroll) | INPUTS.txt {md5f(os.path.join(here, "INPUTS.txt"))} (the checker CHECKED 15:17) | core_props.py {A["code"]} | make_core_result.py {md5f(os.path.abspath(__file__))} | measured with core_props.py {A.get("measure_code")}')
P('')
P('GATES')
for c, v in A['cells'].items():
    g = v['g1']; e = lambda k, f: format(g[k], f) if k in g else 'n/a'
    P(f'  G1 {c}: {"PASS" if g["pass"] else "FAIL"}: letters equal to lab halo todayL {g.get("items_equal", "n/a")}; max |num() - TODAY-MM| REAL {e("max_abs_REAL", ".1e")}, TODAY {e("max_abs_TODAY", ".1e")}; '
      f'finite {e("finite_share", ".3f")}; loaded {v["loaded"]} {v["loaded_by_scroll"]}, kept {v["kept"]} {v["kept_by_scroll"]}, left out {v["left"]}, {v["places"]} places{"" if v["limit"] == 700 else " LIMITED to " + str(v["limit"]) + " components, NOT fit_paintv's 700"}')
P('  G1 scope [ADDED AFTER]: it covers the letter list and the REAL / TODAY num() values only; the OWN crops behind dC (and so behind G2) are outside it.')
P(f'  G2 ink visible in the core (LEVEL dC > 0 at 95 %, 0814): {A["G2_ink_visible"]} | G3 paint present (LEVEL dT > 0 at 95 %): {A["G3_paint_present"]} | G4 synthetic: {"PASS" if Y["G4_pass"] else "FAIL"} {Y["got"]}')
po = A['pool_0814']; P(f'  0814 = every PHerc0814 letter of the three cells: {po["letters"]} letters (by cell {po["per_cell"]}), {po["places"]} places (segments), {po["duplicates_dropped"]} duplicates dropped; 2,000 place draws, seed 9101')
ok_all = A['G1_all_pass'] and Y['G4_pass']; P('  => words below are ' + ('VALID' if ok_all else 'NOT VALID (a gate failed)') + ('' if A['G2_ink_visible'] else "; G2 failed: the core mean shows no ink: (b) UNINFORMATIVE"))
P('')
P('(a) HOW MUCH OF THE GAP IS THE PAPYRUS? per property on 0814, means over letters with 99.4 % place ranges (Bonferroni over 8)')
P('    gap = dC - dT (real core vs bare core of the same window, minus paint vs its host); dR = papyrus beside the letter vs beside the bare place (ring m..m+8, m = 8 px); s = gap - dR')
W = A['words_0814']
for p in PROPS:
    w = W[p]; r = w['ranges994']; sh = w['share_dR_over_gap']
    P(f'  {p:7s} {w["word"]:8s} gap {rg(r["gap"])}  dR {rg(r["dR"])}  s {rg(r["s"])}' + (f'  papyrus share dR/gap {sh[0]:+.2f} [{sh[1]:+.2f}, {sh[2]:+.2f}] (95 %)' if sh else '') + f'   (prediction: {PRED[p]})')
miss = [p for p in PROPS if W[p]['word'] not in PRED[p].replace(' (small)', '').split(' or ')]
P(f'  Predictions: {len(miss)} of 8 predicted words missed ({", ".join(miss)}). The papyrus-share prediction could not be checked: (a) is UNANSWERED, there is no gap to split (this is not "0 % papyrus").')
P('  What NO GAP means here [ADDED AFTER]: dT is very precise (about +-0.007), so the gap\'s noise is all dC\'s. In LEVEL this test cannot tell today\'s paint from no paint, or from twice today\'s paint '
  f'(the gap range {rg(W["LEVEL"]["ranges994"]["gap"])} holds both -dT and +dT). In the other seven, |dT| <= 0.010, so gap ~ dC: neither real ink nor paint differs measurably from label-free papyrus. NO GAP is not evidence that the paint matches real 0814 ink.')
P('  Resolution [ADDED AFTER]: gaps beyond these 99.4 % ends, in units of the bare core\'s letter-to-letter sd (OWN_CORE), are excluded; smaller ones, including the paint\'s whole LEVEL effect '
  f'({W["LEVEL"]["ranges994"]["dT"][0] / A["own_core_sd"]["LEVEL"]:.2f} sd), are not:')
P('    ' + '  '.join(f'{p} [{W[p]["ranges994"]["gap"][1] / A["own_core_sd"][p]:+.2f}, {W[p]["ranges994"]["gap"][2] / A["own_core_sd"][p]:+.2f}]' for p in PROPS))
EXTRA = {}
P('')
P('(b) CORE MARKS of real 0814 ink: (a) word INK or BOTH, dC excludes 0 and dC - dR excludes 0, both in the gap\'s direction (99.4 %). Size in units of the bare core\'s letter-to-letter sd.')
marks = [p for p in PROPS if W[p]['mark']]
if not A['G2_ink_visible']: P('  UNINFORMATIVE (G2 failed): the outlined 0814 cores were not measurably brighter than label-free spots of their own window (absence of evidence: the 95 % range also holds the paint\'s +dT), nor than the papyrus beside them (see the [ADDED AFTER] core-vs-ring line below).')
for p in PROPS:
    w = W[p]; r = w['ranges994']; sd = A['own_core_sd'][p]
    if w['word'] in ('INK', 'BOTH'):
        P(f'  {p:7s} {"CORE MARK" if w["mark"] else "not a mark"}: dC {rg(r["dC"])}  dC-dR {rg(r["dCR"])}  dT {rg(r["dT"])}; in bare-core sd ({sd:.3f}): dC {r["dC"][0] / sd:+.2f}, gap {r["gap"][0] / sd:+.2f}')
if not any(W[p]['word'] in ('INK', 'BOTH') for p in PROPS): P('  no property has the word INK or BOTH: no core mark')
P('  ' + TEACHER)
P('')
P('PRINTED ONLY (decide nothing): words at 99.4 % as in (a); the ranges shown are 95 %. Prints from fewer than 5 places show no words or ranges [ADDED AFTER].')
for n, lab in (('c1A_0814', '0814 letters of cell 1A'), ('c1B_0814', '0814 letters of cell 1B'), ('c0B_0814', '0814 letters of cell 0B'), ('ring2_0814', '0814, ring one step out (m+8..m+16]'), ('all_0139', '0139: every PHerc0139 letter of the three cells (m = 12 px)')):
    sz = A.get('print_sizes', {}).get(n) or (A['pool_0139'] if n == 'all_0139' else None); lab = lab + (f' ({sz["letters"]} letters, {sz["places"]} places)' if sz else '')
    if sz and sz['places'] < 5: P(f'  {lab}: TOO FEW PLACES TO READ: words and ranges suppressed'); continue
    if n not in A['prints']: P(f'  {lab}: not computed (cell missing or fewer than 2 letters / places)'); continue
    Wn = A['prints'][n]; P(f'  {lab}:')
    for p in PROPS:
        r9 = Wn[p]['r95']; P(f'    {p:7s} {Wn[p]["word"]:8s} gap {rg(r9["gap"])}  dR {rg(r9["dR"])}  dC {rg(r9["dC"])}  dT {rg(r9["dT"])}')
P('')
if len(sys.argv) > 6:
    import numpy as np; sys.path.insert(0, here); import core_props as CP
    F, _, _, _ = CP.pool_scroll({c: np.load(p) for c, p in zip(('0B', '1A', '1B'), sys.argv[4:7])}, 'PHerc0814'); M = np.nanmean(F, 0)
    P('MEAN PER SIDE AND REGION on 0814 (print-only; the 0814 letters pooled as above; normalised units, each side by its own window)')
    P('  ' + ' ' * 11 + ' '.join(f'{p:>8s}' for p in PROPS))
    for k, c in enumerate(CP.COMBOS): P(f'  {c:11s}' + ' '.join(f'{v:8.3f}' for v in M[k]))
    P('')
    P('CHECKS [ADDED AFTER] (print-only, decide nothing; same letters, place bootstrap seed 9101 unless named)')
    Zs = {c: np.load(p) for c, p in zip(('0B', '1A', '1B'), sys.argv[4:7])}
    Li = PROPS.index('LEVEL'); g = lambda F, c: F[:, CP.COMBOS.index(c)]
    for sc, lab in (('PHerc0814', '0814'), ('PHerc0139', '0139')):
        Fs, pl, _, _ = CP.pool_scroll(Zs, sc); B, npl = CP.boot({'cr': g(Fs, 'REAL_CORE') - g(Fs, 'REAL_RING')}, pl)
        lo, hi = CP.rng_(B['cr'][1], 95)[:, Li]; n = np.unique(pl, return_counts=True)[1]; eff = n.sum() ** 2 / (n ** 2).sum()
        EXTRA[lab] = dict(core_minus_own_ring_LEVEL=[float(B['cr'][0][Li]), float(lo), float(hi)], letters=int(len(Fs)), places=int(npl), effective_places=float(eff), largest_place=int(n.max()))
        P(f'  {lab}: outlined core minus its own ring (m..m+8 px) LEVEL {f3(B["cr"][0][Li])} [{f3(lo)}, {f3(hi)}] (95 %); {len(Fs)} letters, {npl} places, effective places {eff:.1f} (largest place {n.max()} letters)')
    Fs, pl, _, _ = CP.pool_scroll(Zs, 'PHerc0814'); D = CP.diffs(Fs); ends = []
    for s in (1, 2, 3, 4):
        Bs, _ = CP.boot({'gap': D['gap']}, pl, seed=s); ends.append(CP.rng_(Bs['gap'][1], 99.4)[:, Li])
    EXTRA['level_gap_994_other_seeds'] = [[float(x) for x in e] for e in ends]
    P('  0814 LEVEL gap, 99.4 % ends with bootstrap seeds 1-4 (the tails rest on ~6 of 2,000 draws): ' + '; '.join(f'[{f3(e[0])}, {f3(e[1])}]' for e in ends) + ' (no word changes: every range holds 0)')
    r39 = A['prints']['all_0139']; d39 = r39['LEVEL']['r95']['dC']; u14 = W['LEVEL']['r95']['dC'][2]
    P(f'  0139 (print-only): the outlined cores are brighter than label-free spots of their window, LEVEL dC {rg(d39)} (95 %; {A["pool_0139"]["letters"]} letters, {A["pool_0139"]["places"]} places), above 0814\'s 95 % upper end ({f3(u14)}).')
    P(f'  Edges: the paint\'s edge leaks measurably on 0139 (dT FINE {rg(r39["FINE"]["r95"]["dT"])}), so any future FINE or FIBRE mark needs an edge control. On 0814 the outlined core shows no level step against its ring (line above), so FINE / FIBRE NO GAP there is not an edge artefact.')
    no = {s: sum(v['left'][s]['no_own'] for v in A['cells'].values()) for s in ('PHerc0814', 'PHerc0139')}; ld = {s: sum(v['loaded_by_scroll'][s] for v in A['cells'].values()) for s in no}
    EXTRA['no_own_spot'] = {s: [no[s], ld[s]] for s in no}
    P(f'  Who is left out: {no["PHerc0814"]} of {ld["PHerc0814"]} PHerc0814 letters ({100 * no["PHerc0814"] / ld["PHerc0814"]:.0f} %) had no own-window bare spot, against {no["PHerc0139"]} of {ld["PHerc0139"]} PHerc0139 letters ({100 * no["PHerc0139"] / ld["PHerc0139"]:.1f} %). Why is not measured.')
P('Per-letter values: out/core_{0B,1A,1B}.npz, F[letter, side x region, property]; replay: see FINAL.md.')
open(stem + '.txt', 'w').write('\n'.join(L) + '\n')
json.dump(dict(added_after=EXTRA, analyse=A, synthetic_gate=dict(G4_pass=Y['G4_pass'], got=Y['got'], expected=Y['expected']), marks=marks, teacher_sentence=TEACHER, predictions=PRED, valid=ok_all), open(stem + '.json', 'w'), indent=1)
print('\n'.join(L))
