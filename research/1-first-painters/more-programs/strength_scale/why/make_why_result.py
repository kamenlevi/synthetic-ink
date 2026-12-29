"""lab why: builds WHY_RESULT.txt / .json from out/*.json (T1, T1b, T1c, T2, T2b_H / T2b_L, T345, T5b, T5c, T6; T7*.json if run).
Numbers come only from those files, except the context lines quoted from other labs' files (named beside them). Wording is fixed here.
"""
import json, os, sys, time, hashlib
H = os.path.dirname(os.path.abspath(__file__)); O = f'{H}/out'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
L = lambda n: json.load(open(f'{O}/{n}.json')) if os.path.exists(f'{O}/{n}.json') else None
f3 = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
r3 = lambda z: f'{z[0]:.2f} [{z[1]:.2f}, {z[2]:.2f}]'
T1, T345, T2, T6, T7i, T7ii = (L(n) for n in ('T1', 'T345', 'T2', 'T6', 'T7i', 'T7ii'))
T5b, T1b, T5c, T1c, T2bH, T2bL = (L(n) for n in ('T5b', 'T1b', 'T5c', 'T1c', 'T2b_H', 'T2b_L'))
SKEPTIC1 = ("first review (fresh-context subagent, read only, 14:15-14:29, RESULT_HYGIENE checks 1-8): claim 1 (memory) SURVIVES WITH CHANGES; claim 2 (T6) SURVIVES WITH CHANGES; "
            "claim 3 ('not depth / outlines / texture') REFUTED AS WORDED -> rewritten 'not flagged by the filed rules, not excluded'; claim 4 SURVIVES WITH CHANGES; the lever SURVIVES WITH CHANGES "
            "(a lead to try the swap recipe; mechanism not shown). Its most serious weakness: nothing in this lab tests that memory CAUSES the gap; the swap also lifted 0139 at .068, where memory was small. "
            "Adopted: every wording edit it required; numbers fixed (host = own window 99.6 %, moved-label gains +.09..+.13); own-spot and full bank checks put on file (T1c); "
            "fake-bank control outputs filed (out/fake/); the pre-registered 'memory vs place share' item, missed by T2's first run, run as T2b; means vs medians labelled.")
SKEPTIC2 = ("second review (fresh-context subagent, read only, 14:46-14:57, on draft v2): READY WITH CHANGES; it refuted none of the pre-registered outcomes (T1 YES, T2 CONFIRMED, T3 / T4 NOT A CANDIDATE, T6 EQUALLY VISIBLE). "
            "Adopted, all: T2b worded as 'draws per place (a noisy proxy) do not account for the scroll difference; per-pixel re-use and host area not matched; trend within 0814 positive but uncertain'; held-out memory "
            "'+.02..+.05 from other readers and a probe, D2's readers not read at held-out places, roughly +.15..+.18 specific'; 'decisive' -> 'cheapest next test' with a rule proposed before the run; lever wording "
            "(host area, re-use and roughness move together); memory check after a short pilot, not before GPU money; fake-bank controls described exactly; 'at least once'; the one-line answer edited as it asked; files rebuilt.")
import random
def matched(T2b, arm, nb=2000, seed=31):
    """descriptive reading of T2b's per-place output: 0814 places whose share of crops lies within 0139's range of shares, share-weighted memory vs 0139's; place bootstrap of the difference"""
    p0 = T2b['cells'][f'{arm}-0B']['per_place']; p1 = T2b['cells'][f'{arm}-1B']['per_place']; mx = max(q['share'] for q in p0); s1 = [q for q in p1 if q['share'] <= mx]
    w = lambda P: sum(q['share'] * q['memory'] for q in P) / sum(q['share'] for q in P); rg = random.Random(seed); bs = sorted(w([rg.choice(s1) for _ in s1]) - w([rg.choice(p0) for _ in p0]) for _ in range(nb))
    return dict(max_share_0139=mx, places_0814=len(s1), of_0814=len(p1), crop_share_0814=sum(q['share'] for q in s1), memory_0814=w(s1), memory_0139=w(p0),
                diff=[w(s1) - w(p0), bs[int(.025 * nb)], bs[int(.975 * nb) - 1]], places_0814_above_0139_max_memory=sum(q['memory'] > max(x['memory'] for x in p0) for q in p1))
draft = '--draft' in sys.argv; out = []; say = out.append; J = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), draft=draft, version='v2 after skeptic review 1')
say(f"lab why RESULT{' (DRAFT v3, after skeptic review 2)' if draft else ''} - why the painter lab's 2D gate reader learns .170 paint ~3x better on PHerc0139 than on PHerc0814")
say(f"made {J['made']} | report-only, unproven | training halves 0B / 1B only (public TRAIN); no LIST_ea1, no V2, no 0A / 1A, no 0211 | pre-registration PREREG_WHY.md (filed 12:51:44, amendments 1-2 before any real-data run)")
c0, c1 = T1['cells']['0B'], T1['cells']['1B']; R6 = T6['results']; m = T2['cells']; d2 = T2['memory_H_1B_minus_0B']; tx = T345['cells']
aw = {c: T1['cells'][c]['items'] * 160 * 160 / (T1['cells'][c]['host_tile_area_mpx'] * 1e6) - 1 for c in ('0B', '1B')}
J['T1'] = dict(ratio=T1['ratio_1B_0B'], area_weighted_overlap=aw); J['T2'] = dict(cells=T2['cells'], diff=d2, rule=T2['rule_M'], sanity=T2['sanity'])
J['T3'] = T345['T3_rule']; J['T4'] = dict(rule=T345['T4_rule'], offset=tx['offset'], paint_centre=tx['paint_centre'], sheet_peak=tx['sheet_peak']); J['T5'] = T345['T5_different']
J['T6'] = dict(rule=T6['rule_T6'], ratio=T6['ratio_H0B_H1B'], diff=T6['H0B_minus_H1B'], results={k: {q: v[q] for q in v if q != 'info'} for k, v in R6.items()})
J['T1c'] = T1c; J['T2b'] = {k: v for k, v in (('H', T2bH), ('L', T2bL)) if v}
MT = {arm: matched(T, arm) for arm, T in (('H', T2bH), ('L', T2bL)) if T}; J['T2b_matched_share'] = MT
say('')
if T1c:
    bk = T1c['bank']; im = ('X0', 'X_H', 'X_L', 'X_BL', 'X_R')
    say("BANK CHECK (the checker's condition; every array, T1c): empty (all-zero) crops bank_0B / bank_1B: " + ', '.join(f"{n} {bk['0B'][n]['empty']} / {bk['1B'][n]['empty']}" for n in im)
        + f" of {bk['0B']['X0']['crops']} each; labels Y and YR hold ink px in every crop ({bk['0B']['Y']['empty']} / {bk['1B']['Y']['empty']}, {bk['0B']['YR']['empty']} / {bk['1B']['YR']['empty']} without);")
    say("     YBL (labels of the blank crops) holds only blank (0) and ignored (255) px, as designed. bank_0B has no DONE.json (its gen2 log ends at 'BL done').")
say('THE GAP (D2, held-out, read by the painter lab): 0139 at .170 +.154 [+.127, +.182] LEARNED; 0814 at .170 +.052 [+.037, +.066] OPEN (CALIB +.049). F1 / F2 rate them equal (.042 / .042; .332 / .361).')
say('')
say("ANSWER (report-only, unproven). What differs between the two training halves, what does not, and what is NOT measured here: which difference CAUSES the gap.")
say("  Order: pre-registered outcomes first (the filed ordering rule, PREREG line 67: rule outcome, then size), post-hoc findings last. The order is NOT a measured share of the gap; no such share is measured.")
say(f" 1. DIFFERS, PRE-REGISTERED (T2 {T2['rule_M']}, T1 {'YES' if T1['ratio_1B_0B']['tile_overlap'] >= 1.5 else 'NO'}): the readers' MEMORY of their own training spots, and the training half's re-use of host papyrus.")
say(f"    D2's own 0814 readers fire on the UNPAINTED papyrus where their letters were painted: memory {f3(m['H-1B']['memory'])} at .170 and {f3(m['L-1B']['memory'])} at .068, against {m['H-0B']['memory'][0]:+.3f} / {m['L-0B']['memory'][0]:+.3f} on 0139 (H difference {f3(d2)}).")
say(f"    About +.02..+.05 of memory also shows at HELD-OUT places, measured with OTHER readers and a per-pixel probe (the painter lab's swap reading, usual recipe: +.048 at .068, +.033 at .170; this lab's NO-PAINT probe {R6['NOPAINT-1B']['nopaint_auc_minus_half'][0]:+.3f});")
say("    D2's own readers were not read at held-out places. So roughly +.15..+.18 of 0814's memory is specific to the training places.")
say(f"    0814's half gives {c1['train_places']} places (0139 {c0['train_places']}); its {c1['items']} painted items sit on {c1['host_tile_area_mpx']} Mpx of host tiles (0139: {c0['items']} on {c0['host_tile_area_mpx']} Mpx). An item's tile px is covered by")
say(f"    {c1['tile_overlap_mean']:.1f} other items' tiles on average (0139 {c0['tile_overlap_mean']:.1f}; item-weighted, as filed: {T1['ratio_1B_0B']['tile_overlap']:.1f}x); per covered host px about {aw['1B']:.1f} vs {aw['0B']:.1f} ({aw['1B'] / aw['0B']:.1f}x).")
say("    0814's readers end with the LOWER training loss (.565 vs .623) while learning its paint less: consistent with memory lowering their loss (records seen before filing).")
say("    T2 is close to a replication: the painter lab's PAIR / MIX readers (sibling recipes, same scrolls) showed 0814 memory +.19..+.24 before I filed; new here are D2's own readers and 0139 at .170.")
say(f"    NOT TESTED: that re-use causes the memory, and that memory causes the low paint gain. 0814 also has {c0['host_tile_area_mpx'] / c1['host_tile_area_mpx']:.1f}x less host area, {c0['items'] / c1['items']:.2f}x more draws per item (same steps, fewer items) and papyrus rougher at 1-8 px (band energy 1.4-1.6x).")
if T2bH:
    q = T2bH['cells']['H-1B'] if 'H-1B' in T2bH['cells'] else None
    if q: say(f"    Within 0814, memory against each place's share of crops (the pre-registered report item, T2b; no rule): Spearman over {q['places']} places {f3(q['spearman_share_memory'])} at .170"
                  + (f", {f3(T2bL['cells']['L-1B']['spearman_share_memory'])} at .068" if T2bL else '') + f" (positive in both arms; both ranges take in 0: low power with 21 places); bigger-share half of places {q['memory_bigger_half_of_places']:+.3f} vs smaller {q['memory_smaller_half_of_places']:+.3f} at .170.")
    if 'H' in MT: mh = MT['H']; say(f"    At MATCHED per-place share (0814's {mh['places_0814']} of {mh['of_0814']} places whose share lies within 0139's range, {100 * mh['crop_share_0814']:.0f} % of its crops), 0814's memory is still {mh['memory_0814']:+.3f} vs 0139's {mh['memory_0139']:+.3f}"
                         f" (difference {f3(mh['diff'])}; descriptive reading of T2b's per-place output, post hoc). So draws per place (the bank's crop share,")
    if 'H' in MT: say("    a noisy proxy: 480 crops, several places on a few crops) do not account for the scroll difference; per-pixel re-use and host area per place were NOT matched, and within 0814 the trend is")
    if 'H' in MT: say("    positive but uncertain. What makes 0814's spots memorable is open (candidates, untested: less host area per place, more re-use per px, rougher papyrus, other scroll-wide factors).")
say(f" 2. EQUAL, PRE-REGISTERED (T6 {T6['rule_T6']}): PER-PIXEL visibility. A non-linear per-pixel probe, trained and read on disjoint places, sees the .170 paint about as well on 0814 as on 0139")
say(f"    (gain {R6['H-1B']['gain'][0]:+.3f} vs {R6['H-0B']['gain'][0]:+.3f}; ratio 0139 / 0814 {T6['ratio_H0B_H1B']:.2f}; difference {f3(T6['H0B_minus_H1B'])}); lab sim2's linear observer agrees (+.042 / +.042).")
say(f"    SPATIAL visibility is NOT excluded: the probe is weak (its 0139 gain is about a quarter of the 0139 reader's own-spot gain {m['H-0B']['gain'][0]:+.3f}), and lab sim2's untrained conv net sees 0139's paint 1.45-2.22x better (3 seeds, post hoc).")
say(f" 3. NOT FLAGGED BY THE FILED RULES, NOT EXCLUDED: depth (T4 {T345['T4_rule']}: difference {f3(tx['offset']['diff_1B_0B'])} layers; the range still holds +1.5, the low end of my filed prediction; the paint centre alone sits")
say(f"    {f3(tx['paint_centre']['diff_1B_0B'])} layers deeper on 0814), outlines (T3 {T345['T3_rule']}: ink px ratio {r3(tx['ink_px']['ratio_1B_0B'])}, its point outside my filed prediction [0.7, 1.3]; compactness {r3(tx['compactness']['ratio_1B_0B'])}),")
say(f"    papyrus texture (T5: {'no ratio range wholly outside [0.67, 1.5]' if not T345['T5_different'] else T345['T5_different']}, but 0814 is rougher at 1-8 px: band energy 1.4-1.6x).")
if T5b: say(f" 4. DIFFERS, POST HOC, SIZE UNMEASURED: stroke-scale contrast. Against its papyrus, 0814's paint has {r3(T5b['cells']['band_1_4_ratio']['ratio_1B_0B'])} of 0139's 1-4 px contrast (paint smoother inside the letter, papyrus rougher, same geometry;")
say("    T5b, descriptive, no rule). Nothing here splits the gap between 1 and 4.")
say("  SWAP CONTEXT (the painter lab's letter swap, UNCHECKED by the checker, tuning ground, nothing tuned on it): the swap took 0814 at .170 from +.048 to +.130 [+.090, +.171] LEARNED (0139's usual recipe +.154).")
say("    It also lifted BOTH scrolls at .068 by similar amounts (0814 +.040 [+.025, +.055], 0139 +.029 [+.018, +.039]) although their usual memory differs ~7-fold (+.191 vs +.026 [-.009, +.062]); at .068 the two end")
say("    equal under the swap (+.046 / +.042; usual +.006 / +.013). So the swap's gain is not memory removal alone, and whether memory carries most of the .170 gap is NOT shown: 0139 at .170 was not in the swap.")
say('')
say('EVIDENCE, by candidate (each with its pre-registered test and rule)')
say("(a)+(e) TRAINING SET AND THE READERS' MEMORY OF THEIR OWN TRAINING SPOTS (T1, T2, T2b)")
say(f"  T2 memory of unpainted own spots (D2's own readers, CPU, on their own training half; AUC on the crop WITHOUT paint - .50):")
for k, v in T2['cells'].items(): say(f"     {k}: memory {f3(v['memory'])} | own-spot gain {f3(v['gain'])} | {v['places']} places, {v['crops']} crops | per crop Spearman(memory, gain) {v['spearman_mem_gain']:+.2f}")
say("     (Spearman(memory, gain) shares AUC on the unpainted crop with opposite signs, so its negative values are partly built in: printed, not used as evidence.)")
say(f"     memory H-1B minus H-0B {f3(d2)} -> RULE M: {T2['rule_M']} (sanity: H-0B own-spot gain >= .08 and above H-1B: {T2['sanity']}). Prediction (H-1B +.15..+.30, H-0B <= +.08): met.")
say("     the checker's note: memory is measured with the labels of PAINTED spots (the letter's px vs blank px >= 8 px away, on the same crop without its paint), and at .170 and .068 the SAME spots are used.")
for arm, T2b in (('H', T2bH), ('L', T2bL)):
    if not T2b: say(f"  T2b ({arm} arm): pending"); continue
    for k, q in T2b['cells'].items():
        say(f"  T2b {k}: per place memory vs the place's share of the bank's crops (share {q['share_range'][0]:.3f}..{q['share_range'][1]:.3f}): Spearman over {q['places']} places {f3(q['spearman_share_memory'])};"
            f" memory, bigger-share half of places {q['memory_bigger_half_of_places']:+.3f} vs smaller-share half {q['memory_smaller_half_of_places']:+.3f} | same numbers as T2: max |diff| {T2b['determinism'][k]['max_abs_diff']:.0e}")
for arm, mh in MT.items(): say(f"  T2b matched share ({arm}): 0814 places with share <= 0139's max ({mh['max_share_0139']:.3f}): {mh['places_0814']} of {mh['of_0814']}, {100 * mh['crop_share_0814']:.0f} % of crops, memory {mh['memory_0814']:+.3f} vs 0139 {mh['memory_0139']:+.3f}, difference {f3(mh['diff'])} (place bootstrap); 0814 places above 0139's highest place memory: {mh['places_0814_above_0139_max_memory']} of {mh['of_0814']}.")
say("     (T2b: pre-registered as a report-only item of T2 (PREREG line 28), missed by T2's first run, run after the skeptic review with T2's code unchanged; no rule was filed, none applied. The matched-share reading is post hoc.)")
say(f"  T1 what each cell trained on (item metadata): 0139 {c0['train_windows']} windows / {c0['train_places']} places, {c0['items']} painted items, host tiles cover {c0['host_tile_area_mpx']} Mpx, an item's tile px is covered by {c0['tile_overlap_mean']:.1f} other items' tiles (p95 {c0['tile_overlap_p95']:.0f});")
say(f"     0814 {c1['train_windows']} windows / {c1['train_places']} places, {c1['items']} items, host tiles cover {c1['host_tile_area_mpx']} Mpx, {c1['tile_overlap_mean']:.1f} other tiles (p95 {c1['tile_overlap_p95']:.0f}) -> re-use ratio {T1['ratio_1B_0B']['tile_overlap']:.1f}x (rule >= 1.5: YES).")
say(f"     Area-weighted (items x 160 x 160 / covered px - 1): {aw['0B']:.1f} vs {aw['1B']:.1f}. Places ratio {T1['ratio_1B_0B']['places']:.2f}, mid + strong letters ratio {T1['ratio_1B_0B']['letters_mid_strong']:.2f} (prediction <= 0.6: met).")
say(f"     distinct letters 0139 / 0814: faint {c0['bins']['faint']['letters']} / {c1['bins']['faint']['letters']}, mid {c0['bins']['mid']['letters']} / {c1['bins']['mid']['letters']}, strong {c0['bins']['strong']['letters']} / {c1['bins']['strong']['letters']} (a strong 0814 letter is used {c1['bins']['strong']['uses_per_letter']:.0f} times, 0139 {c0['bins']['strong']['uses_per_letter']:.0f}).")
say("  Records (zero compute; seen before filing): training loss (chance .693): 0139 L .675 H .623; 0814 L .577 H .565, i.e. 0814's readers lower the loss more while learning its paint less, even at .068 (gain .004).")
say("     PAIR / MIX readings (the painter lab): memory 0814 +.19..+.24 at .068 / .170, held-out spots +.02 / +.05; 0139 +.03..+.07 at .068. Paired blanks raised 0814's loss (.560 -> .615 at .170) but left its memory (+.223 -> +.205).")
ctl = T6['control_H_minus_L']
say("(d) VISIBILITY TO A NON-LINEAR PROBE ON DISJOINT PLACES (T6: scikit-learn HGB on 101 per-pixel features (17 layers x 5 blurs + local sd, gradient, coherence, depth, DoG energy), 2 place folds, seed 7171;")
say("     gain = AUC on the painted crop - AUC on the same crop unpainted, at the fold's held-out places; 'linear baseline' = a SEPARATE logistic regression on the 85 linear features, same rows):")
for k in ('H-0B', 'L-0B', 'H-1B', 'L-1B'): say(f"     {k}: probe gain {f3(R6[k]['gain'])} | linear baseline {f3(R6[k]['gain_linear'])} | probe AUC on unpainted held-out crops - .5 {f3(R6[k]['auc_unpainted'])}")
say(f"     NO-PAINT probe (trained on unpainted crops, painted-spot labels): 0139 {f3(R6['NOPAINT-0B']['nopaint_auc_minus_half'])}, 0814 {f3(R6['NOPAINT-1B']['nopaint_auc_minus_half'])}")
say(f"     H-0B minus H-1B {f3(T6['H0B_minus_H1B'])}, ratio {T6['ratio_H0B_H1B']:.2f}; control H - L: 0139 {f3(ctl['0B'])}, 0814 {f3(ctl['1B'])} -> RULE T6: {T6['rule_T6']} (prediction ratio < 1.5: met). T7 not run (amendment 2).")
say(f"     The linear baseline did NOT land near F1 as PREREG expected ({R6['H-0B']['gain_linear'][0]:+.3f} / {R6['H-1B']['gain_linear'][0]:+.3f} vs F1 .042 / .042) and rates 0814's paint MORE visible; lbfgs did not converge in 500 iterations at least once (logs/t6.log; Python prints a repeated warning once).")
say(f"     The probe is weak against the reader (0139 reader's own-spot gain {m['H-0B']['gain'][0]:+.3f}): 'equally visible' is said of per-pixel features; spatial shape is not tested by any rule here.")
say(f"(c) DEPTH of the paint against the sheet (T4): paint centre - sheet peak: 0139 {f3(tx['offset']['c0B'])}, 0814 {f3(tx['offset']['c1B'])} layers; difference {f3(tx['offset']['diff_1B_0B'])} -> {T345['T4_rule']} (rule: range excludes 0 and |point| >= 1).")
say(f"     Filed prediction +1.5..+3 not met, but the range holds +1.5: not excluded. Paint centre difference {f3(tx['paint_centre']['diff_1B_0B'])} layers; sheet peak difference {f3(tx['sheet_peak']['diff_1B_0B'])} (noisy).")
say(f"     same paint strength in both (q0 level of the crops' paint {f3(tx['paint_level_q0']['c0B'])} / {f3(tx['paint_level_q0']['c1B'])}); 0814's paint sits MORE on q0's core layers (energy share 0139 {tx['paint_core_share']['c0B'][0]:.2f} vs 0814 {tx['paint_core_share']['c1B'][0]:.2f}).")
say("     My lab scale lead (real public ink peaks at layer 8 vs 11) is not shown to carry over to the paint.")
say(f"(b) OUTLINES (T3): thickness ratio 0814 / 0139 {r3(tx['thickness']['ratio_1B_0B'])}, ink px per crop {r3(tx['ink_px']['ratio_1B_0B'])} -> {T345['T3_rule']} (rule: a range wholly outside [0.8, 1.25]).")
say(f"     Filed prediction (thickness [0.85, 1.15], ink px [0.7, 1.3]): the ink-px point is outside it. Compactness ratio {r3(tx['compactness']['ratio_1B_0B'])} (0814 {tx['compactness']['c1B'][0]:.2f} vs 0139 {tx['compactness']['c0B'][0]:.2f}).")
say(f"     0814's crops hold fewer labelled blank px ({tx['blank_px']['c1B'][0]:.0f} vs {tx['blank_px']['c0B'][0]:.0f}) and more ignored px ({tx['ignored_px']['c1B'][0]:.0f} vs {tx['ignored_px']['c0B'][0]:.0f}).")
band = lambda k: r3(tx[k]['ratio_1B_0B'])
say(f"(d) PAPYRUS TEXTURE (T5, non-linear statistics): no statistic is DIFFERENT by the filed rule (ratio range wholly outside [0.67, 1.5]). 0814 is rougher at stroke scale: band energy 1-2 px {band('band 1-2 px energy')}, 2-4 px {band('band 2-4 px energy')},")
say(f"     4-8 px {band('band 4-8 px energy')}, gradient energy {band('gradient energy')}, fibre coherence {band('fibre coherence')}, layer coupling {band('neighbouring layers corr')} (ratios 0814 / 0139).")
say("  NOTE on all ratios in T3, T5, T5b, T5c: a ratio is of the two cells' per-crop MEDIANS (place bootstrap); cell values printed beside them are MEANS.")
if T5b:
    g = lambda k: T5b['cells'][k]; J['T5b_descriptive'] = T5b['cells']; pu = g('pattern_over_uniform')
    say(f"(d') THE PAINT'S OWN PATTERN AT STROKE SCALE (T5b, DESCRIPTIVE, added after T345, not pre-registered, no rule; t5b_paint_pattern.py):")
    say(f"     same mean strength (q0 level), similar plain / blurred SNR against the papyrus ({f3(g('snr_plain')['c0B'])} vs {f3(g('snr_plain')['c1B'])}; blur 2: {f3(g('snr_blur2')['c0B'])} vs {f3(g('snr_blur2')['c1B'])}),")
    say(f"     but at stroke scale (1-4 px band-pass) the paint-to-papyrus ratio on 0814 is {r3(g('band_1_4_ratio')['ratio_1B_0B'])} of 0139's (2-8 px: {r3(g('band_2_8_ratio')['ratio_1B_0B'])}). Split:")
    say(f"       letter geometry (a flat fill of the same masks): ratio {r3(g('uniform_fill_band_rms')['ratio_1B_0B'])} -> not the geometry;")
    say(f"       the paint's own internal pattern (its 1-4 px energy over a flat fill's): means 0139 {pu['c0B'][0]:.2f} vs 0814 {pu['c1B'][0]:.2f} (ratio of means {pu['c1B'][0] / pu['c0B'][0]:.2f}), ratio of medians {r3(pu['ratio_1B_0B'])};")
    say(f"       papyrus roughness at 1-4 px: ratio {r3(g('papyrus_band_rms')['ratio_1B_0B'])}. 0814's paint is smoother inside the letter (fill coherence {g('fill_coherence')['c0B'][0]:.2f} vs {g('fill_coherence')['c1B'][0]:.2f}; lag-3 correlation {g('lag3_corr')['c0B'][0]:.2f} vs {g('lag3_corr')['c1B'][0]:.2f}).")
if T5c:
    h = lambda c, k: T5c['cells'][c][k]; J['T5c_descriptive'] = T5c['cells']
    say(f"(d'') REAL INK AT STROKE SCALE (T5c, DESCRIPTIVE, added after T5b; X_R real letters of the same source windows, declared as a depth reference: second use, disclosed):")
    say(f"     q-level of real ink: 0139 {f3(h('0B', 'REAL')['level'])}, 0814 {f3(h('1B', 'REAL')['level'])} (paint .170: {h('0B', 'PAINT_H')['level'][0]:+.3f} / {h('1B', 'PAINT_H')['level'][0]:+.3f}; .068: {h('0B', 'PAINT_L')['level'][0]:+.3f} / {h('1B', 'PAINT_L')['level'][0]:+.3f}).")
    say(f"     1-4 px texture excess over the same-location null: real 0139 {f3(h('0B', 'REAL_minus_NULL_excess_1_4'))}, real 0814 {f3(h('1B', 'REAL_minus_NULL_excess_1_4'))}; paint .170 {f3(h('0B', 'PAINT_H_minus_NULL_excess_1_4'))} / {f3(h('1B', 'PAINT_H_minus_NULL_excess_1_4'))}.")
    say("     So 0139's real ink is as strong as the .170 paint and textured; 0814's real ink shows no q0 contrast and no texture excess in these crops, so its stroke-scale pattern cannot be read here.")
if T1b:
    a, b = T1b['cells']['0B'], T1b['cells']['1B']; J['T1b_descriptive'] = T1b['cells']
    say(f"(a') SAME-LETTER RE-USE (T1b, DESCRIPTIVE, added after T1, no rule): same-letter tiles over an item's tile 0139 {a['same_letter_tile_overlap_mean']:.2f} vs 0814 {b['same_letter_tile_overlap_mean']:.2f}; items lying > half over the same letter's other tiles {100 * a['share_items_over_own_letter']:.0f} % vs {100 * b['share_items_over_own_letter']:.0f} %;")
    say(f"     so most of 0814's re-use is OTHER letters over the same host px. Host = the letter's own window for {100 * a['host_is_own_window']:.1f} % vs {100 * b['host_is_own_window']:.1f} % of items.")
if T1c:
    s0, s1 = T1c['own_spot']['0B'], T1c['own_spot']['1B']
    say(f"(a'') OWN SPOT (T1c, DESCRIPTIVE, after the skeptic review): items hosted in their own window 0139 {s0['hosted_in_own_window']} of {s0['items']}, 0814 {s1['hosted_in_own_window']} of {s1['items']} (the rest in another window of the same scroll);")
    say(f"     within 16 px of their own original spot {s0['own_within_16px']} / {s1['own_within_16px']}, within 80 px {s0['own_within_80px']} / {s1['own_within_80px']}; median distance {s0['median_distance_own_window']:.0f} / {s1['median_distance_own_window']:.0f} px.")
    say("     Windows of one segment do not overlap (1024-px grid, checked); windows of different segments are taken as different papyrus (not checked). So 'memory' is not the letter's own real ink under it.")
say("(e) INPUT NORMALISATION: the reader's input is (raw - window median) / window IQR, and the paint strength is set in the same units, so the paint-to-texture ratio does not depend on it;")
say(f"     window IQR 0139 {tx['iqr']['c0B'][0]:.1f} / 0814 {tx['iqr']['c1B'][0]:.1f}, median {tx['median']['c0B'][0]:.1f} / {tx['median']['c1B'][0]:.1f}. Not a candidate (no test beyond this reading).")
say("LABEL QUALITY (the painter lab's mention): not tested here (no clean test in these inputs).")
say('')
say("CONTEXT FROM OTHER LABS (their numbers, not re-checked here; report-only, mostly post hoc):")
say("  lab sim2 (messages 13:1x-13:23, BOARD 13:13:38 / 13:23:39; SIM2_RESULT_PROBE.txt): per-pixel linear observer (17 layers x 6 blurs, place-split) +.0420 vs +.0421 at .170, letter matched filter d'(q) .33 vs .36,")
say("     realised strength .156 vs .162 (no gap). A linear probe on an UNTRAINED net S's last 24 channels: 0139 > 0814 at .170 in 3 of 3 random nets, ratios 2.22 / 1.45 / 2.11 (mean 1.9; full runs 3.2); ~0 at .068.")
say("     An observer fitted on REAL ink and read on paint: .170 0139 +.048 vs 0814 +.025. Moved-label gains (labels turned 180 deg in the same crop) +.09..+.13 in 0814 for every paint variant (also .068), -.03..+.05 in 0139.")
say("  the painter lab 12:31:04 (CHECK_PLACE 5bfc9e89): P4's real-ink 'layers together' signature holds on 0139 (-.006 / -.008 / -.010) but not on 0814 (-.000 [-.012, +.014] 1A, +.0055 [+.0002, +.0149] 1B; 38 / 49 letters).")
say("  the painter lab's LETTER SWAP reading (SWAP_READ.txt d4320106; UNCHECKED by the checker, tuning ground, CONTEXT ONLY, nothing tuned on it; the lead 13:4x), held-out gain usual -> swap (swap minus usual):")
say("     0814 .170 +.048 -> +.130 [+.090, +.171] LEARNED (+.082 [+.051, +.114]); 0814 .068 +.006 -> +.046 (+.040 [+.025, +.055]); 0139 .068 +.013 -> +.042 (+.029 [+.018, +.039]); 0139 .170 not run.")
say("     Own-spot memory usual -> swap: 0814 .170 +.193 -> -.049, 0814 .068 +.191 -> -.022, 0139 .068 +.026 -> -.009; memory at held-out spots (usual): 0814 +.033 (.170) / +.048 (.068), 0139 +.005 (.068).")
say("     Its design (the painter lab 07:31 / 07:46): twin crops of the SAME papyrus, letter A in one and letter B in the other; only px that are ink in exactly one twin are labelled. the painter lab's census: a 'perfect memory'")
say("     (ink share at every px of every window) ranks the usual recipe's labels at .875 (0814) / .898 (0139) and the swap's at .500 / .500.")
say('')
say("THE ONE LEVER (a lead for painting on faint papyrus; its mechanism is NOT shown): MAKE THE PAPYRUS SPOT USELESS FOR PREDICTING THE LABEL.")
say("  Named by the filed rule from the top pre-registered outcome (memory). Strong form: the painter lab's letter-swap twins (the same papyrus carries letter A in one crop and letter B in its twin; only px that are ink in exactly one")
say("  are labelled; perfect memory .875 / .898 under the usual recipe, .500 under the swap). In the swap context (unchecked) it lifted held-out gain on both scrolls at .068 and brought 0814 at .170 to LEARNED;")
say("  whether it works by removing memory or by pairing each label with its own papyrus is not split. Not sufficient at .068: both scrolls stay TOO HARD there (+.046 / +.042).")
say(f"  Weak form, UNTESTED: more host area and places, less re-use per px. A perfect memory is worth nearly the same on both scrolls (.875 / .898), yet only 0814's readers use it; host area")
say(f"  (0814 {c1['host_tile_area_mpx']} vs {c0['host_tile_area_mpx']} Mpx of host tiles, {c1['train_places']} vs {c0['train_places']} places), re-use per px and papyrus roughness move together here, and two scrolls cannot separate them.")
say(f"  Conjecture, not measured: memory weighs more as the paint gets fainter, since it does not depend on the paint (0814 {m['H-1B']['memory'][0]:+.3f} at .170, {m['L-1B']['memory'][0]:+.3f} at .068) while the paint's signal falls (own-spot gain at .068 {m['L-1B']['gain'][0]:+.4f}).")
say("  Cheapest next test (a proposal; the painter lab / the lead / the checker decide): 0139 at .170 under the swap (one cell, 4 seeds), with a rule filed BEFORE the run, e.g.: a scroll gap REMAINS if (0139 swap - 0814 swap)")
say("  has a range above 0; CLOSED only if the range takes in 0 and its top is below about +.05; else OPEN (4 seeds resolve about +-.04; 0814's swap range [+.090, +.171] already holds +.154).")
say("  CLOSED would say the .170 gap depends on the recipe (memory vs pairing still not split); REMAINS would leave a scroll difference, with stroke-scale contrast (the paint's 1-4 px pattern against the")
say("  papyrus's own 1-4 px texture; today's strength is set by the mask-mean q0 level, blind to it) one of several differences still to test.")
say("  Cheap checks for any faint-paint set: the tile-overlap census BEFORE training (seconds, item metadata only); the own-spot memory check AFTER a short pilot training, before the full GPU spend (~25 min CPU, 16 readers);")
say("  the checker's PLACE TEST bar MEMORY < +.05 (the test rules is a filed bar, not shown to predict learning (0139's PAIR / MIX readers read up to about +.07).")
say('')
say("CAVEATS")
say("  - Report-only, unproven. NOTHING here tests that memory causes the gap: the two halves differ together in places, letters, host area, draws per item, papyrus roughness and stroke-scale contrast.")
say("  - T2 reads D2's readers on their OWN training places (fresh cutter crops, as PAIR / MIX do) by design: it measures memory, it is not a held-out score. Labels of painted spots; the same spots at .170 and .068 (the checker).")
say("  - T6's probe is weak (gains ~.03) and its linear baseline missed the 'near F1' expectation; spatial visibility is untested by rule.")
say("  - Added after results, no rules: T1b, T5b (v1, then v2 with the split), T5c (X_R beyond its declared use), T1c (after the skeptic). T2b is a pre-registered report item run late (after the skeptic), code unchanged.")
say("  - t6_probe.py changed at 13:09, after the amendment-1 stamp (md5 6d07cb26 -> c61a9fe4: crop reads batched per 40 crops for speed), before any real-data run; the old file was not kept, so the diff cannot be shown.")
say("  - Seen before filing: D2's training losses and the painter lab's PAIR / MIX memory records (T2 is close to a replication of those readings).")
say("  - 0814 has 21 places: its percentile bootstrap ranges may run narrow. T4 rests on a noisy sheet-peak estimate.")
say("  - Run conditions: T6 was stopped once at 13:25 (CPU starvation: OpenMP 2-thread barrier stalls under background QoS) and rerun from the start with 1 thread, same code and seeds (its H-0B line is identical).")
say("    T2 / T6 got 'taskpolicy -B -p' at 13:41 (the lead's yes; little effect; no restart because CPUs 0-5 would pass the lead's 85 % guard). No number depends on it.")
say("  - T2b's crop share is a noisy proxy for draws per place (480 crops); per-pixel dose (draws per host area) and blank-crop exposure were not matched.")
say("  - Other labs' numbers are theirs, not re-checked here; the swap reading is UNCHECKED by the checker (its own header: tuning ground, not a result).")
say('')
say("RESULT HYGIENE (8 checks)")
held = R6['NOPAINT-1B']['nopaint_auc_minus_half'][0]
say(f"  1 NULL: T2 memory = AUC on the crop WITHOUT paint - .50, same code on 0139 ({m['H-0B']['memory'][0]:+.3f}); memory at HELD-OUT places (+.02..+.05 on 0814, from OTHER readers and a probe: swap reading +.033 / +.048, NO-PAINT probe {held:+.3f}) is the null for a cue")
say("    that is not tied to the training spots: 0814's own-spot memory is well above it. T6 gain = painted minus the same crop unpainted; NO-PAINT probe; the L arm; T5c a same-location null.")
say("  2 SELECTION: nothing picked by its own values; all 16 readers and all 480 crops a cell; probe places split by a filed seed (7171); T7 skipped by the pre-filed amendment 2.")
say("    Claim 4 rests only on analyses added after results (T5b, T5c; marked descriptive). The pre-registered 'memory vs place share' item was missed by T2's first run and run late as T2b.")
say(f"  3 POSITIVE CONTROL: T2 sanity {'passed' if T2['sanity'] else 'FAILED'} (0139 own-spot gain {m['H-0B']['gain'][0]:+.3f} >= .08 and above 0814's {m['H-1B']['gain'][0]:+.3f}); T6 control passed (H > L in both cells: the probe sees the .068 -> .170 step);")
say("    fake bank (out/fake/, made 12:56-13:12 before the real runs): T345 recovered a planted depth offset 2 as +1.997 [+1.985, +2.008] (T4 CANDIDATE) and flagged the planted texture difference (T5 DIFFERENT);")
say("    fake_t2 was a NULL run (fake readers not trained on the fake bank: memory ~0, sanity failed, rule UNINFORMATIVE, as it should be); fake_t6b planted EQUAL paint in both cells (gains ~+.2..+.6, H > L,")
say("    EQUALLY VISIBLE): a detection check, not a planted difference. NOT shown: that T2 recovers a planted memory, or that T6 can see a planted visibility difference (spatial or per-pixel).")
say("  4 LEAKAGE: training halves only (no 0A / 1A, LIST_ea1, V2, 0211); probe trained and read on disjoint place halves; each cell's readers read only on their own cell.")
sd = {c: [x for k, v in T2['cells'].items() if k.endswith(c) for x in v['seed_memory']] for c in ('0B', '1B')}
say(f"  5 NOISE AS SIGNAL: memory difference {f3(d2)}; per-seed memory 0139 {min(sd['0B']):+.3f}..{max(sd['0B']):+.3f}, 0814 {min(sd['1B']):+.3f}..{max(sd['1B']):+.3f}. T4's null partly reflects a noisy sheet peak.")
say("  6 MULTIPLE TRIES: each pre-registered test ran once to completion (T6 restarted once for speed, identical first line); amendments 1-2 before any real data; t6_probe.py speed change after the stamp disclosed.")
say("  7 UNCERTAINTY: 95 % place bootstraps (2,000 draws) throughout; 45 places (0139) and 21 (0814). No interval exists for how the gap splits between candidates, and no split is claimed.")
say("  8 WORDING: report-only; the cause is stated as NOT measured; outcomes not flagged are 'not excluded'; the swap is context only; the lever's mechanism is not shown.")
say(f"SKEPTIC REVIEW: {SKEPTIC1}")
say(f"  {SKEPTIC2}")
say('')
say('FILES (md5)')
files = ['INPUTS.txt', 'INPUTS_MD5.txt', 'PREREG_WHY.md', 'PREREG_STAMP.txt', 'SKEPTIC_BRIEF.md', 'why_common.py', 't1_counts.py', 't1b_same_letter.py', 't1c_checks.py', 't2_memory.py', 't2b_place_share.py', 't345_stats.py',
         't5b_paint_pattern.py', 't5c_real_texture.py', 't6_probe.py', 'run_why.sh', 'run_why_B2.sh', 'run_t2b.sh', 'make_why_result.py', 'make_fake_bank.py'] \
    + [f'out/{n}.json' for n in ('T1', 'T1b', 'T1c', 'T345', 'T5b', 'T5b_v1', 'T5c', 'T2', 'T2b_H', 'T2b_L', 'T6', 'T7i', 'T7ii')] + ['out/T2b_H_percrop.npz', 'out/T2b_L_percrop.npz'] \
    + [f'out/fake/{n}' for n in sorted(os.listdir(f'{O}/fake'))] + ['logs/chain.log', 'logs/t2.log', 'logs/t6.log', 'logs/t6_run1_starved.log', 'logs/t2b_H.log', 'logs/t2b_L.log', 'logs/t1c.log']
J['files'] = {f: md5(f'{H}/{f}') for f in files if os.path.exists(f'{H}/{f}')}
for f, hh in J['files'].items(): say(f'  {hh}  {f}')
say('REPLAY (the checker), from LABS/LAB_SCALE_0211/why, env PYTHONDONTWRITEBYTECODE=1; FL = python, AR = LABS/OTHERWORK/.venv/bin/python (read-only, scikit-learn):')
say('  $FL -I -B t1_counts.py X.json (seconds) | $FL -I -B t1b_same_letter.py X.json (seconds) | $FL -I -B t1c_checks.py X.json (~1 min) | $FL -I -B t345_stats.py X.json (~1 min) | $FL -I -B t5b_paint_pattern.py X.json (~10 s) | $FL -I -B t5c_real_texture.py X.json (~1 min)')
say('  OMP_NUM_THREADS=2 $FL -I -B t2_memory.py X.json (~25 min of 2 free cores) | OMP_NUM_THREADS=2 $FL -I -B t2b_place_share.py X.json --arms H (then --arms L; ~8 min each) | OMP_NUM_THREADS=1 $AR -I -B t6_probe.py main X.json (~25-40 min of 1 free core)')
say('  then $FL -I -B make_why_result.py (reads out/*.json). Everything ran at nice 17 (shown as 20) + taskpolicy -b (T2 / T6 -B from 13:41); wall times today were long (background band starved).')
text = '\n'.join(out)
json.dump(J, open(f'{H}/WHY_RESULT.json', 'w'), indent=1, default=float); open(f'{H}/WHY_RESULT.txt', 'w').write(text)
print(text)
