# lab scale, 17 Dec: builds SCALE_RESULT.txt + SCALE_RESULT.json from out/REPORT_BODY.json and out/DIAG_SHIFT.json
# (every number below is read from those files, except the skeptic review's matched-piece lead, quoted with its source).
# v2 12:3x: rewritten after the fresh-context skeptic review (claims weakened / refuted there are reworded here).
#
import json, hashlib, time, os

H = 'LABS/LAB_SCALE_0211'
def md5f(p): return hashlib.md5(open(os.path.join(H, p), 'rb').read()).hexdigest()
def f3(v): return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
def f2(v): return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'

J = json.load(open(f'{H}/out/REPORT_BODY.json')); D = json.load(open(f'{H}/out/DIAG_SHIFT.json'))
o = J['o211']; c = J['control']; tm = J['thick_matched']; rc = J['render_check']; qs = J['q_split_ranges']; pap = J['papyrus']; dr = J['depth_robust']; pu = J['papyrus_by_unit']; da = J['depth_axis']
stamp = time.strftime('%Y-%m-%d %H:%M:%S')
PRE = o['M POOLED (PLACE_E + PLACE_Dm)']; POOL = PRE['strength']; ALL4 = o['M ALL FOUR (double counts)']
C139 = c['PHerc0139']['mine']; C814 = c['PHerc0814']['mine']
RR = {k: o[f'M {k}']['strength'] for k in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D')}
PR = {k: o[f'M pairing {k}'] for k in ('PLACE_E + PLACE_Dm (pre-registered)', 'PLACE_F + PLACE_D', 'PLACE_E + PLACE_D', 'PLACE_F + PLACE_Dm')}
HET = o['M render heterogeneity']; LONLY = o['L-only pieces (ring M drops them)']; S12 = o['M POOLED, stage 1-2 hosts only']
RCs = rc['strength | both papyri, mean of the two differences']; RCa = rc['layers 0..8 share | both papyri, mean of the two differences']
EXT2_NOTE = "the pieces are those at least 4 of 6 readers see, so the strength is that of ink readers can see, likely too high for all ink"
axis_as = [v['corr'][k][0] for v in da.values() for k in ('PHerc0139', 'PHerc0814')]; axis_mi = [v['corr'][k][1] for v in da.values() for k in ('PHerc0139', 'PHerc0814')]
REVIEW = dict(source='fresh-context skeptic subagent, 12:13-12:25; script review/sk4.py (copied from its scratchpad)', within_60_vox='4 of 20 PLACE_E and 6 of 12 PLACE_Dm pieces have a re-render piece within 60 vox',
              matched_paired_diff='papyrus 1 +0.29 +- 0.17 (se), papyrus 2 +0.21 +- 0.17 (se)', caveat='not filed code of mine; the review read the B3 meshes for pairing BEFORE the checker had checked that purpose (INPUTS_ADD1.txt); disclosed to the checker; a lead only')

answer = (f"0211's reader-visible ink projects to about zero on the painter lab's strength scale: {POOL[0]:+.2f} [{POOL[1]:+.2f}, {POOL[2]:+.2f}] on the pre-registered line "
          f"(renders PLACE_E + PLACE_Dm, {PRE['pieces']} pieces, {PRE['places']} places). That point is at 0814's level ({C814[0]:+.3f}; {tm['PHerc0814']['strength'][0]:+.3f} at matched outline thickness) "
          f"and below 0139's ({C139[0]:+.3f}; {tm['PHerc0139']['strength'][0]:+.3f} at matched thickness), but the data cannot place 0211 firmly between them: the other one-mesh-per-papyrus "
          f"pairings give {PR['PLACE_F + PLACE_D'][0]:+.2f}, {PR['PLACE_E + PLACE_D'][0]:+.2f} and {PR['PLACE_F + PLACE_Dm'][0]:+.2f}, and their ranges include 0139's matched value; the four renders do not differ "
          f"beyond noise (p {HET['p']:.2f}); all four together give {HET['weighted_mean']:+.2f} to {ALL4[0]:+.2f}. So: about zero, nearer 0814 at the point estimate only. "
          f"Its papyrus is unlike either: about half the grey contrast (window IQR {pap['window IQR, raw grey']['PHerc0211'][0]:.0f} vs {pap['window IQR, raw grey']['PHerc0139'][0]:.0f} / "
          f"{pap['window IQR, raw grey']['PHerc0814'][0]:.0f}); in the painter lab's IQR units its texture lies beyond 0814, in raw grey near or beyond 0139, so 'closer to' depends on the unit. "
          f"Report-only, unproven; released, not blind.")
short = (f"0211 reader-visible ink ~0 on the painter lab scale: {POOL[0]:+.2f} [{POOL[1]:+.2f},{POOL[2]:+.2f}] pre-registered (0814 {C814[0]:+.3f}, 0139 {C139[0]:+.3f} / {tm['PHerc0139']['strength'][0]:+.3f} thickness-matched); "
         f"other render pairings {PR['PLACE_F + PLACE_D'][0]:+.2f}/{PR['PLACE_E + PLACE_D'][0]:+.2f}/{PR['PLACE_F + PLACE_Dm'][0]:+.2f} (renders not different, p {HET['p']:.2f}) -> nearer 0814 at the point only, not placed firmly; "
         f"papyrus unlike both (half the grey contrast; 'closer to' flips with the unit); skeptic-reviewed; report-only, unproven, released not blind")

L = []; say = L.append
say('SCALE_RESULT - lab scale: where PHerc 0211\'s own ink sits on the painter lab\'s strength scale, and whose papyrus it resembles')
say(f'made {stamp} | report-only, unproven | every 0211 number: released, not blind (the checker filed 11:38, BOARD line 4883) | reviewed by a fresh-context skeptic (12:25), reworded after it')
say('')
say('ANSWER'); say(answer)
say(f'the checker\'s note, word for word: "{EXT2_NOTE}." Nothing was painted on 0211 papyrus.')
say('  (Mine, beside it: the pieces and their rings are chosen by readers on the same scan, so the selection follows the readers\' cue; its sign on the painter lab\'s q is unknown. With a value near zero, "too high" is best read as "overstates how visible all of 0211\'s ink is".)')
say('')
say('WHAT IT MEANS FOR THE GP (report-only, unproven)')
say('- On the pre-registered line 0211\'s reader-visible ink projects to about zero on q, like 0814. Planning for the faint (0814) end is the prudent reading; nothing here shows the faint-ink problem can be skipped. Nothing here shows 0211 is at 0814\'s level either: 0139\'s level is excluded only on the pre-registered pairing.')
say(f'- Whether the render (mesh) changes the visible strength is OPEN. The re-renders mostly carry different reader pieces ({REVIEW["within_60_vox"]}), so "render" and "which pieces" are mixed. The few matched pieces point the same way ({REVIEW["matched_paired_diff"]}; skeptic review, not my filed code). Lead only, read before its purpose was checked (the checker, 12:35).')
say(f'- Why the scale gives ~0: the painter lab\'s weights q are all >= 0 on layers 0..12. On the primary renders 0211\'s pieces are darker than blank papyrus at layers 0..8 ({f3(qs["PHerc0211 layers 0..8"])}; 0139 {qs["PHerc0139 layers 0..8"][0]:+.3f}, 0814 {qs["PHerc0814 layers 0..8"][0]:+.3f}); the band edges were set after seeing the profile, and the darkening is absent on the re-renders. A brighter band at layers 9..13 is not shown ({f3(qs["PHerc0211 layers 9..13"])}).')
say('')
say('NUMBERS (95 % ranges: places redrawn; public = the painter lab\'s places on the FIT half only; 0211 = 512-px blocks of each render)')
say(f'1 CONTROL (public path only) - my code reproduces V2.json (389b632c) exactly: 0139 {f3(C139)} ({c["PHerc0139"]["letters"]} letters, {c["PHerc0139"]["places"]} places); 0814 {f3(C814)} ({c["PHerc0814"]["letters"]} letters, {c["PHerc0814"]["places"]} places); by class identical.')
ph = J['per_half']
say(f'  per half (report-only): 0139 half 0 {f3(ph["PHerc0139 half0"])} ({ph["PHerc0139 half0"][3]}), half 1 {f3(ph["PHerc0139 half1"])} ({ph["PHerc0139 half1"][3]}); 0814 half 0 {f3(ph["PHerc0814 half0"])} ({ph["PHerc0814 half0"][3]}), half 1 {f3(ph["PHerc0814 half1"])} ({ph["PHerc0814 half1"][3]})')
say(f'2 0211, pre-registered ring M (strict ring S kept >= 200 px in only {100 * J["N_keep"]["S"]:.0f} % of pieces; rule fixed in PREDICTIONS.md before any run):')
for k in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D'):
    r = o[f'M {k}']; say(f'    {k:9s} {f3(r["strength"])} ({r["pieces"]} pieces, {r["places"]} places; bare {f3(r["bare"])})' + ('  <- re-render check' if k in ('PLACE_F', 'PLACE_D') else ''))
say(f'    POOLED (pre-registered) {f3(POOL)} ({PRE["pieces"]} pieces, {PRE["places"]} places; real {f3(PRE["real"])}, bare {f3(PRE["bare"])})')
for k, v in PR.items(): say(f'    one mesh per papyrus, {k:34s} {f3(v)} ({v[3]} pieces)')
say(f'    do the four renders differ beyond noise? Cochran Q {HET["Q"]:.2f}, df {HET["df"]}, p {HET["p"]:.2f}; all four: inverse-variance {HET["weighted_mean"]:+.3f}, plain {f3(ALL4)} (letters partly counted twice)')
say(f'    outline eroded 2 / 4 / 8 px: {o["M POOLED_er2"][0]:+.3f} / {o["M POOLED_er4"][0]:+.3f} / {o["M POOLED_er8"][0]:+.3f}; dilated 2 px {o["M POOLED_di2"][0]:+.3f}')
say(f'    other rings: S {f3(o["S POOLED (PLACE_E + PLACE_Dm)"]["strength"])} ({o["S POOLED (PLACE_E + PLACE_Dm)"]["pieces"]} pieces); L {f3(o["L POOLED (PLACE_E + PLACE_Dm)"]["strength"])} ({o["L POOLED (PLACE_E + PLACE_Dm)"]["pieces"]} pieces); the {LONLY[1]} pieces ring L keeps and ring M drops (busy reader surroundings) average {LONLY[0]:+.2f}')
say(f'    bare hosts: {o["M bare stage3"][2]} of {o["M bare stage1"][2] + o["M bare stage2"][2] + o["M bare stage3"][2]} from search stage 3; with stage 1-2 hosts only {f3(S12)} ({S12[3]} pieces): the sign holds')
say(f'  re-render minus primary, unpaired (post hoc; mostly different pieces): strength {f3(RCs)}; layers 0..8 share {f3(RCa)}')
say(f'3 outline thickness: 0211 median {J["thick_0211"]:.1f} px (reader blobs) vs public letters ~19-22 px; thickness-matched public lines: 0139 {tm["PHerc0139"]["variant"]} ({tm["PHerc0139"]["thick"]:.1f} px) {f3(tm["PHerc0139"]["strength"])}, 0814 {tm["PHerc0814"]["variant"]} ({tm["PHerc0814"]["thick"]:.1f} px) {f3(tm["PHerc0814"]["strength"])}')
q = J['quantiles']; say(f'  per-piece view: 0211\'s median piece sits at percentile {100 * q["0211 median is percentile of PHerc0139"]:.0f} of 0139\'s letters and percentile {100 * q["0211 median is percentile of PHerc0814"]:.0f} of 0814\'s')
dt = J['detect']; say(f'  detectability (strength / sd of bare): 0139 {dt["PHerc0139"]["ratio"]:+.2f}, 0814 {dt["PHerc0814"]["ratio"]:+.2f}, 0211 {dt["PHerc0211 pooled"]["ratio"]:+.2f}; raw grey levels: 0139 {f3(J["raw_grey"]["PHerc0139"])}, 0814 {f3(J["raw_grey"]["PHerc0814"])}, 0211 {f3(J["raw_grey"]["PHerc0211 pooled"])}')
dp = J['depth']; say(f'4 depth profile at ink: peak layer 0139 {dp["PHerc0139"]["peak_layer"]}, 0814 {dp["PHerc0814"]["peak_layer"]}, 0211 {dp["PHerc0211"]["peak_layer"]}; shape r 0211 vs 0814 {f3(dr["pooled 0211 vs PHerc0814"])}, vs 0139 {f3(dr["pooled 0211 vs PHerc0139"])}; per render vs 0814: ' + ', '.join(f'{k} {dr[f"render {k}"]["r0814"]:+.2f}' for k in ('PLACE_E', 'PLACE_F', 'PLACE_Dm', 'PLACE_D')) + ' -> a lead only (the review: 0211\'s whole profile is not told apart from zero, sign-flip p 0.12)')
for k in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D'): say(f'    band shares {k:9s}: layers 0..8 {f3(qs[f"0211 {k} layers 0..8"])} | layers 9..13 {f3(qs[f"0211 {k} layers 9..13"])}   (band edges post hoc)')
od = J['own_depth']; say(f'  own-depth cross-fit (another scale; selection-inflated): 0139 {f3(od["PHerc0139"])}, 0814 {f3(od["PHerc0814"])}, 0211 {f3(od["PHerc0211"])} (the two papyri\'s own profiles r {od["0211 w1 vs w2 corr"]:+.2f}): a depth pattern that repeats between papyri at reader pieces; it does not show ink')
say('5 papyrus (bare crops; t = (0211 - 0814) / (0139 - 0814): 0 = like 0814, 1 = like 0139; >1 or <0 = beyond):')
for k in ('window median, raw grey', 'window IQR, raw grey', 'sd of ink-depth projection (IQR units)', 'sd of ink-depth projection (raw grey)', 'log band var 0-1 px', 'log band var 0-1 px (raw grey)', 'log band var 8-16 px', 'log band var 8-16 px (raw grey)', 'log(var 0-1 px / var 4-8 px)', 'neighbouring layers move together (mean adj. corr)', 'brightest papyrus layer (0..16)'):
    v = pap[k]; tt = f't {f2(v["t"])}' if v.get('t') else 't n/a'
    say(f'    {k:52s} 0139 {v["PHerc0139"][0]:+.3f} | 0814 {v["PHerc0814"][0]:+.3f} | 0211 {v["PHerc0211"][0]:+.3f} | {tt}')
say('  by unit: ' + '; '.join(f'{u}: {x["n"]} statistics, median t {x["median_t"]:+.2f}, closer to 0814 in {x["closer_to_0814"]}, to 0139 in {x["closer_to_0139"]}' for u, x in pu.items()))
say('  -> "closer to" depends on the unit: in IQR units (the painter lab\'s normalisation) 0211\'s texture lies beyond 0814; in raw grey near or beyond 0139 (the 8-bit mapping differs between scans). Robust facts: half the grey contrast, more fine texture relative to it.')
say(f'  depth axis runs the same way in both scans: per render, 0211\'s bare-papyrus layer profile vs each public scroll r {min(axis_as):+.2f}..{max(axis_as):+.2f} as is, {min(axis_mi):+.2f}..{max(axis_mi):+.2f} mirrored; peaks at layer ' + '/'.join(str(v['peak']) for v in da.values()) + ' (0139 vs 0814 themselves: +0.93 / -0.77)')
say('')
say('AUDIT OF THE SURPRISE (rule 4: my written prediction P1 was +0.08 [+0.02, +0.15]; the pre-registered line gave ' + f'{POOL[0]:+.2f})')
say('- public path: control exact. 0211 path: no positive control is possible (nothing may be painted on 0211); its null (bare outlines) is ~0; neither I nor the review found a bug in it, but it is untested by a positive control')
say('- layer mapping (the painter lab cg5.py: 0211 render layers 3..19 = public 6..22): same depth direction and sheet position (section 5); render pitch 1.00 voxel per px')
say('- the miss: the pre-registered pairing is the lowest of the four possible pairings; within it, the darker shallow band (layers 0..8, post hoc) pulls the value below zero')
say('')
say('SKEPTIC REVIEW (fresh context, 12:13-12:25; RESULT_HYGIENE.md): claims A (value), B (render effect), C (band split), E (audit) WEAKENED; "papyrus closer to 0814" REFUTED; no bug found.')
say('  All its numbers are now computed in report.py (pairings, render heterogeneity, ring L-only pieces, stage 1-2 hosts, papyrus by unit, depth axis per public scroll), except the matched-piece lead (review/sk4.py).')
say(f'  Hygiene slip, disclosed to the checker: the review read the B3 meshes (released geometry, already CHECKED inputs) to pair pieces in 3D before the checker had checked that new purpose (INPUTS_ADD1.txt).')
say('')
dd = D['fits']; say('DROPPED / WITHDRAWN')
say(f'- diag_shift.py ("sheet deeper" vs "sheet brighter" templates): failed its own control (0139\'s real ink also fits "deeper": shift {f3(dd["PHerc0139"]["shift_layers"])} layers); says nothing.')
say('- Test R (PREDICTIONS2.md, pair.py; paired render test): withdrawn before any run. The review had already looked at matched pieces, so it could no longer be read once on untouched data, and it expected < 8 pairs at 20 vox (uninformative by its own rule).')
say('')
say('CAVEATS')
for t in [f'released, not blind (the checker); {EXT2_NOTE}',
          'reader-consensus labels (LABELS_B POS = >= 4 of 6 readers) are not ground truth; known-text area only (4 released renders of 2 papyri); geometry-flagged pieces (PLACE_H_ROW7, LIST_070) and pixel-excluded pieces dropped first (the checker answer B)',
          'outlines are reader blobs (median 40 px thick) not letters (19-22 px); the thickness-matched public lines are the fairer comparison; public outlines come from a teacher on a finer scan',
          f'small sample: {PRE["pieces"]} pieces / {PRE["places"]} places on the primary line; every 0211 strength range includes 0',
          'post hoc (not in PREDICTIONS.md): the other pairings, the render comparison, the band split, the papyrus-by-unit split; the primary line is the pre-registered one',
          '0211\'s 8-bit grey contrast is about half the public scrolls\'; the strength works in IQR units, so this cancels there, but the papyrus comparison depends on the unit']:
    say(f'- {t}')
say('')
say('RESULT_HYGIENE.md, the 8 checks')
for t in [f'1 NULL: the same outline on bare papyrus of the same render (bare hosts) is subtracted; 0211 bare {f3(PRE["bare"])}, ~0. Public: the painter lab\'s own bare crops.',
          '2 SELECTION: readers chose the pieces and (through the reader pixels) their rings; the bias follows the readers\' cue and its sign on q is unknown. Ring M was picked by a pre-fixed rule from ring sizes, not results; ring M drops 5 busy pieces that average +0.43 (ring L line ~0).',
          f'3 POSITIVE CONTROL: public path yes (0139 {C139[0]:+.3f}, V2.json reproduced). 0211 path no (painting on 0211 not allowed). diag_shift.py failed its positive control and was dropped.',
          '4 LEAKAGE: nothing is trained or tuned. FIT half only; CHECK half, LIST_ea1 and V2 untouched; 0211 inputs as CHECKED by the checker (see the slip under SKEPTIC REVIEW).',
          '5 NOISE AS SIGNAL: no 0211 strength range excludes 0; no signal is claimed. Lines that exclude 0 are post hoc or on another scale (layers 0..8 share and its render difference; own-depth cross-fit).',
          '6 MULTIPLE TRIES: 3 rings, 4 outline changes, 4 renders and 4 pairings, band splits, render comparisons, own-depth weights, 1 dropped diagnostic, 1 withdrawn test. The verdict is read once, on the pre-registered line; the rest is report-only.',
          '7 UNCERTAINTY: every line has a 95 % range with places redrawn (2,000 draws), plus pieces and places.',
          '8 WORDING: "about zero", "nearer 0814 at the point estimate only", "not placed firmly", "open", "lead only", "unproven".']:
    say(f'  {t}')
say('')
say('HYGIENE: inputs exactly as INPUTS.txt (82813f4a), CHECKED by the checker (11:38, answer B). Public: the painter lab dials cache, FIT half only (1678 ids = V2.json ids, asserted). Never read: LIST_ea1, the sealed final set V2 (V2.json, the painter lab\'s strength file, is input A4 and was read), LIST_ec5 / LIST_153, SPLIT_BB.json, SPIRAL in_ef / in zarr, CHECK-half letters, reader maps ink_*.tif. Nothing painted on 0211; nothing tunes a painter. CPU only, nice 17 + background QoS, 2 threads. Wrote only in LAB_SCALE_0211 (the review wrote only in my scratchpad).')
say('')
files = ['INPUTS.txt', 'INPUTS_ADD1.txt', 'PREDICTIONS.md', 'PREDICTIONS2.md', 'scale.py', 'flags_0211.py', 'report.py', 'diag_shift.py', 'pair.py', 'make_result.py', 'run_flags.sh', 'run_chain.sh', 'INPUTS_FILES_A.md5',
         'out/FLAGS_0211.json', 'out/EXCL_PLACE_E.npz', 'out/EXCL_PLACE_Dm.npz', 'out/EXCL_3305.npz', 'out/EXCL_PLACE_D.npz', 'out/O211.npy', 'out/PUB2.npz', 'out/REPORT_BODY.txt', 'out/REPORT_BODY.json', 'out/DIAG_SHIFT.txt', 'out/DIAG_SHIFT.json',
         'review/sk1.py', 'review/sk2.py', 'review/sk3.py', 'review/sk4.py', 'review/sk5.py', 'review/sk6.py']
M = {f: md5f(f) for f in files}
say('FILES (md5) in LABS/LAB_SCALE_0211:')
for f in files: say(f'  {M[f]}  {f}')
say('  (out/PUB.npz dd84e395 = the first public run with scale_3d5f72b8.py; superseded by PUB2.npz, which adds the widened-outline calibration; same control. pair.py: withdrawn Test R, never run on real data. review/: the skeptic\'s scripts, copied from my scratchpad.)')
PY = 'PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 17 taskpolicy -b python -I -B'
replay = ['cd LABS/LAB_SCALE_0211',
          'zsh run_flags.sh    # flags_0211.py -> out/FLAGS_0211.json + out/EXCL_<render>.npz (~7 min)',
          'zsh run_chain.sh    # scale.py o211 -> out/O211.npy (~5 min), then scale.py pub -> out/PUB2.npz (~5 min)',
          f'{PY} report.py out/PUB2.npz out/O211.npy <YOUR_FOLDER>/REPORT_BODY    # every number above (~1 min); on my out/ files it must reproduce REPORT_BODY.txt {M["out/REPORT_BODY.txt"][:8]}',
          f'{PY} diag_shift.py out/PUB2.npz out/O211.npy <YOUR_FOLDER>/DIAG_SHIFT   # the dropped diagnostic',
          f'{PY} make_result.py    # this file (reads out/REPORT_BODY.json, out/DIAG_SHIFT.json)']
say('REPLAY (fastest check: the report.py line on my out/ files, output to your own folder; a full replay rewrites out/, so run it in a copy of the folder with the cd line changed; O211.npy keeps run times, so compare numbers, not its md5):')
for t in replay: say(f'  {t}')

open(f'{H}/SCALE_RESULT.txt', 'w').write('\n'.join(L) + '\n')
R = dict(made=stamp, lab='lab scale', kind='report-only, unproven', tag='released, not blind', ext2_filed='BOARD line 4883, 11:38: INPUTS 82813f4a CHECKED WITH ANSWER B', ext2_note=EXT2_NOTE,
         answer=answer, answer_short=short, skeptic_review=dict(verdicts={'A value': 'weakened', 'B render effect': 'weakened', 'C band split': 'weakened', 'D papyrus closer to 0814': 'refuted', 'E audit': 'weakened'}, bug_found=False, matched_piece_lead=REVIEW),
         scale=dict(PHerc0139=C139, PHerc0814=C814, thick_matched=tm, PHerc0211_preregistered=POOL, per_render=RR, pairings=PR, render_heterogeneity=HET, all_four_double_counted=ALL4,
                    rings={'S': o['S POOLED (PLACE_E + PLACE_Dm)']['strength'], 'L': o['L POOLED (PLACE_E + PLACE_Dm)']['strength'], 'L-only pieces': LONLY}, stage12_hosts_only=S12, per_half_public=ph),
         render_check_unpaired=rc, band_shares_post_hoc=qs, q_unit=J['q_unit'], depth=dict(depth=J['depth'], robust=J['depth_robust'], axis=da), own_depth=od, papyrus=pap, papyrus_by_unit=pu,
         prediction_P1=[0.08, 0.02, 0.15], dropped=dict(diag_shift=D['fits']['PHerc0139'], reason='0139 real ink also fits the shift template; cannot tell ink from geometry'),
         withdrawn=dict(test_R='PREDICTIONS2.md / pair.py withdrawn before any real run: review already looked at matched pieces; < 8 pairs expected at 20 vox'),
         files_md5=M, code_md5={k: M[k] for k in ('scale.py', 'flags_0211.py', 'report.py', 'diag_shift.py', 'pair.py', 'make_result.py')}, replay=replay)
json.dump(R, open(f'{H}/SCALE_RESULT.json', 'w'), indent=1)
print(short)
