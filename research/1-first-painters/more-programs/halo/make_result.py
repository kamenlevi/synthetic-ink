"""lab halo: assemble HALO_RESULT.json from the filed and report-only outputs (no new computation; numbers copied from the JSON files named inside).
"""
import hashlib, json, os, sys, time
L = 'LABS/LAB_HALO_0211'
md5 = lambda p: hashlib.md5(open(os.path.join(L, p), 'rb').read()).hexdigest()
FILES = ['PREREG.md', 'INPUTS.txt', 'code/halo_ctrl.py', 'code/halo_follow.py', 'code/maskx.py', 'code/maskx_an.py', 'code/posctl.py', 'code/compose.py', 'code/make_result.py',
         'run_measure.sh', 'chain.sh', 'run_maskx.sh', 'watch_lab.sh', 'runs/halo_0B.npz', 'runs/halo_1A.npz', 'runs/halo_1B.npz', 'runs/maskx_0B.npz', 'runs/maskx_1A.npz',
         'runs/maskx_1B.npz', 'HALO_ANALYSIS.json', 'HALO_ANALYSIS.txt', 'HALO_FOLLOW.json', 'HALO_FOLLOW.txt', 'MASKX_ANALYSIS.json', 'MASKX_ANALYSIS.txt', 'POSCTL.json',
         'POSCTL.txt', 'RESULT_LINES.json', 'logs/posctl_prediction.txt', 'HYGIENE.md', 'code/maskx_an_feat.py', 'MASKX_HALO814.json', 'MASKX_HALO814.txt', 'ANSWER.txt', 'code/posctl_null.py', 'POSCTL_NULL.json', 'POSCTL_NULL.txt', 'PREREG_TODAY.md', 'code/today_mm.py', 'run_today.sh', 'watch_lab_v2.sh', 'logs/posctl_null.log']
ans = open(sys.argv[1]).read().split('\n', 1); R = json.load(open(f'{L}/RESULT_LINES.json'))['cells']; X = json.load(open(f'{L}/MASKX_ANALYSIS.json'))['cells']
PC = json.load(open(f'{L}/POSCTL.json'))['cells']; PN = json.load(open(f'{L}/POSCTL_NULL.json'))['cells']; X8 = json.load(open(f'{L}/MASKX_HALO814.json'))['cells']; FO = json.load(open(f'{L}/HALO_FOLLOW.json'))['cells']
RING = {'1A': dict(REAL=[319, 3698], BLANK=[1492, 4904], MOVED=[1120, 3502], RANDOM=[1361, 4321], MSM=[320, 2860]),       # copied from HALO_ANALYSIS.txt (median 2-8 px, 16-34 px)
        '1B': dict(REAL=[323, 4117], BLANK=[1560, 5047], MOVED=[1319, 3800], RANDOM=[1454, 4633], MSM=[338, 3191]),
        '0B': dict(REAL=[464, 4694], BLANK=[1465, 5492], MOVED=[1278, 3871], RANDOM=[1427, 5047], MSM=[422, 3417])}
def word(d, s_real, s_up):          # the filed rule (PREREG.md), here applied POST HOC to a same-pixel control: report-only
    if d[1] > 0: return 'SMALLER at bare outlines (P3 has a basis)'
    if d[2] < 0: return 'LARGER at bare outlines (no basis)'
    return 'ABOUT THE SAME (no basis)' if s_up <= 0.5 * s_real else "THE SAMPLE CAN'T TELL"
cells = {}
for c in ('0B', '1A', '1B'):
    r, x = R[c], X[c]
    cells[c] = dict(filed=dict(word=r['word'], n=r['n'], places=r['places'], no_moved_place=r['no_moved_place'], spread_beyond_BLANK=dict(REAL=r['spread_REAL'], MOVED=r['spread_MOVED'], RANDOM=r['spread_RANDOM']),
                               delta_vs_MOVED=r['delta'], s_ink=r['s_ink'], f=r['f'], delta_windows_redrawn=r['by_window'], scrolls=r['scrolls']),
                    ring_px_median_2_8_and_16_34=RING[c],
                    same_pixels_MSM_preregistered_report_only=dict(r['msm'], word_post_hoc=word(r['msm']['delta'], r['msm']['excess_REAL'][0], r['msm']['s_ink'][2])),
                    same_pixels_90pct_F7_post_hoc=FO[c]['F7'],
                    exact_mask_MASKX_post_hoc={k: dict(v, word_post_hoc=word(v['delta'], v['excess_REAL'][0], v['s_ink'][2])) for k, v in x.items()},
                    power_null_centred_POSCTL_NULL_post_hoc=PN[c], power_POSCTL_first_run_SUPERSEDED_injects_on_observed=PC[c], halo_8_14_exact_mask_MASKX_post_hoc=X8[c], ring_pixels_F4=dict(REAL=FO[c]['F4_REAL'], BLANK=FO[c]['F4_BLANK'], MOVED=FO[c]['F4_MOVED']))
CMD = dict(env='export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 LE_DIALS=LABS/first_painters/data/teach/dials; cd LABS/LAB_HALO_0211; PY="nice -n 17 taskpolicy -b python -I -B"',
           measure='for c in 1A 1B 0B; do ./run_measure.sh $c runs/halo_$c.npz logs/run_$c.log --reps 4; done      # one cell at a time: ~3.6-4.1 GB each (G.Ink load)',
           analyse='$PY code/halo_ctrl.py analyse HALO_ANALYSIS.json runs/halo_1A.npz runs/halo_1B.npz runs/halo_0B.npz --boot 2000',
           follow='$PY code/halo_follow.py HALO_FOLLOW.json runs/halo_1A.npz runs/halo_1B.npz runs/halo_0B.npz',
           maskx='for c in 1A 1B 0B; do $PY code/maskx.py LABS/first_painters/data/cgen5/pack runs/halo_$c.npz runs/maskx_$c.npz; done      # ~1.2-1.5 GB each',
           maskx_reading='$PY code/maskx_an.py MASKX_ANALYSIS.json runs/halo_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/maskx_1B.npz runs/halo_0B.npz:runs/maskx_0B.npz',
           posctl='$PY code/posctl.py POSCTL.json runs/halo_0B.npz:runs/maskx_0B.npz runs/halo_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/maskx_1B.npz',
           maskx_halo814='$PY code/maskx_an_feat.py MASKX_HALO814.json 5 runs/halo_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/maskx_1B.npz runs/halo_0B.npz:runs/maskx_0B.npz',
           posctl_null='$PY code/posctl_null.py POSCTL_NULL.json runs/halo_0B.npz:runs/maskx_0B.npz runs/halo_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/maskx_1B.npz',
           compose='$PY code/compose.py HALO_ANALYSIS.json RESULT_LINES.json HALO_FOLLOW.json MASKX_ANALYSIS.json',
           result='$PY code/make_result.py ANSWER.txt HALO_RESULT.json',
           note='npz md5s can differ on replay (zip metadata): compare the arrays (np.allclose, equal_nan=True), and the analysis / reading text files')
J = dict(lab='lab halo', written=time.strftime('%Y-%m-%d %H:%M:%S'), answer=ans[0].strip(), reading=ans[1].strip() if len(ans) > 1 else '', report_only=True, p3_number=None,
         question='Is halo 2-8 spread between letters (fit_paintv.py 099a8457) ink, or does papyrus vary that much anyway? Bare outlines placed where there is no ink, same windows.',
         fit_paintv_masks='fit_paintv.py line 21: REAL = num(X, K, sd, al, ...), al = far() at the real place (drops ring pixels within 8 px of labelled ink beyond sd 4, incl. the letter own label fringe); line 24: BLANK / TODAY / P1 / P3 / P4 = num(y, K, sd, bl, ...), bl = far() at the bare host (full rings)',
         inputs='INPUTS.txt 2cdc808f (the checker CHECKED 11:26): exactly fit_paintv.py inputs, public TRAIN training halves; no LIST_ea1, no V2, no reader scores, no labels by eye',
         prereg='PREREG.md e45bfa9b: words per cell (places redrawn), addendum 1 (per cell, no pooled line, no P3 number), addendum 2 (MOVED = nearest bare place), written before any comparison',
         skeptic='fresh-context subagent, RESULT_HYGIENE checks 1-7, default refuted: SURVIVES WITH CHANGES; all wording changes adopted; its null-centred power re-run reproduced by posctl_null.py', cells=cells, commands=CMD, files={f: md5(f) for f in FILES if os.path.exists(os.path.join(L, f))})
json.dump(J, open(sys.argv[2], 'w'), indent=1); print('written', sys.argv[2])
