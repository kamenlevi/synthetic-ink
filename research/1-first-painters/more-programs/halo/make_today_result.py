""""""
import hashlib, json, os, sys, time
L = 'LABS/LAB_HALO_0211'; md5 = lambda p: hashlib.md5(open(os.path.join(L, p), 'rb').read()).hexdigest()
FILES = ['PREREG_TODAY.md', 'INPUTS.txt', 'code/halo_ctrl.py', 'code/today_mm.py', 'code/today_light.py', 'code/today_scroll.py', 'code/today_infl.py', 'code/make_today_result.py', 'run_today.sh', 'run_light.sh', 'watch_lab.sh',
         'runs/halo_0B.npz', 'runs/halo_1A.npz', 'runs/halo_1B.npz', 'runs/maskx_0B.npz', 'runs/maskx_1A.npz', 'runs/maskx_1B.npz', 'runs/todayL_0B.npz', 'runs/todayL_1A.npz', 'runs/todayL_1B.npz',
         'runs/today_0B.npz', 'runs/today_1A.npz', 'TODAY_ANALYSIS.json', 'TODAY_ANALYSIS.txt', 'TODAY_SCROLL.json', 'TODAY_SCROLL.txt', 'TODAY_INFL.json', 'TODAY_INFL.txt', 'TODAY_RESULT.txt', 'logs/today_chain.log', 'code/today_trim.py', 'TODAY_TRIM.txt', 'code/feat8_table.py', 'FEAT8.json', 'FEAT8.txt', 'HYGIENE_TODAY.md', 'code/maskx.py']
A = json.load(open(f'{L}/TODAY_ANALYSIS.json'))['cells']; S = json.load(open(f'{L}/TODAY_SCROLL.json'))['cells']; I = json.load(open(f'{L}/TODAY_INFL.json'))['cells']
PY = 'env OMP_NUM_THREADS=2 LE_DIALS=LABS/first_painters/data/teach/dials nice -n 17 taskpolicy -b python -I -B'; F = 'LABS/first_painters/'
J = dict(lab='lab halo', part='TODAY-MM', written=time.strftime('%Y-%m-%d %H:%M:%S'), report_only=True, p3_number=None, prereg='PREREG_TODAY.md 7d3818b3 (filed before any TODAY-MM number)',
         filed_words={c: A[c]['all | ONE mask al & bl for all']['word'] for c in ('0B', '1A', '1B')},
         filed_lines={c: A[c]['all | ONE mask al & bl for all'] for c in ('0B', '1A', '1B')}, fit_paintv_mask_lines={c: A[c]['all | fit_paintv masks (REAL al, BLANK / TODAY bl)'] for c in ('0B', '1A', '1B')},
         fit_check_lines={c: {k: v for k, v in A[c].items() if not k.startswith('all')} for c in A}, per_scroll_report_only=S, decomposition_post_hoc=I,
         skeptic='SURVIVES WITH CHANGES (all adopted; HYGIENE_TODAY.md)', trims_post_hoc=open(f'{L}/TODAY_TRIM.txt').read().strip().split('\n'), feat8_post_hoc=json.load(open(f'{L}/FEAT8.json'))['cells'],
         gates=dict(reproduction='TODAY_bl and REAL reproduce fit_{c}.log halo 2-8 rows (mean 3 decimals, spread 2), FIT and CHECK, all three cells; REAL / BLANK recomputed equal to halo npz to 1e-9',
                    loader='today_light.py output equals gate4.Ink output (today_mm.py) array for array on 1A and 0B; peaks 1.31 / 1.32 / 1.62 GB; gate4.Ink path: 1A 4.17 GB (over the cap), 0B 4.00 GB, 1B stopped by the guard at 4,097 MiB'),
         commands=dict(measure=f'for c in 1A 1B 0B; do {PY} code/today_light.py {F}/data/cgen5/pack {F}/data/a3speed/kit_real_v3/SPLIT3.json DISK/prizes_renders/PAINTERS/a3main runs/halo_$c.npz runs/todayL_$c.npz; done',
                       reading=f'{PY} code/today_mm.py analyse TODAY_ANALYSIS.json runs/halo_0B.npz:runs/todayL_0B.npz runs/halo_1A.npz:runs/todayL_1A.npz runs/halo_1B.npz:runs/todayL_1B.npz',
                       per_scroll=f'{PY} code/today_scroll.py TODAY_SCROLL.json runs/halo_0B.npz:runs/todayL_0B.npz runs/halo_1A.npz:runs/todayL_1A.npz runs/halo_1B.npz:runs/todayL_1B.npz',
                       decomposition=f'{PY} code/today_infl.py TODAY_INFL.json runs/halo_0B.npz:runs/todayL_0B.npz:runs/maskx_0B.npz runs/halo_1A.npz:runs/todayL_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/todayL_1B.npz:runs/maskx_1B.npz',
                       trims=f'{PY} code/today_trim.py runs/halo_0B.npz:runs/todayL_0B.npz runs/halo_1A.npz:runs/todayL_1A.npz runs/halo_1B.npz:runs/todayL_1B.npz > TODAY_TRIM.txt',
                       feat8=f'{PY} code/feat8_table.py FEAT8.json runs/halo_0B.npz:runs/maskx_0B.npz runs/halo_1A.npz:runs/maskx_1A.npz runs/halo_1B.npz:runs/maskx_1B.npz',
                       gate4_ink_path=f'{PY} code/today_mm.py measure PACK SPLIT3 INKROOT runs/halo_$c.npz runs/today_$c.npz   (needs > 4 GB; kept only as the check of the light loader)',
                       note='run from LABS/LAB_HALO_0211; npz md5s can differ on replay (zip metadata): compare arrays'),
         files={f: md5(f) for f in FILES if os.path.exists(os.path.join(L, f))})
json.dump(J, open(sys.argv[1], 'w'), indent=1); print('written', sys.argv[1], J['filed_words'])
