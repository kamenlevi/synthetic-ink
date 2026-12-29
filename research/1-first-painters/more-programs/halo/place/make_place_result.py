""""""
import hashlib, json, os, sys, time
L = 'LABS/LAB_HALO_0211'; md5 = lambda p: hashlib.md5(open(os.path.join(L, p), 'rb').read()).hexdigest()
FILES = ['place/PREREG_PLACE.md', 'INPUTS.txt', 'code/halo_ctrl.py', 'place/code/place_faces.py', 'place/code/place_fill.py', 'place/code/place_an.py', 'place/code/fill_an.py', 'place/code/make_place_result.py',
         'place/run_place.sh', 'place/run_fill.sh', 'watch_lab.sh', 'runs/halo_0B.npz', 'runs/halo_1A.npz', 'runs/halo_1B.npz', 'runs/maskx_0B.npz', 'runs/maskx_1A.npz', 'runs/maskx_1B.npz',
         'place/runs/place_0B.npz', 'place/runs/place_1A.npz', 'place/runs/place_1B.npz', 'place/runs/fill_0B.npz', 'place/runs/fill_1A.npz', 'place/runs/fill_1B.npz',
         'place/PLACE_ANALYSIS.json', 'place/PLACE_ANALYSIS.txt', 'place/FILL_ANALYSIS.json', 'place/FILL_ANALYSIS.txt', 'place/PLACE_RESULT.txt', 'place/CONTROLS_PROPOSAL.md', 'place/logs/chain.log',
         'place/HYGIENE_PLACE.md', 'place/PREREG_MATCH.md', 'place/code/place_match.py', 'place/MATCH.json', 'place/MATCH.txt', 'place/logs/match.log',
         'place/PREREG_INKGOOD.md', 'place/code/place_inkgood.py', 'place/code/inkgood_an.py', 'place/runs/inkgood_0B.npz', 'place/runs/inkgood_1A.npz', 'place/runs/inkgood_1B.npz', 'place/INKGOOD.json', 'place/INKGOOD.txt',
         'place/code/place_reuse.py', 'place/runs/reuse_0B1B.json', 'place/runs/reuse_1A.json', 'place/REUSE.txt', 'place/code/place_match2s.py', 'place/MATCH2S.json', 'place/MATCH2S.txt', 'place/code/swap_geo.py', 'place/SWAPGEO.json', 'place/SWAPGEO.txt']
PY = 'env OMP_NUM_THREADS=2 LE_DIALS=LABS/first_painters/data/teach/dials nice -n 17 taskpolicy -b python -I -B'; F = 'LABS/first_painters/'
ARGS = f'{F}/data/cgen5/pack {F}/data/a3speed/kit_real_v3/SPLIT3.json DISK/prizes_renders/PAINTERS/a3main runs/halo_$c.npz runs/maskx_$c.npz'
A = json.load(open(f'{L}/place/PLACE_ANALYSIS.json')); FI = json.load(open(f'{L}/place/FILL_ANALYSIS.json'))
J = dict(lab='lab place (was lab halo)', written=time.strftime('%Y-%m-%d %H:%M:%S'), report_only=True, fileds=['(85) d7c57a78', '(86) 53495f88'], prereg='place/PREREG_PLACE.md (amendment 1 after (86), before any real-run number)',
         known_good={c: v['known_good'] for c, v in A['cells'].items()}, detection_limit={c: v['detection_limit'] for c, v in A['cells'].items()}, faces=A['cells'], fill_alone=FI, match=json.load(open(f'{L}/place/MATCH.json')), match_two_sided=json.load(open(f'{L}/place/MATCH2S.json')), swapgeo=json.load(open(f'{L}/place/SWAPGEO.json')), inkgood=json.load(open(f'{L}/place/INKGOOD.json')),
         commands=dict(faces=f'for c in 0B 1A 1B; do {PY} place/code/place_faces.py {ARGS} place/runs/place_$c.npz; done',
                       fill=f'for c in 0B 1A 1B; do {PY} place/code/place_fill.py {ARGS} place/runs/place_$c.npz place/runs/fill_$c.npz; done',
                       analysis=f'{PY} place/code/place_an.py place/PLACE_ANALYSIS.json place/runs/place_0B.npz place/runs/place_1A.npz place/runs/place_1B.npz',
                       fill_analysis=f'{PY} place/code/fill_an.py place/FILL_ANALYSIS.json place/runs/fill_0B.npz place/runs/fill_1A.npz place/runs/fill_1B.npz',
                       match=f'{PY} place/code/place_match.py {F}/data/cgen5/pack {F}/data/a3speed/kit_real_v3/SPLIT3.json DISK/prizes_renders/PAINTERS/a3main place/MATCH.json 1B:place/runs/place_1B.npz 0B:place/runs/place_0B.npz 1A:place/runs/place_1A.npz',
                       inkgood=f'for c in 1B 1A 0B; do {PY} place/code/place_inkgood.py {ARGS} place/runs/place_$c.npz place/runs/inkgood_$c.npz; done; {PY} place/code/inkgood_an.py place/INKGOOD.json place/runs/inkgood_0B.npz place/runs/inkgood_1A.npz place/runs/inkgood_1B.npz',
                       reuse=f'{PY} place/code/place_reuse.py {F}/data/cgen5/pack {F}/data/a3speed/kit_real_v3/SPLIT3.json DISK/prizes_renders/PAINTERS/a3main place/runs/reuse_0B1B.json 0B 1B (and ... reuse_1A.json 1A)',
                       match2s=f'{PY} place/code/place_match2s.py {F}/data/cgen5/pack {F}/data/a3speed/kit_real_v3/SPLIT3.json DISK/prizes_renders/PAINTERS/a3main place/MATCH2S.json 1B:place/runs/place_1B.npz 0B:place/runs/place_0B.npz 1A:place/runs/place_1A.npz',
                       swapgeo=f'{PY} place/code/swap_geo.py {F}/data/cgen5/pack DISK/prizes_renders/PAINTERS/a3main place/SWAPGEO.json',
                       note='run from LABS/LAB_HALO_0211; npz md5s can differ on replay (zip metadata): compare arrays'),
         files={f: md5(f) for f in FILES if os.path.exists(os.path.join(L, f))})
json.dump(J, open(sys.argv[1], 'w'), indent=1); print('written', sys.argv[1], len(J['files']), 'files')
