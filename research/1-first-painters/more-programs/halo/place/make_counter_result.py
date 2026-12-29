""""""
import hashlib, json, os, subprocess, sys
L = 'LABS/LAB_HALO_0211'
FILES = ['place/PREREG_COUNTER.md', 'place/COUNTER_RESULT.txt', 'place/code/counter_sim.py', 'place/code/counter_sim2.py', 'place/code/counter_sim3.py', 'place/code/counter_sweep.py', 'place/code/counter_halo_sweep.py',
         'place/code/make_counter_result.py', 'place/COUNTER.txt', 'place/COUNTER.json', 'place/COUNTER2.txt', 'place/COUNTER2.json', 'place/COUNTER3.txt', 'place/COUNTER3.json',
         'place/COUNTER_SWEEP.txt', 'place/COUNTER_SWEEP.json', 'place/code/combine_halo.py', 'place/COUNTER_HALO.txt', 'place/COUNTER_HALO.json', 'place/runs/counter_halo_7963.json', 'place/runs/counter_halo_7964.json', 'place/runs/counter_halo_7963.txt', 'place/runs/counter_halo_7964.txt', 'place/runs/counter_tiny.json', 'place/logs/chain.log', 'place/HYGIENE_PLACE.md', 'code/halo_ctrl.py',
         'DISK/prizes_renders/the painter lab/a3main/ink_1B/ITEMS3_1B.npz']
md5 = lambda f: hashlib.md5(open(f if f.startswith('/') else f'{L}/{f}', 'rb').read()).hexdigest()
PY = 'python -I -B'; PK = 'LABS/first_painters/data/cgen5/pack'; IR = 'DISK/prizes_renders/the painter lab/a3main'
J = {n: json.load(open(f'{L}/place/{n}.json')) for n in ('COUNTER', 'COUNTER2', 'COUNTER3', 'COUNTER_SWEEP')}
key = {n: {s: dict(AG=v['AG']['mean'], AW=v['AW']['mean'], AW_ci=v['AW']['ci'], n=v['AG']['n'], labelled=v.get('labelled_share')) for s, v in J[n]['schemes'].items()} for n in ('COUNTER', 'COUNTER2', 'COUNTER3')}
key['COUNTER_SWEEP'] = J['COUNTER_SWEEP']['rows']; key['COUNTER_HALO'] = json.load(open(f'{L}/place/COUNTER_HALO.json'))['rows']
O = dict(what='lab place COUNTER: ideal memorisers from training labels (report-only, CPU, no reader, no image)', written=subprocess.run(['date', '+%Y-%m-%d %H:%M:%S'], capture_output=True, text=True).stdout.strip(),
         files={f: md5(f) for f in FILES}, key=key,
         commands=dict(counter=f'{PY} place/code/counter_sim.py {PK} {IR} place/COUNTER.json --spots 300', x_u=f'{PY} place/code/counter_sim2.py {PK} {IR} place/COUNTER2.json --spots 300',
                       halo=f'{PY} place/code/counter_sim3.py {PK} {IR} place/COUNTER3.json --spots 300', sweep=f'{PY} place/code/counter_sweep.py {PK} {IR} place/COUNTER_SWEEP.json --spots 150', exclusion=[f'{PY} place/code/counter_halo_sweep.py {PK} {IR} place/runs/counter_halo_{sd}.json --spots 60 --lean --seed {sd}' for sd in (7963, 7964)] + [f'{PY} place/code/combine_halo.py place/COUNTER_HALO.json place/runs/counter_halo_7963.json place/runs/counter_halo_7964.json'],
                       note='run from LABS/LAB_HALO_0211 with OMP_NUM_THREADS=1 nice -n 17 taskpolicy -b; each 1-2 min'))
json.dump(O, open(sys.argv[1], 'w'), indent=1); print('written', sys.argv[1], len(FILES), 'files', O['written'])
