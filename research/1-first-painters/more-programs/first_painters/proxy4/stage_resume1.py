"""Finishes stage_a.py for painter 1 after kitmain.py's false alarm at 08:18 ('0841' inside an md5). Same steps, same inputs; the crop checks that stage_a.py started are used, not run again. Specs only if both crop checks ended cleanly with every ring flag PASS."""
import os, json, time; import stage_a as G
m, cells = 1, ('0A', '0B'); o = f'{G.T9}/a3_deltas/a3-repaint-m1/out'; K = {}
for c in cells:
    ink = f'{G.T9}/a3main/ink_{c}'
    if not os.path.exists(ink): G.sh(f'ink_{c}', f'{G.H}/mkink.py', ink, f'{G.GD}/v2rule/ITEMS3_{c}.npz', f'{o}/A3_{c}', c, G.LAWS, f'{G.GD}/SPLIT3.json', f'{G.H}/A3_TAGS.json')
    G.sh(f'kit_{c}_2', f'{G.H}/kitmain.py', f'{G.T9}/a3main/kit_{c}', f'{G.R}/data/a3speed/kit_rep_m{m}', ink, f'{G.R}/data/a3speed/kit_real_v3/LICENSE_villa.txt'); K[c] = G.md5(f'{G.T9}/a3main/kit_{c}/MANIFEST.json')
for c in cells:
    q, j = f'{G.R}/logs/stage_crop_{c}.log', f'{G.R}/data/night/CROPCHECK_{c}.json'; t0 = time.time()
    while 'wrote ' not in open(q).read(): assert 'Error' not in open(q).read() and time.time() - t0 < 2400, f'CROP CHECK {c} FAILED, see {q}'; time.sleep(10)
    J = json.load(open(j)); print(open(q).read().strip(), flush=True); assert J['cell'] == c and J['painter'] == m and J['crops'] == 5120 and J['laws'] == G.md5(G.LAWS) and J['paint'] == G.md5(f'{o}/A3_{c}/PAINT_A3_{c}.json') and 'FAIL' not in open(q).read(), f'CROP CHECK {c}: not clean'
for c in cells: [print('SPEC', *G.spec(c, K[c], x), flush=True) for x in 'ax']
print(time.strftime('%H:%M:%S'), 'PAINTER 1 STAGED', flush=True)
