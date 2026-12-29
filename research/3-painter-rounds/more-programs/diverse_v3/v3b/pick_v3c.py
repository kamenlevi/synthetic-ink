"""pick_v3c.py: ASK_V3C's pass rule, filed before any v3c grade. One side per call: V2TAG (v2 control, same build, same draws) vs TAG (shF). PASS on a side only if ALL hold:
 R1 nd_table da7525a0 ((295) 2's three lines + MISSING) has no flag on any row whose real target stands. The rows WITHDRAWN by (300d) (TABLE 'depth o=', 'core dose', 'EDGE ') are printed apart with their flags and do not count; every other row counts, incl. grey at s+1, dCV, fall-off and all variety SPREAD rows;
 R2 every zero-width row: D SD <= 1.05 x U SD, absolute ((281g) 3);
 R3 both context-share rows and the three structural rows GREEN;
 R4 near-copy GREEN and NN median non-MATERIAL ((281i) 5).
BESIDE (never decides): R1 with the withdrawn rows counted.
"""
import sys, json, subprocess, os, hashlib
H = os.path.dirname(os.path.abspath(__file__)); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); half, v2, t = sys.argv[1:4]
md5f(f'{H}/nd_table.py').startswith('da7525a0') or sys.exit('REFUSED: nd_table.py changed')
WD = ('DOSE depth o=', 'DOSE core dose', 'DOSE EDGE ')
o = subprocess.run([sys.executable, '-I', '-B', f'{H}/nd_table.py', half, v2, t], capture_output=True, text=True); open(f'{H}/logs/nd_{t}.txt', 'w').write(o.stdout + o.stderr); o.returncode == 0 or sys.exit(o.stderr)
N = json.load(open(f'{H}/out/ND_{t}_vs_{v2}.json')); rows = [r for r in N['rows'] if 'note' not in r]; W = {(r['src'], r['row']): r['w3'] for r in rows}
wd = lambda f: f.startswith(WD) or (f.endswith(': MISSING') and f.startswith(('depth o=', 'core dose', 'EDGE ')) and '(E4)' in f); live = [f for f in N['flags'] if not wd(f)]; apart = [f for f in N['flags'] if wd(f)]
zw = {r['row']: round(r['zw3'], 3) for r in rows if r.get('zw3') is not None}; g = lambda s, p: {r['row']: r['w3'] for r in rows if r['src'] == s and r['row'].startswith(p)}; allg = lambda d: bool(d) and all(w == 'GREEN' for w in d.values())
st = {**g('table', 'cut share'), **g('table', 'label-0 paint'), **g('table', 'reach')}; cx = {**{'v ' + k: w for k, w in g('variety', 'context share').items()}, **{'t ' + k: w for k, w in g('table', 'context share').items()}}
nc, nn = W[('diversity', 'near_copy')], W[('diversity', 'nn_median')]
R = dict(R1=not live, R2=bool(zw) and max(zw.values()) <= 1.05, R3=len(cx) == 2 and allg(cx) and len(st) == 3 and allg(st), R4=nc == 'GREEN' and 'MATERIAL' not in nn); ok = all(R.values())
json.dump(dict(half=half, tag=t, v2=v2, rules=R, PASS=ok, flags_counted=live, flags_withdrawn_rows=apart, zero_width=zw, context=cx, structural=st, near_copy=nc, nn_median=nn, beside_R1_all_rows=not N['flags'], code=md5f(os.path.abspath(__file__)), nd=md5f(f'{H}/out/ND_{t}_vs_{v2}.json')), open(f'{H}/out/PICK_V3C_{t}.json', 'w'), indent=1)
print(t, 'PASS' if ok else 'FAIL', R, '| zw', zw, '| ctx', cx, '| nc', nc, 'nn', nn, '| counted', live, '| withdrawn rows', apart)
