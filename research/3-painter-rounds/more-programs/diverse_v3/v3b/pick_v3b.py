"""pick_v3b.py: ASK_V3B's pass rule, filed before any v3b grade. For one side: V2TAG (v2 control, same build, same draws) vs each candidate TAG. A candidate PASSES a side only if ALL hold:
 R1 nd_table (this folder; (295) 2's three lines + MISSING) has NO flag of any kind: plain, SPREAD and DOSE rows all count ((299) 4: dose rows graded, not listed apart);
 R2 every zero-width row: D SD <= 1.05 x U SD, absolute ((281g) 3);
 R3 context share (variety and TABLE rows) GREEN, and the structural rows (cut share, label-0 paint, reach) GREEN;
 R4 grey at s+1 in CORE (TABLE) GREEN;
 R5 near-copy GREEN and NN median non-MATERIAL ((281i) 5): required for the full v3 (inkF); printed, not required, for inkP (ink only: outlines are v2's).
"""
import sys, json, subprocess, os, hashlib
H = os.path.dirname(os.path.abspath(__file__)); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
half, v2, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
for t in tags:
    o = subprocess.run([sys.executable, '-I', '-B', f'{H}/nd_table.py', half, v2, t], capture_output=True, text=True); open(f'{H}/logs/nd_{t}.txt', 'w').write(o.stdout + o.stderr); o.returncode == 0 or sys.exit(o.stderr)
    N = json.load(open(f'{H}/out/ND_{t}_vs_{v2}.json')); rows = [r for r in N['rows'] if 'note' not in r]; W = {(r['src'], r['row']): r['w3'] for r in rows}
    zw = {r['row']: round(r['zw3'], 3) for r in rows if r.get('zw3') is not None}; g = lambda s, p: {r['row']: r['w3'] for r in rows if r['src'] == s and r['row'].startswith(p)}; allg = lambda d: bool(d) and all(w == 'GREEN' for w in d.values())
    st = {**g('table', 'cut share'), **g('table', 'label-0 paint'), **g('table', 'reach')}; cx = {**{'v ' + k: w for k, w in g('variety', 'context share').items()}, **{'t ' + k: w for k, w in g('table', 'context share').items()}}
    nc, nn = W[('diversity', 'near_copy')], W[('diversity', 'nn_median')]; full = 'inkF' in t
    R = dict(R1=not N['flags'], R2=bool(zw) and max(zw.values()) <= 1.05, R3=len(cx) == 2 and allg(cx) and len(st) == 3 and allg(st), R4=allg(g('table', 'grey at s+1')), R5=nc == 'GREEN' and 'MATERIAL' not in nn)
    ok = all(v for k, v in R.items() if full or k != 'R5'); J = dict(half=half, tag=t, v2=v2, rules=R, full=full, PASS=ok, flags=N['flags'], zero_width=zw, context=cx, structural=st, near_copy=nc, nn_median=nn, code=md5f(os.path.abspath(__file__)), nd=md5f(f'{H}/out/ND_{t}_vs_{v2}.json'))
    json.dump(J, open(f'{H}/out/PICK_V3B_{t}.json', 'w'), indent=1); print(t, 'PASS' if ok else 'FAIL', R, '| zw max', max(zw.values()) if zw else None, '| ctx', cx, '| nc', nc, 'nn', nn, '| flags', N['flags'])
