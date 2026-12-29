"""lab c6 d_cmp.py: (274) cd113b9a 3 (d) / (274b) 3. REF = the painter lab's Mac identity steplog of frozen train3p4r2 6dacd7bb, T1R0 s511 (r2/ident/T1R0, bf6eca1e: helpers 2, --steps 19200 --stop-after 200, (258) 5 logging);
NEW = train3c6.py at --p-fe3 0, run the same way (run_c6train.sh OUT 0 200). Asserted first: REF's code md5 is 6dacd7bb, its F_FE3 is T1R0's, seed 511, helpers 2, 200 batches; NEW's P_FE3 0, helpers 2, 200 batches.
PER BATCH ((274) 3 (d) 'byte for byte'; the checker 03:43 FIX 1): x and y md5 equal and shapes / dtypes equal. PASS iff 200 of 200. Beside only: float64 sums within 1e-6 relative ((258) 5's form), step losses equal count, step-1 loss rel diff.
"""
import sys, json, hashlib, os
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
ref, new, out = sys.argv[1:4]; os.path.exists(out) and sys.exit('REFUSED: output exists'); R, N = json.load(open(ref)), json.load(open(new))
pre = dict(ref_md5=md5f(ref), ref_code=R['code'].get('train3p4r2.py'), ref_cell=R.get('r2cell'), ref_seed=R['seed'], ref_helpers=R['helpers'], ref_F=R['F_FE3'], new_P=N['P_FE3'], new_helpers=N['helpers'], new_F=N['F_FE3'], new_base=N['base'], new_seed=N['seed'])
ok = pre['ref_code'] == '6dacd7bbde82519cd08b5fc5d94c5de9' and pre['ref_cell'] == 'T1R0' and pre['ref_seed'] == pre['new_seed'] == 511 and pre['ref_helpers'] == pre['new_helpers'] == 2 and pre['new_P'] == 0.0 and pre['new_base'] == 'T1R0' and pre['ref_F'] == pre['new_F'] and len(R['batches']) >= 200 and len(N['batches']) >= 200
ok or sys.exit(f'STOP: preconditions {pre}')
rel = lambda a, b: abs(a - b) / max(abs(a), abs(b), 1e-300)
rows = []
for a, b in zip(R['batches'][:200], N['batches'][:200]):
    same_md5 = a['x_md5'] == b['x_md5'] and a['y_md5'] == b['y_md5']; meta = all(a[k] == b[k] for k in ('x_shape', 'x_dtype', 'y_shape', 'y_dtype'))
    rows.append(dict(k=a['k'], md5=same_md5, sums=rel(a['x_sum'], b['x_sum']) <= 1e-6 and rel(a['y_sum'], b['y_sum']) <= 1e-6, meta=meta, match=meta and same_md5))
n = sum(r['match'] for r in rows); L = sum(x == y for x, y in zip(R['losses'][:200], N['losses'][:200]))
O = dict(tool='d_cmp.py', filed='(274) cd113b9a 3 (d); (274b) b16b0a05 3', pre=pre, new_md5=md5f(new), batches=len(rows), match=n, sums_within_1e6_beside=sum(r['sums'] for r in rows), losses_equal=L, loss1_rel=rel(R['losses'][0], N['losses'][0]), PASS=n == 200, code=md5f(os.path.abspath(__file__)), first_mismatch=next((r for r in rows if not r['match']), None))
json.dump(O, open(out, 'w'), indent=1); print('D', 'PASS' if O['PASS'] else 'FAIL', n, 'of 200 md5-equal; sums beside', O['sums_within_1e6_beside'], 'losses equal', L, out, md5f(out))
