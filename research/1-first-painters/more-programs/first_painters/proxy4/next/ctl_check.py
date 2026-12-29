"""the test rulesdd191e section 2: the replay checker under test, as filed (the painter lab). Reads step logs written by train3p4fl.py; prints and writes one verdict per run, then the rates.
  A run PASSES if (1) each of the first N (200) batches matches the Mac reference: x and y md5 equal, or, where an md5 differs, x_sum and y_sum equal within 1e-6 relative; AND (2) its step-1 loss agrees within 1e-5 relative:
     
  Filed rates ((32)-(34) style): known-good 3 / 3 pass AND known-bad 0 / 4 pass -> CONTROL PASSES; any known-good fail -> FAULT STANDS (host-dependent data or start); any known-bad pass -> CHECKER BLIND, FAULT STANDS.
  Beside, no effect: per run the count of md5-equal batches, the largest relative sum difference, the step-1 losses, the host lines.
"""
import argparse, json, hashlib, sys
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
rel = lambda a, b: abs(a - b) / max(abs(a), abs(b), 1e-300)
def batches(ref, run, n):
    R, Q = ref['batches'][:n], run['batches'][:n]; ok = len(R) == n and len(Q) == n; eq = 0; worst = 0.
    for r, q in zip(R, Q):
        same = r['x_md5'] == q['x_md5'] and r['y_md5'] == q['y_md5']; eq += same
        d = max(rel(r['x_sum'], q['x_sum']), rel(r['y_sum'], q['y_sum'])); worst = max(worst, d)
        if not same and (d > 1e-6 or r['x_shape'] != q['x_shape'] or r['y_shape'] != q['y_shape']): ok = False
    return ok, eq, worst
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('ref'); p.add_argument('out'); p.add_argument('--good', nargs=3, required=True); p.add_argument('--bad', nargs=4, required=True); p.add_argument('--n', type=int, default=200); a = p.parse_args()
    ref = json.load(open(a.ref)); ref['bad'] is None and ref['device'] == 'cpu' and ref['arm'] == 'PUBFM0' and ref['seed'] == 511 or sys.exit('REFUSED: not the Mac reference of PUBFM0 s511')
    G = {f: json.load(open(f)) for f in a.good}; B = {f: json.load(open(f)) for f in a.bad}
    all(g['bad'] is None and g['device'] == 'cuda' and g['arm'] == 'PUBFM0' and g['seed'] == 511 for g in G.values()) or sys.exit('REFUSED: a known-good log is not a PUBFM0 s511 cuda run without --bad')
    sorted(b['bad'] for b in B.values()) == ['bright', 'host', 'init', 'stream'] or sys.exit('REFUSED: the four known-bad logs must be host / bright / stream / init')
    len({g['logger'] for g in list(G.values()) + list(B.values()) + [ref]}) == 1 or sys.exit('REFUSED: logs from different logger versions')
    V = {}
    for f, g in G.items():
        ok, eq, w = batches(ref, g, a.n); l1 = g['losses'][0]; others = [h['losses'][0] for k, h in G.items() if k != f]; lok = all(rel(l1, o) <= 1e-5 for o in others)
        V[f] = dict(kind='good', passes=bool(ok and lok), batches_ok=bool(ok), batches_md5_equal=eq, worst_rel_sum=w, loss1=l1, loss1_ok=bool(lok), loss1_others=others, gpu=g['gpu'])
    for f, b in B.items():
        ok, eq, w = batches(ref, b, a.n); l1 = b['losses'][0]; lok = rel(l1, ref['losses'][0]) <= 1e-5
        V[f] = dict(kind='bad-' + b['bad'], passes=bool(ok and lok), batches_ok=bool(ok), batches_md5_equal=eq, worst_rel_sum=w, loss1=l1, loss1_ok=bool(lok), loss1_ref=ref['losses'][0])
    ng = sum(v['passes'] for v in V.values() if v['kind'] == 'good'); nb = sum(v['passes'] for v in V.values() if v['kind'] != 'good')
    verdict = 'CONTROL PASSES' if ng == 3 and nb == 0 else 'FAULT STANDS: a known-good run failed' if ng < 3 else 'FAULT STANDS: the checker is blind (a known-bad run passed)'
    O = dict(rule='(258) 16dd191e section 2', checker=md5f(__file__), ref=a.ref, ref_md5=md5f(a.ref), logs={f: md5f(f) for f in list(G) + list(B)}, runs=V, good_pass=f'{ng} / 3', bad_pass=f'{nb} / 4', verdict=verdict)
    json.dump(O, open(a.out, 'w'), indent=1)
    for f, v in V.items(): print(v['kind'], 'PASS' if v['passes'] else 'FAIL', f"batches_ok {v['batches_ok']} md5-equal {v['batches_md5_equal']}/{a.n} worst_rel {v['worst_rel_sum']:.2e} loss1 {v['loss1']:.9g} loss1_ok {v['loss1_ok']}", f)
    print(verdict, f'good {ng} / 3, bad {nb} / 4', a.out, md5f(a.out))
