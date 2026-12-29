"""

  1. step-1 loss equal to 1e-6 relative;
  2. stream order identical (same batch index k at each position, same shapes and dtypes);
  3. at least 180 / 200 batches md5-equal (x and y both);
  4. every float difference (x_sum) at most 1e-5 relative;
  5. label differences in at most 10 batches, each at most 5 000 px, measured as |y_sum(A) - y_sum(B)| (the test rules's own unit,
     e.g. Part A's "+/-509 px"); a batch whose y md5 differs but whose y_sum is equal counts as a label-diff batch of 0.
Otherwise FAULT. Prints one line and writes a json. Read-only on both logs.
"""
import json, sys, hashlib
a_p, b_p, out = sys.argv[2], sys.argv[3], sys.argv[1]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 200
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
A, B = json.load(open(a_p)), json.load(open(b_p)); ba, bb = A['batches'][:n], B['batches'][:n]
rel = lambda x, y: abs(x - y) / max(abs(x), abs(y), 1e-300)
la, lb = A.get('losses') or [], B.get('losses') or []
l1a = la[0] if la else None; l1b = lb[0] if lb else None
l1a = l1a[-1] if isinstance(l1a, (list, tuple)) else l1a; l1b = l1b[-1] if isinstance(l1b, (list, tuple)) else l1b
c1 = l1a is not None and l1b is not None and rel(float(l1a), float(l1b)) <= 1e-6
c2 = len(ba) == len(bb) == n and all(x['k'] == y['k'] and x['x_shape'] == y['x_shape'] and x['y_shape'] == y['y_shape']
                                       and x['x_dtype'] == y['x_dtype'] and x['y_dtype'] == y['y_dtype'] for x, y in zip(ba, bb))
eq = sum(x['x_md5'] == y['x_md5'] and x['y_md5'] == y['y_md5'] for x, y in zip(ba, bb)); c3 = eq >= 180
fw = max((rel(x['x_sum'], y['x_sum']) for x, y in zip(ba, bb)), default=0.0); c4 = fw <= 1e-5
lab = [(x['k'], abs(x['y_sum'] - y['y_sum'])) for x, y in zip(ba, bb) if x['y_md5'] != y['y_md5']]
c5 = len(lab) <= 10 and all(d <= 5000 for _, d in lab)
ok = bool(c1 and c2 and c3 and c4 and c5)
r = {'rule': '(294) bf0152eef4ea9d3f058387607fc405d1 section 1', 'code': md5(__file__), 'a': a_p, 'a_md5': md5(a_p), 'b': b_p, 'b_md5': md5(b_p), 'n': n,
     'verdict': 'MATCH_294' if ok else 'FAULT', 'c1_loss1': [l1a, l1b, c1], 'c2_order': c2, 'c3_md5_equal': [eq, c3], 'c4_worst_float_rel': [fw, c4],
     'c5_label_batches': [lab, c5]}
json.dump(r, open(out, 'w'), indent=1)
print(f"{r['verdict']} | loss1 {l1a} vs {l1b} {c1} | order {c2} | md5-equal {eq} / {n} {c3} | worst float rel {fw:.2e} {c4} | label batches {len(lab)} max {max([d for _, d in lab], default=0)} {c5}")
print('OUT', out, md5(out))
