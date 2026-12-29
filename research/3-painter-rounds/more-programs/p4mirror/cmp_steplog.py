"""lab p4mirror: identity control of two (258) step logs: the 'batches' rows (k, x/y md5, float64 sum, shape, dtype) and the 'losses' list must be byte-equal as JSON (json.dumps, same key order).
"""
import sys, json, hashlib
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); h = lambda x: hashlib.md5(json.dumps(x).encode()).hexdigest()
eqb, eql = json.dumps(a['batches']) == json.dumps(b['batches']), json.dumps(a['losses']) == json.dumps(b['losses'])
fb = next((i for i, (x, y) in enumerate(zip(a['batches'], b['batches'])) if x != y), None); fl = next((i for i, (x, y) in enumerate(zip(a['losses'], b['losses'])) if x != y), None)
R = dict(PASS=bool(eqb and eql and len(a['batches']) == len(b['batches']) == 200 and len(a['losses']) == len(b['losses']) == 200), ref=sys.argv[1], mine=sys.argv[2], n_batches=[len(a['batches']), len(b['batches'])], n_losses=[len(a['losses']), len(b['losses'])],
         batches_equal=eqb, losses_equal=eql, first_batch_diff=fb, first_loss_diff=fl, batches_md5=[h(a['batches']), h(b['batches'])], losses_md5=[h(a['losses']), h(b['losses'])], loss_1=[a['losses'][0], b['losses'][0]], loss_200=[a['losses'][-1], b['losses'][-1]])
print(json.dumps(R)); len(sys.argv) > 3 and json.dump(R, open(sys.argv[3], 'w'), indent=1)
