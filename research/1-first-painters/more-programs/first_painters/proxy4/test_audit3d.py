""""""
import sys, os, tempfile, json, io, contextlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, zipfile, audit3d as X
def mk(tm, sl, sm, bad=None):
    d = tempfile.mkdtemp(); json.dump(dict(result=dict(pooled=dict(se_level=sl, se_more=sm))), open(f'{d}/FLAGS_d.json', 'w'))
    for k in range(12):
        b = io.BytesIO(); m = dict(precision=dict(X.FP32), train_loss='SECRET'); m.update(bad if bad and k == 3 else {}); np.savez(b, meta=json.dumps(m), u_tmed=tm, wins=np.arange(33), u_auc=np.array([object()], dtype=object))            # an unreadable score: touching it would fail
        with zipfile.ZipFile(f'{d}/d__HS__R__0B__s{k}.zip', 'w') as z: z.writestr(f'd__HS__R__0B__s{k}.npz', b.getvalue())
    with contextlib.redirect_stdout(io.StringIO()) as t: o = X.main('d', d)
    assert 'SECRET' not in t.getvalue() + open(f'{d}/AUDIT_d.json').read(); return o
T = np.r_[[100.] * 97, [215.] * 99, [240.] * 41]
o = mk(T, .026, .024); assert o['letters']['as_in_OC'] and o['level']['tag'] == o['more']['tag'] == 'ok'
o = mk(T[1:], .040, .029); assert not o['letters']['as_in_OC'] and o['level']['tag'] == X.TAG and o['more']['tag'] == 'ok' and o['more']['above_context_limit']; q = o['precision']; assert q['all_fp32_tf32_off'] and q['runs'] == len(q['matching']) == 12 and not q['NOT_matching']
for bad in (dict(precision=X.FP32 | dict(cudnn_tf32=True)), dict(precision=X.FP32 | dict(params=['torch.float16', 'torch.float32'])), dict(precision=None)):
    q = mk(T, .026, .024, bad)['precision']; assert not q['all_fp32_tf32_off'] and len(q['matching']) == 11 and q['NOT_matching'] == {'HS__R__0B__s3': bad['precision']}
print('OK audit3d')
