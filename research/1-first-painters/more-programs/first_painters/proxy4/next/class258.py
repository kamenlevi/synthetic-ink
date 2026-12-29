"""the test rulesdd191e section 3 (the painter lab): the replay class Read 1 / Read 2 use, from the control's verdict. Both looks are kept side by side.
  first look = CLASS.json under (255e) 1 (FAULT, 4f6b46f0); control = ctl_check's output (its verdict, rates and checker md5).
  CONTROL PASSES -> cls NONDETERMINISM, tagged 'second look after the cross-host float-level finding'; anything else -> cls FAULT (stands as filed).
"""
import json, sys, hashlib, time
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
c1, m1, ct, mc, out = sys.argv[1:6]
md5f(c1) == m1 or sys.exit('REFUSED: first-look class is not the posted md5'); md5f(ct) == mc or sys.exit('REFUSED: control output is not the posted md5')
A, K = json.load(open(c1)), json.load(open(ct)); K['rule'] == '(258) 16dd191e section 2' or sys.exit('REFUSED: not the (258) control output')
ok = K['verdict'] == 'CONTROL PASSES'
O = dict(cls='NONDETERMINISM' if ok else 'FAULT', tag='second look after the cross-host float-level finding' if ok else 'FAULT stands as filed ((258) 3)', rule='(258) 16dd191e section 3',
         first_look=dict(cls=A['cls'], file_md5=m1, rule=A['rule'], gap=A['gap'], band=A['band'], weights=A['weights']), control=dict(verdict=K['verdict'], good=K['good_pass'], bad=K['bad_pass'], file_md5=mc, checker=K['checker']),
         code=md5f(__file__), when=time.strftime('%F %T'))
json.dump(O, open(out, 'w'), indent=1); print(O['cls'], '|', O['tag'], '| first look', A['cls'], '| control', K['verdict'], K['good_pass'], K['bad_pass'], '|', out, md5f(out))
