"""device.py's takeover of check 1, with made-up rehearsal readings; no score file of a painted letter exists here (halves = () -> only the takeover part runs)"""
import sys, os, tempfile, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import device
from common import *
T = tempfile.mkdtemp(); c = {q: md5f(f'{HERE}/{q}.py') for q in ('cnn3', 'fitcnn', 'common')}; K = [f'd1 real-only MPS / CPU | {h} {n}|{f}' for h in ('P4A', 'P4B') for n in ('RR', 'PLANT') for f in ('crop', 'window')]
def go(dev, code):
    device.REH = f'{T}/r.json'; json.dump(dict(device=dev, code=code), open(device.REH, 'w'))
    try: o = device.check(f'{HERE}/f1', ['v2'], ()); return 'PASS' if set(o.values()) == {'PASS'} and len(o) == 8 else 'FAIL'
    except SystemExit as e: return 'stop'
P = {k: 'PASS' for k in K}; got = [go(P | {'d4 x': 'PASS'}, c), go(P | {K[3]: 'FAIL'}, c), go({k: 'PASS' for k in K[1:]}, c), go(P, c | {'cnn3': '0' * 32}), go(P, c | {'common': '0' * 32}), go(P, c | {'fitcnn': '0' * 32})]
want = ['PASS', 'FAIL', 'stop', 'stop', 'stop', 'stop']; print(got, 'expected', want, 'TEST', 'PASS' if got == want else 'FAIL')
