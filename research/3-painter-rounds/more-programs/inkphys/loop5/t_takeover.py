"""device.takeover on the real rehearsal files: passes as they are; stops on other features, other code, another common.py. PASS / FAIL only"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import device as DV, numpy as np; from common import *
D = f'{HERE}/mock6'; ok = []; r = DV.takeover(D); ok += [len(r) == 8 and all(r.values())]
def stops(word):
    try: DV.takeover(D); return False
    except SystemExit as e: return word in str(e)
real = np.load; DV.np = type('N', (), dict(load=staticmethod(lambda f: real(f if 'mock6/F_PLANT_P4B' not in f else f.replace('F_PLANT', 'F_REAL'))), array_equal=staticmethod(np.array_equal))); ok += [stops('F_PLANT_P4B')]; DV.np = np
m = DV.md5f; DV.md5f = lambda f: '0' if f == f'{HERE}/cnn3.py' else m(f); ok += [stops('other code')]; DV.md5f = lambda f: '0' if f.endswith('loop5/crops/REAL_P4B_LOOP.npz') else m(f); ok += [stops('other real letters')]; DV.md5f = m
o = open; DV.open = lambda f, *a: o(f, *a) if not str(f).endswith('loop5/common.py') else type('T', (), dict(read=lambda s: o(f).read() + '#'))(); ok += [stops('common.py differs')]
print(len(ok), sum(ok), 'TEST', 'PASS' if all(ok) else 'FAIL', ok)
