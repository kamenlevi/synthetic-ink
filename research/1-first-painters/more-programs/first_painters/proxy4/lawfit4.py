""""""
import sys, os, json, hashlib, re, io, contextlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); t = open(f'{H}/lawfit3.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('4103496d') and t.count('/v5-plain/ITEMS3_') == 1; OUT, LF = sys.argv[1:3]; L = json.load(open(LF)); sys.argv = ['lawfit3.py', OUT, '.25']; b = io.StringIO(); ns = {'__name__': '__main__', '__file__': f'{H}/lawfit3.py'}
class T(io.StringIO):
    def write(s, x): sys.__stdout__.write(x); sys.__stdout__.flush(); return b.write(x)
with contextlib.redirect_stdout(T()): exec(compile(t.replace('/v5-plain/ITEMS3_', '/v2rule/ITEMS3_'), 'lawfit3.py', 'exec'), ns)
J = json.load(open(OUT)); P = re.split(r'(?=^painter \d PHerc)', b.getvalue(), flags=re.M)[1:]; good = []
for p in P:
    k = re.match(r'painter (\d PHerc\d+)', p)[1]; row = dict((float(a), float(c)) for a, c in re.findall(r'(\d\.\d\d):(\d\.\d\d)', re.search(r'law by lo(.*)', p)[1])); lo = L['strength'][k]['lo']; good.append(row[round(lo, 2)] >= round(J['required'][k], 2)); print(f"{k}: mix at the gate {[round(x, 3) for x in L['mix'][k]]} -> new {[round(x, 3) for x in J['mix'][k]]} | filed lo {lo:.2f} (grid's choice now {J['strength'][k]['lo']:.2f}): share {row[round(lo, 2)]:.2f}, required {J['required'][k]:.3f} -> {'HOLDS' if good[-1] else 'DOES NOT HOLD'}")
print('FILED LAWS', 'ALL HOLD' if all(good) and len(good) == 4 else 'DO NOT ALL HOLD', 'on the repainted lists')
