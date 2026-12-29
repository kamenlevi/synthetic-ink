""""""
import hashlib
t=open('fast/probe_fast.py').read(); assert hashlib.md5(t.encode()).hexdigest()=='74f0b606892f720af0ac9c09a3d7ebbe'
def r(a,b,n=1):
    global t; assert t.count(a)==n,(t.count(a),a); t=t.replace(a,b)
r("    T = [0., 0.]; pool = Pool(","    T = [0., 0.]; pool = Mine(")
r("def cmd_stream(","class Mine(Pool):\n    def limit(s): return max(1, super().limit() - HELP)\nHELP = int(os.environ.get('HELP', '4'))\ndef cmd_stream(")
r("print(stream, seed, 'built', f'{time.time() - t0:.0f} s', flush=True)","z = imp('cutter').Ahead(z, HELP, n); print(stream, seed, 'built', f'{time.time() - t0:.0f} s', flush=True)")
open('fast/probe_fast2.py','w').write(t); print('probe_fast2.py',hashlib.md5(t.encode()).hexdigest())
