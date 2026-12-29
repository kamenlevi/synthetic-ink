"""

  from cores import Pool;  with Pool('t1', name) as p: results = p.map(f, tasks)          results come in task order, so the answer never depends on the number of workers
"""
import atexit, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
CORES = 15; WEIGHT = dict(paid=4., t1=2., paint=1.); DIR = os.environ.get('CORES_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shares')
def alive(p):
    try: os.kill(p, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True
def jobs(d=None):
    o = {}
    for f in os.listdir(d or DIR):
        try: j = json.load(open(f'{d or DIR}/{f}'))
        except (ValueError, OSError): continue          # being written, or just gone
        if alive(j['pid']): o[f] = j
    return o
def shares(J, total=CORES):
    """whole cores by weight, at least 1 each; what rounding leaves goes to the largest remainders, ties by file name"""
    if not J: return {}
    W = sum(j['weight'] for j in J.values()); x = {k: total * j['weight'] / W for k, j in J.items()}; n = {k: max(1, int(v)) for k, v in x.items()}
    for k in sorted(x, key=lambda k: (-(x[k] - int(x[k])), k)):
        if sum(n.values()) < total: n[k] += 1
    return n
class Pool:
    def __init__(s, kind, name='', most=CORES, every=5.): s.kind, s.name, s.most, s.every = kind, name, most, every; s.c = threading.Condition(); s.busy = 0; s.t = 0; s.lim = 1; s.seen = []
    def __enter__(s):
        s.me = f'{os.getpid()}_{id(s)}.json'; f = f'{DIR}/{s.me}'; json.dump(dict(pid=os.getpid(), name=s.name, kind=s.kind, weight=WEIGHT[s.kind], since=time.time()), open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); atexit.register(s.leave); s.ex = ThreadPoolExecutor(s.most); return s
    def leave(s):
        try: os.remove(f'{DIR}/{s.me}')          # its own registration file only
        except FileNotFoundError: pass
    def __exit__(s, *a): s.ex.shutdown(); s.leave()
    def limit(s):
        if time.time() - s.t > s.every: s.lim = min(s.most, shares(jobs()).get(s.me, 1)); s.t = time.time(); s.seen.append(s.lim)
        return s.lim
    def run(s, f, a):
        with s.c:
            while s.busy >= s.limit(): s.c.wait(1.)
            s.busy += 1
        try: return f(a)
        finally:
            with s.c: s.busy -= 1; s.c.notify_all()
    def submit(s, f, a): return s.ex.submit(s.run, f, a)
    def map(s, f, T): return [q.result() for q in [s.submit(f, a) for a in T]]
def selftest():
    import subprocess, tempfile; ok = []; chk = lambda n, x: (ok.append(bool(x)), print('ok  ' if x else 'BAD ', n)); j = lambda w: dict(weight=w)
    chk('alone: all 15', shares(dict(a=j(2))) == dict(a=15)); chk('two alike: 8 and 7', sorted(shares(dict(a=j(2), b=j(2))).values()) == [7, 8]); chk('T1 and painting: 10 and 5', shares(dict(a=j(2), b=j(1))) == dict(a=10, b=5)); chk('20 jobs: at least 1 each', min(shares({str(i): j(1) for i in range(20)}).values()) == 1)
    d = tempfile.mkdtemp(); me = [sys.executable, '-I', '-B', os.path.abspath(__file__), '_job']; e = lambda: dict(os.environ, CORES_DIR=d); a = subprocess.Popen(me + ['7'], env=e(), stdout=subprocess.PIPE, text=True); time.sleep(2.5); b = subprocess.Popen(me + ['2'], env=e(), stdout=subprocess.PIPE, text=True); A, B = (json.loads(p.communicate()[0]) for p in (a, b))
    chk(f"live: the first job {A['seen']}, the second {B['seen']}", A['seen'][0] == 15 and min(A['seen']) in (7, 8) and A['seen'][-1] == 15 and set(B['seen']) <= {7, 8}); chk('never more tasks at once than its share', A['most'] <= 15 and B['most'] <= 8); chk('same answers in order', A['sum'] == B['sum']); chk('no file left behind', os.listdir(d) == [])
    open(f'{d}/x.json', 'w').write(json.dumps(dict(pid=999999, weight=2))); chk('a dead job counts for nothing', jobs(d) == {}); print('CORES SELFTEST', 'PASS' if all(ok) else 'FAIL', f'{sum(ok)} / {len(ok)}'); return all(ok)
def _job(sec):
    now = [0, 0]; L = threading.Lock()
    def f(i):
        with L: now[0] += 1; now[1] = max(now)
        time.sleep(.03)
        with L: now[0] -= 1
        return i * i
    with Pool('t1', 'test', every=.3) as p:
        t = time.time()
        while time.time() - t < float(sec): r = p.map(f, range(60))
    print(json.dumps(dict(seen=p.seen, most=now[1], sum=r)))
if __name__ == '__main__':
    a = sys.argv[1:] or ['show']
    if a[0] == '_job': _job(a[1])
    elif a[0] == 'selftest': sys.exit(0 if selftest() else 1)
    else: J = jobs(); n = shares(J); print('\n'.join(f"{n[k]:2d} cores  {j['kind']:5s} {j['name']} pid {j['pid']}" for k, j in J.items()) or 'no job registered')
