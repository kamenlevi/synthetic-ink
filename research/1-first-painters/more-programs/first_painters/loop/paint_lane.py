"""loop/paint_lane.py ROW_HALF [ROW_HALF ...]: starts the driver's own painting jobs, one after another, taking its own turn at the memory gate (the driver gives way to anyone waiting there and would never start). Command, environment, log, pid and rc files are the driver's (Loop.job); the driver picks the result up and runs T0. A job that has a pid file already is left alone. File PAINT_STOP ends it."""
import sys, os, re, json, csv, subprocess, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import driver as D
Q = {r['name']: r for r in csv.DictReader(open(f'{H}/CANDIDATES.tsv'), delimiter='\t')}; say = lambda *a: print(time.strftime('%T'), *a, flush=True)
def sw(): return int(re.search(r'Swapouts:\s+(\d+)', subprocess.run(['vm_stat'], capture_output=True, text=True).stdout)[1])
def watch(p, b):
    """True when the job ended by itself. If macOS's memory pressure passes 1 or swap-outs pass 10 MB in 10 s: the job's pid file goes first (so the driver doesn't take it for a failed job), then the wrapper, then the painter"""
    a = sw()
    while True:
        try: p.wait(10); return True
        except subprocess.TimeoutExpired: pass
        c = sw(); lv = int(subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True, text=True).stdout)
        if lv > 1 or c - a > 640:
            kids = subprocess.run(['pgrep', '-P', str(p.pid)], capture_output=True, text=True).stdout.split(); os.rename(b + '.pid', b + time.strftime('.pid_stopped_%H%M%S')); p.kill(); [os.kill(int(k), 15) for k in kids]; p.wait(); say('pressure', lv, 'swap-outs', c - a); return False
        a = c
for x in sys.argv[1:]:
    n, h = x.rsplit('_', 1); c = Q[n]; V = json.load(open(c['version'])); b = f'{H}/logs/paint_{n}_{h}'; assert h in D.HALVES and c['paint'] == '-' and D.md5f(c['version']) == c['version_md5'] and D.md5f(D.CROPS) == D.PINS[D.CROPS]
    while True:
        if os.path.exists(b + '.pid') or os.path.exists(b + '.rc'): say(x, 'is taken already'); break
        if os.path.exists(f'{H}/PAINT_STOP'): sys.exit('PAINT_STOP')
        if subprocess.run(['python3', '-I', D.GATE, '--need', '10', '--wait', '20'], capture_output=True).returncode: time.sleep(1); continue
        if os.path.exists(b + '.pid'): continue
        env = dict(os.environ, LE_DIALS='LABS/first_painters/data/teach/dials', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
        p = subprocess.Popen(['/bin/bash', '-c', '"${@:2}" > "$1.log" 2>&1; echo $? > "$1.rc"', 'loopjob', b, *D.PY, D.CROPS, 'paint', h, 'LOOP', c['version'], c['k0'], c['k1'], f'{H}/paint/PAINT_{n}_{h}.npz'], start_new_session=True, env=env, cwd=V['dir']); open(b + '.pid', 'w').write(str(p.pid)); say('START', x, p.pid)
        if watch(p, b): say(x, 'exit', open(b + '.rc').read().strip()); break
        say(x, 'STOPPED for memory; again in 3 minutes'); time.sleep(180)
say('LANE ENDED')
