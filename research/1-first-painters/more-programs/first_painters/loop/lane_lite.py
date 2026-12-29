"""loop/lane_lite.py N ROW_HALF ...: paint_lane.py's jobs on the light painter (paint_lite.py, pinned below), N at a time, each through the memory gate at 3 GB. The .pid / .rc / .log files are the driver's; the driver takes the paintings up and runs T0. The watch (pressure, swap-outs) and PAINT_STOP are paint_lane.py's."""
import sys, os, time, threading; H = os.path.dirname(os.path.abspath(__file__)); src = open(f'{H}/paint_lane.py').read(); D_ = {'__file__': f'{H}/paint_lane.py', '__name__': 'pl'}; av = sys.argv[:]; exec(src[:src.index('for x in sys.argv[1:]:')], D_)
D, Q, say, watch, subprocess, json = (D_[k] for k in ('D', 'Q', 'say', 'watch', 'subprocess', 'json')); LITE = f'{H}/paint_lite.py'; assert D.md5f(LITE) == '254f6f1b8bbafeaf73a99558729dde69'
todo = av[2:]; lock = threading.Lock()
def work():
    while True:
        with lock:
            if not todo: return
            x = todo.pop(0)
        n, h = x.rsplit('_', 1); c = Q[n]; V = json.load(open(c['version'])); b = f'{H}/logs/paint_{n}_{h}'; assert h in D.HALVES and c['paint'] == '-' and D.md5f(c['version']) == c['version_md5']
        while True:
            if os.path.exists(b + '.pid') or os.path.exists(b + '.rc'): say(x, 'is taken already'); break
            if os.path.exists(f'{H}/PAINT_STOP'): return
            with lock: r = subprocess.run(['python3', '-I', D.GATE, '--need', '3'], capture_output=True).returncode
            if r: time.sleep(4); continue
            env = dict(os.environ, LE_DIALS='LABS/first_painters/data/teach/dials', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')
            p = subprocess.Popen(['/bin/bash', '-c', '"${@:2}" > "$1.log" 2>&1; echo $? > "$1.rc"', 'loopjob', b, *D.PY, LITE, h, c['version'], c['k0'], c['k1'], f'{H}/paint/PAINT_{n}_{h}.npz'], start_new_session=True, env=env, cwd=V['dir']); open(b + '.pid', 'w').write(str(p.pid)); say('START', x, p.pid)
            if watch(p, b): say(x, 'exit', open(b + '.rc').read().strip()); break
            say(x, 'STOPPED for memory; again in 3 minutes'); time.sleep(180)
T = [threading.Thread(target=work) for _ in range(int(av[1]))]; [t.start() for t in T]; [t.join() for t in T]; say('LANE ENDED')
