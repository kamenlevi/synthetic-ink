"""loop/ft/cloud/pod_ft.py KIT OUT MAX_MINUTES MANIFEST_MD5 LISTNAME: THE SHORT FINE-TUNE ON A RENTED GPU (the painter lab, the lead 22 Dec 00:36 (4)). One machine does a whole list of short trainings, one after another or a few side by side.

TRAINING ONLY. No letter list, no scoring window, no score, no lock line is in the kit; score_ft.py isn't either. No 0211.
The kit is small on purpose: Paris 4's scans come as lossless pictures and are rebuilt here, the public scans are fetched by the machine itself; every rebuilt file must have the Mac file's md5.
It stops before training if: too few cores, the wrong card, a kit file differs, the libraries differ from the image's pins, the first four batches of the check stream aren't the Mac's, or 50 timed steps say a training would need more than SLOWMIN minutes.
Back come only weights, records and logs. The crops and scans are deleted at the end."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time
T0 = time.time(); KIT, OUT, MAXMIN, MAN, NAME = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]; PY = sys.executable
DRY = os.environ.get('POD_DRY'); ROOT = DRY or '/'; MINCORES = float(os.environ.get('MINCORES', '9')) if DRY else 9; SLOWMIN = 11; K = 1000          #
R = dict(job='ft_cloud', list=NAME, dry=bool(DRY), max_minutes=MAXMIN, runs={}); os.makedirs(f'{OUT}/out', exist_ok=True); os.makedirs(f'{OUT}/logs', exist_ok=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def log(*x): print(f'{time.time() - T0:6.0f}s', *x, flush=True)
def save(): json.dump(R, open(f'{OUT}/RESULT_FT.json', 'w'), indent=1)
def left(): return MAXMIN - 1.5 - (time.time() - T0) / 60
def end(s, rc):
    n = 0
    for p in PUT:                                                                      # everything the kit put in place goes; on a dry run too, inside its own folder
        if os.path.exists(p): os.remove(p); n += 1
    R['out_md5'] = {os.path.relpath(p, OUT): md5(p) for p in sorted(glob.glob(f'{OUT}/out/*'))}; R.update(status=s, total_s=round(time.time() - T0), kit_files_deleted=n); save(); log('END', s, '| files back', len(R['out_md5'])); sys.exit(rc)
PUT = []
def cores(root='/sys/fs/cgroup'):
    """"""
    n = [os.cpu_count() or 1] + ([len(os.sched_getaffinity(0))] if hasattr(os, 'sched_getaffinity') else [])
    for f in ('cpu.max', 'cpu/cpu.cfs_quota_us'):
        try:
            q = open(f'{root}/{f}').read().split(); p = q[1] if len(q) > 1 else open(f'{root}/cpu/cpu.cfs_period_us').read()
            if q[0] not in ('max', '-1'): n.append(int(q[0]) / int(p))
        except (OSError, ValueError): pass
    return min(n)
R['cores'] = float(os.environ['DRYCORES']) if DRY else round(cores(), 1); log('cores', R['cores'])
if R['cores'] < MINCORES: end('SLOW_HOST: too few cores', 19)
if md5(f'{KIT}/MANIFEST.json') != MAN: end('FAIL_KIT: manifest', 11)
M = json.load(open(f'{KIT}/MANIFEST.json')); bad = [n for n, h in M.items() if not os.path.exists(f'{KIT}/{n}') or md5(f'{KIT}/{n}') != h]
if bad: end(f'FAIL_KIT: {len(bad)} files', 11)
if not DRY:
    from importlib import metadata as md
    pin = {}
    for p in ('torch', 'torchvision', 'torchaudio'):
        try: pin[p] = md.version(p).split('+')[0]
        except md.PackageNotFoundError: pass
    open('/tmp/constraints.txt', 'w').write(''.join(f'{k}=={v}\n' for k, v in pin.items())); rc = 1
    for k in (1, 2):
        try: rc = subprocess.run([PY, '-m', 'pip', 'install', '-q', '--no-deps', '--break-system-packages', '--retries', '5', '--timeout', '60', '-c', '/tmp/constraints.txt', 'opencv-python-headless', 'scipy'], timeout=420, stdout=open(f'{OUT}/logs/pip.txt', 'a'), stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired: rc = 1
        if rc == 0: break
    if rc: end('FAIL_PIP', 12)
    P = "import torch, numpy, cv2, scipy; a = torch.randn(4, 64, 160, 160, device='cuda'); c = torch.nn.Conv2d(64, 64, 3, padding=1).cuda(); s = float(c(a).sum()); assert s == s; print(torch.__version__, numpy.__version__, cv2.__version__, scipy.__version__, torch.cuda.get_device_name(0), torch.cuda.device_count())"
    q = subprocess.run([PY, '-c', P], capture_output=True, text=True); R['versions'] = q.stdout.strip()
    if q.returncode or not R['versions'].startswith(pin['torch']): end('FAIL_CUDA_HOST', 10)
    if '4090' not in R['versions'] or not R['versions'].endswith(' 1'): end('FAIL_GPU_TYPE', 13)
    log(R['versions'])
import zipfile
TREE = json.load(open(f'{KIT}/TREE.json')); at = lambda p: os.path.join(ROOT, p.lstrip('/'))          # TREE: path on the Mac -> md5; every file of the training sits here at the path it has on the Mac
clash = [p for p in TREE['files'] if os.path.exists(at(p))]
if clash: end(f'FAIL_TREE: {len(clash)} files are there already', 14)
for p in TREE['files']: os.makedirs(os.path.dirname(at(p)), exist_ok=True); PUT.append(at(p))
for z in TREE['zips']:
    with zipfile.ZipFile(f'{KIT}/{z}') as q:
        for n in q.namelist():
            if '/' + n not in TREE['files']: end('FAIL_TREE: a file the list does not name', 14)
            with q.open(n) as f, open(at(n), 'wb') as g: shutil.copyfileobj(f, g, 1 << 22)
w = f'{OUT}/../work_ft'; os.makedirs(w, exist_ok=True); np_ = str(int(max(2, R['cores'] // 3))); J = {}
def bg(tag, cmd): J[tag] = subprocess.Popen(cmd, stdout=open(f'{OUT}/logs/{tag}.txt', 'w'), stderr=subprocess.STDOUT)
for b, p in TREE['pictures'].items(): bg('unpack_' + b, [PY, '-B', f'{KIT}/pngsv.py', 'unpack', f'{KIT}/{b}', at(p), TREE['files'][p], np_])
if TREE.get('fetch'): bg('fetch', [PY, '-B', f'{KIT}/fetch5.py', f"{KIT}/{TREE['fetch']['list']}", f'{w}/win', M[TREE['fetch']['list']], f"{KIT}/{TREE['fetch']['stores']}"])
t = time.time(); late = False
while any(q.poll() is None for q in J.values()):
    time.sleep(.2 if DRY else 1)
    if time.time() - t > 900: late = True; [q.kill() for q in J.values() if q.poll() is None]; break
R['prepare_s'] = round(time.time() - t); bad = [k for k, q in J.items() if q.wait()]
if bad: end(f"{'SLOW_HOST' if late else 'FAIL_PREPARE'}: {bad}", 19 if late else 16)
if TREE.get('fetch'): shutil.move(f"{w}/win/{TREE['fetch']['file']}", at(TREE['fetch']['path']))
shutil.rmtree(w, ignore_errors=True); bad = [p for p, h in TREE['files'].items() if md5(at(p)) != h]; log('tree', len(TREE['files']), 'files, wrong', len(bad), '| prepared in', R['prepare_s'], 's')
if bad: end(f'FAIL_TREE: {len(bad)} files differ', 14)
C = json.load(open(f'{KIT}/LISTS.json')); L = C['lists'][NAME]; FT = os.path.join(ROOT, C['ft'].lstrip('/')); FTD = os.path.dirname(FT); md5(FT) == C['ft_md5'] or end('FAIL_CODE: ft3.py', 15)
def ram():
    """"""
    if DRY: return float(os.environ.get('DRYRAM', '64'))
    n = [os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')]
    for f in ('memory.max', 'memory/memory.limit_in_bytes'):
        try: q = open(f'/sys/fs/cgroup/{f}').read().strip(); q.isdigit() and n.append(int(q))
        except OSError: pass
    return min(n) / 1e9
R['ram_gb'] = round(ram()); JOBS = min(len(L), 3, max(2, int(R['cores'] // 8)), max(1, int(R['ram_gb'] // 18))); HELP = int(max(3, min(8, R['cores'] // JOBS - 1))); R.update(jobs=JOBS, helpers=HELP); log('RAM', R['ram_gb'], 'GB | side by side', JOBS, 'helpers each', HELP)          # two at once even on 10 cores: while one builds its stream (one core, a minute or two), the other trains
ENV = dict(os.environ, DEV='cpu' if DRY else 'cuda', HELP=str(HELP), LE_DIALS=os.path.join(ROOT, C['dials'].lstrip('/')), PROXY_GB='28', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
def start(tag, args): return subprocess.Popen([PY, '-B', FT, *map(str, args)], cwd=FTD, env=ENV, stdout=open(f'{OUT}/logs/{tag}.txt', 'w'), stderr=subprocess.STDOUT)
def text(tag): return open(f'{OUT}/logs/{tag}.txt').read()
s, p, b, *arms = C['check'][NAME]                                                      # the check stream: a painted one of this list, at the seed whose first four batches the Mac recorded
q = subprocess.run([PY, '-B', os.path.join(FTD, 'r5/first45.py'), s, str(b)], cwd=FTD, env=ENV, capture_output=True, text=True, timeout=1200); open(f'{OUT}/logs/first4.txt', 'w').write(q.stdout + q.stderr); g = re.findall(r'^FIRST4 (.*)$', q.stdout, re.M)
if q.returncode or not g: end('FAIL_FIRST4: did not run', 16)
g = json.loads(g[0]); w = C['first4'][f'{s} {b}']; eq = sum(x == y for x, y in zip(g['md5'], w['md5'])); far = max(abs(x - y) / max(1., n) for x, y, n in zip(g['sum'], w['sum'], w['abs'])); R['first4'] = dict(stream=s, equal=eq, of=len(w['md5']), largest_sum_gap=far); log('first four batches', R['first4'])
if len(g['md5']) != len(w['md5']) or far > 1e-6 or g['ink'] != w['ink']: end("FAIL_FIRST4: not the Mac's crops", 17)          # ft3.py's own tolerance for 'near' (1 in a million); the label counts must be exact
t = time.time(); c = start('timing', ['train', s, p, b, 50, f'{OUT}/timing', *arms]).wait(); x = re.findall(r'built (\d+) s', text('timing')); y = re.findall(r'50 ([0-9.]+) s a step', text('timing'))
if c or not x or not y: end('FAIL_TIMING', 18)
est = (float(x[0]) + K * float(y[0])) / 60; shutil.rmtree(f'{OUT}/timing', ignore_errors=True); R['timing'] = dict(build_s=float(x[0]), s_a_step=float(y[0]), minutes_a_training=round(est, 1)); log('timing', R['timing']); save()
if est > SLOWMIN: end(f'SLOW_HOST: {est:.1f} min a training', 19)
R['forecast'] = dict(minutes_for_the_list=round(est * len(L) * 1.3 / JOBS), minutes_left=round(left()), trainings=len(L)); log('forecast', R['forecast']); save()          # what doesn't fit is left out, in the list's own order, and named in not_started; this Mac can finish it
todo = [list(map(str, l)) for l in L]; live = {}; fails = 0; name = lambda l: f"{l[0][4:].split(':')[0] if l[0].startswith('NEW=') else l[0]}_p{l[1]}_b{l[2]}"
while todo or live:
    while todo and len(live) < JOBS and fails < 2:
        if left() < 1.6 * est * (1 + .3 * (JOBS - 1)): log('no time for', len(todo), 'more'); R['not_started'] = [name(l) for l in todo]; todo = []; break
        l = todo.pop(0); live[name(l)] = (start(name(l), ['train', l[0], l[1], l[2], K, f'{OUT}/out', *l[3:]]), time.time())
    if fails >= 2 and todo: R['not_started'] = [name(l) for l in todo]; todo = []; log('two trainings failed, nothing new starts')
    time.sleep(.2 if DRY else 3)
    for n in list(live):
        h, t = live[n]
        if h.poll() is None and left() > 0: continue
        if h.poll() is None: h.kill(); h.wait()
        ok = h.returncode == 0 and 'TRAIN DONE' in text(n); fails += not ok; R['runs'][n] = dict(rc=h.returncode, ok=ok, sec=round(time.time() - t)); live.pop(n); save(); log(n, R['runs'][n])
R['bridge'] = {}
for f, w in C['bridge'].items():                                                       # trainings the Mac has done too: were the crops the same, byte for byte, over all 1,000 steps?
    f_ = f'{OUT}/out/{f}.json'
    if os.path.exists(f_): j = json.load(open(f_)); R['bridge'][f] = dict(same_crops=j['batches'] == w['batches'], loss_here=j['loss'], loss_mac=w['loss']); log('BRIDGE', f, R['bridge'][f])
end('OK' if not fails and not R.get('not_started') else 'PART', 0 if not fails else 20)
