"""pod_real2.py KIT OUT MAX_MINUTES MANIFEST_MD5 NAME: PARIS 4's REAL LETTERS AT SCALE ON A RENTED GPU (lab realp4, the test page). One machine = one start (real2_511 ..): all arms side by side, one download.
Made by mkpod.py from lab scale128's pod_real1.py 2494db3d. Changes: (1) 12 cores, 40 GB of memory and 125 GB of disk or it stops; (2) before anything big it measures the download for 40 s and stops if the machine is too slow; (3) p4pack.py fetches and packs the listed public Paris 4 windows, or copies a ready pack (P4_READY); no new 0139 windows; (4) real2.py trains; (5) that pack is deleted at the end too, its list with md5s comes back.
TRAINING ONLY. No letter list, no scoring window, no score, no lock line is in the kit. No 0211 scan."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time
T0 = time.time(); KIT, OUT, MAXMIN, MAN, NAME = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]; PY = sys.executable
DRY = os.environ.get('POD_DRY'); ROOT = DRY or '/'; MINCORES = float(os.environ.get('MINCORES', '12')) if DRY else 12
R = dict(job='real2', list=NAME, dry=bool(DRY), max_minutes=MAXMIN); os.makedirs(f'{OUT}/out', exist_ok=True); os.makedirs(f'{OUT}/logs', exist_ok=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def log(*x): print(f'{time.time() - T0:6.0f}s', *x, flush=True)
def save(): json.dump(R, open(f'{OUT}/RESULT_REAL2.json', 'w'), indent=1)
def left(): return MAXMIN - 1.5 - (time.time() - T0) / 60
def end(s, rc):
    n = 0
    for p in PUT:                                                                      # everything the kit put in place goes; on a dry run too, inside its own folder
        if os.path.exists(p): os.remove(p); n += 1
    [shutil.rmtree(q) for q in (NEW, P4N) if os.path.isdir(q)]          # the scans fetched here
    R['out_md5'] = {os.path.relpath(p, OUT): md5(p) for p in sorted(glob.glob(f'{OUT}/out/*'))}; R.update(status=s, total_s=round(time.time() - T0), kit_files_deleted=n); save(); log('END', s, '| files back', len(R['out_md5'])); sys.exit(rc)
PUT = []; NEW = P4N = '/nonexistent'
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
def memory():
    """"""
    n = []
    for f in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try: n.append(int(open(f).read()) / 1e9)
        except (OSError, ValueError): pass
    try: n.append(int(open('/proc/meminfo').read().split()[1]) / 1e6)
    except OSError: pass
    return min(n) if n else 0
R['memory_gb'], R['disk_gb'] = round(memory()), round(shutil.disk_usage(ROOT).free / 1e9); log('memory', R['memory_gb'], 'GB, disk free', R['disk_gb'], 'GB')
if not DRY and (R['memory_gb'] < 40 or R['disk_gb'] < 125): end('SLOW_HOST: too little memory or disk', 19)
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
        try: rc = subprocess.run([PY, '-m', 'pip', 'install', '-q', '--no-deps', '--break-system-packages', '--retries', '5', '--timeout', '60', '-c', '/tmp/constraints.txt', 'opencv-python-headless', 'scipy', 'tifffile'], timeout=420, stdout=open(f'{OUT}/logs/pip.txt', 'a'), stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired: rc = 1
        if rc == 0: break
    if rc: end('FAIL_PIP', 12)
    try: R['imagecodecs'] = subprocess.run([PY, '-m', 'pip', 'install', '-q', '--no-deps', '--break-system-packages', '--retries', '3', '--timeout', '60', 'imagecodecs'], timeout=180, stdout=open(f'{OUT}/logs/pip.txt', 'a'), stderr=subprocess.STDOUT).returncode          # a second way to read the maps; cv2 reads them too, its size limit is lifted in real1.py
    except subprocess.TimeoutExpired: R['imagecodecs'] = 'timeout'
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
C = json.load(open(f'{KIT}/RUN.json')); K3 = at(C['code2']); PK = at(C['pack']); P4N = f'{ROOT}/real2_p4'.replace('//', '/'); all(md5(at(p)) == h for p, h in C['pins'].items()) or end('FAIL_CODE', 15); md5(f'{KIT}/LIST_REAL2.json') == C['list2_md5'] or end('FAIL_CODE: the list', 15); os.path.exists(P4N) and end('FAIL_TREE: the Paris 4 pack is there already', 14)
E0 = dict(os.environ, LE_DIALS=at(C['dials']), PROXY_GB='28', PYTHONDONTWRITEBYTECODE='1'); READY = os.environ.get('P4_READY'); R['pack_from'] = READY or 'own download'          # P4_READY: a folder p4pack.py filled on another machine; it is copied and every window's md5 checked
def off(why): [p.kill() for p in J.values() if p.poll() is None]; end(why, 19)
if not READY and not DRY:
    q = subprocess.run([PY, '-B', PK, 'speed', f'{KIT}/LIST_REAL2.json'], env=dict(os.environ, MIN_MBS=str(C['min_mbs'])), capture_output=True, text=True, timeout=300); R['speed'] = q.stdout.strip()[-200:]; log(R['speed'])
    if q.returncode: off('SLOW_HOST: download')
J['p4'] = subprocess.Popen([PY, '-B', PK, 'copy', READY, C['list2_md5'], P4N] if READY else [PY, '-B', PK, 'fetch', f'{KIT}/LIST_REAL2.json', C['list2_md5'], P4N], env=dict(os.environ, PROCS=str(int(max(2, min(24, R['cores'] - 1)))), FETCH_MINUTES=str(C['fetch_minutes']), PYTHONDONTWRITEBYTECODE='1'), stdout=open(f'{OUT}/logs/p4.txt', 'w'), stderr=subprocess.STDOUT)
t = time.time(); late = False
while any(q.poll() is None for q in J.values()):
    time.sleep(.2 if DRY else 1)
    if time.time() - t > max(1080, 60 * C['fetch_minutes'] + 300): late = True; [q.kill() for q in J.values() if q.poll() is None]; break
R['prepare_s'] = round(time.time() - t); bad = [k for k, q in J.items() if q.wait()]; print(open(f'{OUT}/logs/p4.txt').read()[-3000:], flush=True)
os.path.exists(f'{P4N}/FETCHED.json') and shutil.copyfile(f'{P4N}/FETCHED.json', f'{OUT}/out/FETCHED_P4.json')
if bad: end(f"{'SLOW_HOST' if late else 'FAIL_PREPARE'}: {bad}", 19 if late else 16)
if TREE.get('fetch'): shutil.move(f"{w}/win/{TREE['fetch']['file']}", at(TREE['fetch']['path']))
shutil.rmtree(w, ignore_errors=True); bad = [p for p, h in TREE['files'].items() if md5(at(p)) != h]; log('tree', len(TREE['files']), 'files, wrong', len(bad), '| prepared in', R['prepare_s'], 's')
if bad: end(f'FAIL_TREE: {len(bad)} files differ', 14)
# ---- from here on mine
START = C['starts'][NAME]; HELP = int(max(3, min(12, R['cores'] - 1.5))); BUDGET = left() - 12; R.update(start=START, K=C['K'], arms=C['arms'], helpers=HELP, minutes_for_training=round(BUDGET, 1)); save()          # 12 minutes for saving and md5s: writing the big reader took nine on BIG1's machine 512 (the judge 06:31:32)
ENV = dict(E0, DEV='cpu' if DRY else 'cuda', HELP=str(HELP), CUBLAS_WORKSPACE_CONFIG=':4096:8', REAL_MINUTES=f'{BUDGET:.2f}')
log('training', NAME, 'helpers', HELP, 'minutes', round(BUDGET, 1)); h = subprocess.Popen([PY, '-B', K3, 'train', P4N, '-', f'{OUT}/out', str(C['K']), str(START), *C['arms']], cwd=os.path.dirname(K3), env=ENV, stdout=open(f'{OUT}/logs/train.txt', 'w'), stderr=subprocess.STDOUT); seen = 0
while h.poll() is None and left() > 0:
    time.sleep(.2 if DRY else 5); x = open(f'{OUT}/logs/train.txt').read(); x[seen:].count('\n') and print(x[seen:], end='', flush=True); seen = len(x)
late = h.poll() is None
if late: h.kill()
rc = h.wait(); x = open(f'{OUT}/logs/train.txt').read(); print(x[seen:], end='', flush=True); R.update(rc=rc, trained='TRAIN DONE' in x, readers=sorted(os.path.basename(p)[:-3] for p in glob.glob(f'{OUT}/out/*.pt')))
if late: end('PART: out of time', 20)
if rc == 19: end('SLOW_HOST: the timed steps', 19)
end('OK' if rc == 0 and R['trained'] else 'FAIL_TRAIN', 0 if rc == 0 and R['trained'] else 18)
