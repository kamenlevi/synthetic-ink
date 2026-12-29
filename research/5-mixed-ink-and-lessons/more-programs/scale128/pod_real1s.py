"""pod_real1s.py KIT OUT MAX_MINUTES MANIFEST_MD5 NAME: REAL1's CANDIDATE RALLP AGAIN WITH THE LETTER LABELS OF PHerc0139 AND 0814 MOVED ONTO THE INK, ON A RENTED GPU (lab scale128, the test page, the judge's the test rules). One machine trains all three starts side by side (NAME = real1s).
Made by mkpod_real1s.py from pod_big1.py 8e9b4649. When the training has ended and its weights lie in OUT with their md5s printed, and only then, look.zip and nine.zip are unpacked and bigmap.py, a second program, maps whole windows with the three new readers and, as time allows, with REAL1's finished RALLP, RALL and RBARE.
On the machine: training windows as for REAL1; for the maps scans and papyrus masks under numbers. No letter list, no label of a judged window, no name of one, no score, no 0211. If time is short the maps wait and the weights come home.
Back come only weights, maps, records and logs; every scan is deleted at the end."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time
T0 = time.time(); KIT, OUT, MAXMIN, MAN, NAME = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]; PY = sys.executable
DRY = os.environ.get('POD_DRY'); ROOT = DRY or '/'; MINCORES = float(os.environ.get('MINCORES', '9')) if DRY else 9
R = dict(job='real1s', list=NAME, dry=bool(DRY), max_minutes=MAXMIN); os.makedirs(f'{OUT}/out', exist_ok=True); os.makedirs(f'{OUT}/logs', exist_ok=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def log(*x): print(f'{time.time() - T0:6.0f}s', *x, flush=True)
def save(): json.dump(R, open(f'{OUT}/RESULT_REAL1S.json', 'w'), indent=1)
def left(): return MAXMIN - 1.5 - (time.time() - T0) / 60
def end(s, rc):
    n = 0
    for p in PUT:                                                                      # everything the kit put in place goes; on a dry run too, inside its own folder
        if os.path.exists(p): os.remove(p); n += 1
    os.path.isdir(NEW) and shutil.rmtree(NEW)          # the scans fetched here
    os.path.isdir(LK) and shutil.rmtree(LK)            # the windows to look at
    R['out_md5'] = {os.path.relpath(p, OUT): md5(p) for p in sorted(glob.glob(f'{OUT}/out/*'))}; R.update(status=s, total_s=round(time.time() - T0), kit_files_deleted=n); save(); log('END', s, '| files back', len(R['out_md5'])); sys.exit(rc)
PUT = []; NEW = LK = '/nonexistent'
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
C = json.load(open(f'{KIT}/RUN.json')); K2 = at(C['code']); NEW = f'{ROOT}/real1_new'.replace('//', '/'); md5(K2) == C['code_md5'] or end('FAIL_CODE: real1.py', 15); md5(f'{KIT}/LIST_REAL1.json') == C['list_md5'] or end('FAIL_CODE: the list', 15); os.path.exists(NEW) and end('FAIL_TREE: the new pack is there already', 14)
LST = f'{KIT}/LIST_REAL1.json'; E0 = dict(os.environ, LE_DIALS=at(C['dials']), PROXY_GB='28', PYTHONDONTWRITEBYTECODE='1', LABELS_AT=at(json.load(open(LST))['labels'])); J['new'] = subprocess.Popen([PY, '-B', K2, 'fetch', LST, C['list_md5'], NEW], cwd=os.path.dirname(K2), env=E0, stdout=open(f'{OUT}/logs/new.txt', 'w'), stderr=subprocess.STDOUT)
t = time.time(); late = False
while any(q.poll() is None for q in J.values()):
    time.sleep(.2 if DRY else 1)
    if time.time() - t > 1080: late = True; [q.kill() for q in J.values() if q.poll() is None]; break
R['prepare_s'] = round(time.time() - t); bad = [k for k, q in J.items() if q.wait()]; print(open(f'{OUT}/logs/new.txt').read()[-3000:], flush=True)
os.path.exists(f'{NEW}/FETCHED.json') and shutil.copyfile(f'{NEW}/FETCHED.json', f'{OUT}/out/FETCHED.json')
if bad: end(f"{'SLOW_HOST' if late else 'FAIL_PREPARE'}: {bad}", 19 if late else 16)
if TREE.get('fetch'): shutil.move(f"{w}/win/{TREE['fetch']['file']}", at(TREE['fetch']['path']))
shutil.rmtree(w, ignore_errors=True); bad = [p for p, h in TREE['files'].items() if md5(at(p)) != h]; log('tree', len(TREE['files']), 'files, wrong', len(bad), '| prepared in', R['prepare_s'], 's')
if bad: end(f'FAIL_TREE: {len(bad)} files differ', 14)
# ---- from here on mine
START = C['starts'][NAME]; HELP = int(max(3, min(12, R['cores'] - 1.5))); BUDGET = left() - 2; R.update(start=START, K=C['K'], arms=C['arms'], helpers=HELP, minutes_for_training=round(BUDGET, 1)); save()          # 2 minutes for saving and md5s
ENV = dict(E0, DEV='cpu' if DRY else 'cuda', HELP=str(HELP), CUBLAS_WORKSPACE_CONFIG=':4096:8', REAL_MINUTES=f'{BUDGET:.2f}')
log('training', NAME, 'helpers', HELP, 'minutes', round(BUDGET, 1)); h = subprocess.Popen([PY, '-B', K2, 'train', NEW, f'{OUT}/out', str(C['K']), str(START), *C['arms']], cwd=os.path.dirname(K2), env=ENV, stdout=open(f'{OUT}/logs/train.txt', 'w'), stderr=subprocess.STDOUT); seen = 0
while h.poll() is None and left() > 0:
    time.sleep(.2 if DRY else 5); x = open(f'{OUT}/logs/train.txt').read(); x[seen:].count('\n') and print(x[seen:], end='', flush=True); seen = len(x)
late = h.poll() is None
if late: h.kill()
rc = h.wait(); x = open(f'{OUT}/logs/train.txt').read(); print(x[seen:], end='', flush=True); R.update(rc=rc, trained='TRAIN DONE' in x, readers=sorted(os.path.basename(p)[:-3] for p in glob.glob(f'{OUT}/out/*.pt')))
if late: end('PART: out of time', 20)
if rc == 19: end('SLOW_HOST: the timed steps', 19)
if rc == 0 and R['trained'] and os.path.exists(f'{KIT}/look.zip'):          # the judge (308): weights first, with their md5s; then the scans to look at; then a second program
    R['weights'] = {os.path.basename(p): md5(p) for p in sorted(glob.glob(f'{OUT}/out/*.pt'))}; save(); log('WEIGHTS SAVED', json.dumps(R['weights'])); LK = f'{ROOT}/big1_look'.replace('//', '/'); os.path.exists(LK) and end('FAIL_TREE: the look folder is there already', 14)
    for z in ('look.zip', 'nine.zip'):
        if os.path.exists(f'{KIT}/{z}'):
            with zipfile.ZipFile(f'{KIT}/{z}') as q: q.extractall(LK)
    I = json.load(open(f'{LK}/INDEX.json')); bad = [n for n, h_ in I['md5'].items() if md5(f'{LK}/{n}') != h_]; log('LOOK', len(I['stats']), 'windows, files wrong', len(bad)); MAP = os.path.join(os.path.dirname(K2), 'bigmap.py'); R['maps'] = {}
    for tag, f, kind in [(f'RALLP_S__s{q}', f'{OUT}/out/T3__RALLP_S__0B__s{q}.pt', 'S') for q in str(START).split(',')] + [(f'{a}__s{q}', f'{LK}/{a}_{q}.pt', 'S') for a in ('RALLP', 'RALL', 'RBARE') for q in str(START).split(',')]:
        if bad or not os.path.exists(f): R['maps'][tag] = 'not on the machine' if not bad else 'files differ'; continue
        need = 4 if kind == 'H' else 1
        for p in '12':
            if left() < need: R['maps'][tag] = f'no time for pass {p}'; break
            t = time.time()
            try: q = subprocess.run([PY, '-B', MAP, 'map', LK, f'{OUT}/out', tag, f, kind, p], cwd=os.path.dirname(MAP), env=ENV, timeout=max(5, left() * 60 - 20), stdout=open(f'{OUT}/logs/map.txt', 'a'), stderr=subprocess.STDOUT).returncode
            except subprocess.TimeoutExpired: q = 'timeout'
            need = 1.15 * (time.time() - t) / 60 + .3
            if q: R['maps'][tag] = f'pass {p}: {q}'; break
        else: R['maps'][tag] = subprocess.run([PY, '-B', MAP, 'same', f'{OUT}/out', tag], cwd=os.path.dirname(MAP), env=ENV, capture_output=True, text=True).stdout.strip()[-400:]
        log('MAP', tag, R['maps'][tag]); save()
end('OK' if rc == 0 and R['trained'] else 'FAIL_TRAIN', 0 if rc == 0 and R['trained'] else 18)
