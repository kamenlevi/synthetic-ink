"""

Order (fail fast): CUDA probe (allocate, one convolution) -> kit md5s -> pip (torch held at the image's version) + CUDA again -> labels unpacked and md5 checked -> fetch5.py (public CT, every md5 checked) -> self test -> 200-step speed test, projected finish ->
train (resume file every 2,500 steps in OUT) -> w on the inner windows, frozen -> checks on the held-out fold -> pool for this fold.
Status in RESULT_POD5.json, exit code: OK 0 | FAIL_CUDA_HOST 10 (bad host: relaunch elsewhere) | FAIL_KIT 11 | FAIL_PIP 12 | FAIL_LABELS 13 | FAIL_FETCH 14 | FAIL_SELFTEST 15 | FAIL_TOO_SLOW 16 | WALL_GUARD 17 (last.pt saved: put it into the kit as RESUME_f<fold>.pt) | FAIL_TRAIN 18 | FAIL_PICKW 19 | FAIL_CHECK 20.
Public TRAIN windows only; fetch5.py refuses every key that is not in the pinned list."""
import glob, hashlib, json, os, shutil, subprocess, sys, time
T0 = time.time(); KIT, OUT, MAXMIN, FOLD = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); FL = set(sys.argv[5:]); SMOKE = '--smoke' in FL; DEV = 'cpu' if SMOKE else 'cuda'; assert FOLD in (0, 1) and FL <= {'--no_fetch', '--no_pip', '--smoke'}
os.makedirs(OUT, exist_ok=True); R = dict(job=f'cgen5-f{FOLD}', fold=FOLD, smoke=SMOKE, max_minutes=MAXMIN, steps={}); PY = sys.executable; W = os.environ.get('CGEN5_WORK', '/root/cgen5'); LIST_070 = 25          # minutes kept for w, checks and the end
LIST_MD5 = '0c39c2101a8555a7c5c71d799153912e'
def log(*x): print(f'{time.time() - T0:7.0f}s', *x, flush=True)
def save(): json.dump(R, open(f'{OUT}/RESULT_POD5.json', 'w'), indent=1)
def left(): return MAXMIN - 6 - (time.time() - T0) / 60
def end(s, rc): R.update(status=s, total_s=round(time.time() - T0)); save(); log('END', s); sys.exit(rc)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def run(tag, cmd, tmo=None):
    t = time.time(); f = open(f'{OUT}/{tag}.log', 'w')
    try: rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=tmo, env=dict(os.environ, CGEN5_CFG=f'{KIT}/CFG5.json')).returncode
    except subprocess.TimeoutExpired: rc = 'timeout'
    f.close(); q = open(f'{OUT}/{tag}.log').read(); R['steps'][tag] = dict(rc=rc, s=round(time.time() - t), tail=q[-700:]); save(); log(tag, 'rc', rc, f'{time.time() - t:.0f}s |', q.strip().split('\n')[-1][:300]); return rc
PROBE = "import torch; a = torch.randn(4, 64, 160, 160, device='cuda'); c = torch.nn.Conv2d(64, 64, 3, padding=1).cuda(); s = float(c(a).float().sum()); assert s == s; torch.zeros(int(8e9), dtype=torch.uint8, device='cuda'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')"
if not SMOKE and run('cuda_probe', [PY, '-c', PROBE], 180) != 0: end('FAIL_CUDA_HOST', 10)
M = json.load(open(f'{KIT}/MANIFEST.json')); bad = [n for n, h in M.items() if not os.path.exists(f'{KIT}/{n}') or md5(f'{KIT}/{n}') != h]; R['kit'] = M; log('kit files', len(M), 'bad', bad)
need = {'cg5.py', 'train5.py', 'check5.py', 'detector5.py', 'fetch5.py', 'CFG5.json', 'MANIFEST_V5.json', 'STORES.json', 'FETCH5_LIST.json', 'labels.npz', 'REAL_0.npz', 'REAL_1.npz', 'REF5.json'}
if bad or not need <= set(M): end('FAIL_KIT', 11)
if '--no_pip' not in FL:                                                                     # the image's torch is never replaced (d4x FIX-TORCH)
    from importlib import metadata as md
    pin = {}
    for p in ('torch', 'torchvision', 'torchaudio'):
        try: pin[p] = md.version(p).split('+')[0]
        except md.PackageNotFoundError: pass
    open('/root/cgen5_constraints.txt', 'w').write(''.join(f'{k}=={v}\n' for k, v in pin.items())); R['pins'] = pin
    if run('pip', [PY, '-m', 'pip', 'install', '-q', '--break-system-packages', '-c', '/root/cgen5_constraints.txt', 'opencv-python-headless', 'scipy'], 1200) != 0 or run('pip_check', [PY, '-c', f"import cv2, scipy, numpy; {PROBE}; assert torch.__version__.split('+')[0] == '{pin['torch']}'"], 180) != 0: end('FAIL_PIP', 12)
import numpy as np
os.makedirs(W, exist_ok=True); st = json.load(open(f'{KIT}/STORES.json'))['files']; z = np.load(f'{KIT}/labels.npz')
for n in z.files: np.save(f'{W}/{n}.npy', z[n])
for n in ('MANIFEST_V5.json', 'STORES.json', 'REAL_0.npz', 'REAL_1.npz', 'REF5.json'): shutil.copyfile(f'{KIT}/{n}', f'{W}/{n}')
bad = [n for n, v in st.items() if not n.startswith('sv_') and (not os.path.exists(f'{W}/{n}') or md5(f'{W}/{n}') != v['md5'])]; log('labels unpacked, bad', bad)
if bad: end('FAIL_LABELS', 13)
if '--no_fetch' in FL:
    for n in st:
        if n.startswith('sv_') and not os.path.exists(f'{W}/{n}'): os.symlink(f'{KIT}/{n}', f'{W}/{n}')
    bad = [n for n, v in st.items() if n.startswith('sv_') and md5(f'{W}/{n}') != v['md5']]
    if bad: end('FAIL_FETCH', 14)
elif run('fetch', [PY, f'{KIT}/fetch5.py', f'{KIT}/FETCH5_LIST.json', W, LIST_MD5, f'{KIT}/STORES.json'], 2400) != 0: end('FAIL_FETCH', 14)
try: q, p = open('/sys/fs/cgroup/cpu.max').read().split(); cpus = int(q) / int(p)
except Exception: cpus = os.cpu_count()
cpus = min(cpus, os.cpu_count()); wk = 1 if SMOKE else max(2, min(16, int(cpus) - 2)); R.update(cpus=cpus, workers=wk); log('cpus', cpus, 'loader workers', wk); os.environ['OMP_NUM_THREADS'] = '2'
if run('selftest', [PY, f'{KIT}/check5.py', 'selftest', '--data', W, '--fold', str(FOLD), '--device', DEV], 600) != 0: end('FAIL_SELFTEST', 15)
tr = lambda o, *x: [PY, f'{KIT}/train5.py', '--data', W, '--fold', str(FOLD), '--out', o, '--device', DEV, '--workers', str(wk), *(('--steps', '8', '--bs', '1', '--nwin', '3', '--ch', '64,64,64,64', '--ink_every', '4', '--ink_n', '2', '--ink_steps', '1', '--last_every', '4', '--ckpt_every', '4') if SMOKE else ()), *x]
CF = json.load(open(f'{KIT}/CFG5.json')); STEPS = 8 if SMOKE else CF['steps']; n = 4 if SMOKE else 200
if run('speed', tr(f'{W}/speed', '--stop_at', str(n), '--log_every', str(n // 4), '--ink_n', '0'), 1200) != 4: end('FAIL_TRAIN', 18)
L = [json.loads(q) for q in open(f'{W}/speed/train_log.jsonl')][-2:]; sp = sum(q['s_per_step'] for q in L) / 2; shutil.rmtree(f'{W}/speed'); r0 = f'{KIT}/RESUME_f{FOLD}.pt'; o = f'{OUT}/fold{FOLD}'; os.makedirs(o, exist_ok=True); done = 0
if os.path.exists(r0): shutil.copyfile(r0, f'{o}/last.pt'); import torch; done = torch.load(r0, map_location='cpu', weights_only=False)['step']
proj = (STEPS - done) * sp / 60 * 1.05 + 3; R.update(s_per_step=sp, loader_wait_share=[q['wait_share'] for q in L], gpu_gb=L[-1]['gpu_gb'], resumed_at=done, projected_train_min=round(proj, 1), min_left=round(left(), 1)); save()
log(f"SPEED {sp:.3f} s per step, GPU waits for the loader {L[-1]['wait_share']:.0%} of the time, {L[-1]['gpu_gb']} GB | training needs {proj:.0f} min, then up to {LIST_070} for w and checks; {left():.0f} min left -> projected finish at minute {(time.time() - T0) / 60 + proj + LIST_070:.0f} of {MAXMIN:.0f}")
if proj + LIST_070 > left(): end('FAIL_TOO_SLOW', 16)
rc = run('train', tr(o, '--max_min', str(round(left() - LIST_070, 1)), *(['--resume'] if done else []))); R['final_md5'] = md5(f'{o}/final.pt') if rc == 0 else None
if rc != 0: end('WALL_GUARD' if rc == 4 else 'FAIL_TRAIN', 17 if rc == 4 else 18)
ck = [PY, f'{KIT}/check5.py']; dry = ['--dry', '--nwin', '3'] if SMOKE else []
if run('pickw', ck + ['pickw', '--data', W, '--ckpt', f'{o}/final.pt', '--out', f'{o}/final_w.pt', '--device', DEV, *(dry + ['--n', '3', '--steps', '1'] if SMOKE else [])]) != 0: end('FAIL_PICKW', 19)
w = json.load(open(f'{o}/final_w.json')); R['w'] = {k: w[k] for k in ('w', 'why', 'inner_list_md5')}; log('w', w['w'], w['why'])
if run('rows', ck + ['rows', '--data', W, '--ckpt', f'{o}/final_w.pt', '--out', f'{OUT}/check', '--device', DEV, '--bs', '8', '--n', str(CF['check_letters_per_bin']), '--steps', str(CF['sampler_steps']), *(['--dry', '--nwin', '5', '--n', '4', '--steps', '1', '--mem_q', '1', '--cnn_ep', '1'] if SMOKE else [])]) != 0: end('FAIL_CHECK', 20)
run('pool', ck + ['pool', '--rows', f'{OUT}/check/ROWS_{FOLD}.npz', '--out', f'{OUT}/check/CHECK_{FOLD}.json', *(['--nb', '30'] if SMOKE else [])])
os.remove(f'{o}/last.pt'); R['out_md5'] = {os.path.relpath(p, OUT): md5(p) for p in sorted(glob.glob(f'{OUT}/**/*', recursive=True)) if p.endswith(('.pt', '.npz')) or 'CHECK_' in p}; R['out_mb'] = round(sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/**/*', recursive=True) if os.path.isfile(p)) / 1e6); end('OK', 0)
