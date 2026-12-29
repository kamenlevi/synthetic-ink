"""

Order: kit md5s -> GPUs -> unpack -> fetch, every window's md5 -> batches and starting weights must equal the Mac's (REF.npz: labels exactly, numbers within 1e-4), else STOP -> probe one run alone -> probe two at once -> if 19,200 steps + 20 % don't fit into LIMIT hours: STOP with what was measured -> both runs side by side -> windows deleted.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
T0 = time.time(); MAN = '__MANIFEST__'; DRY = 'KA_DRY' in os.environ; IN = os.environ.get('KA_IN', 'DATA'); OUT = os.environ.get('KA_OUT', 'DATA'); W = os.environ.get('KA_TMP', '/tmp/ka3d'); STEPS, SEEDS, LIMIT, HELP = (2 if DRY else 19200), (131, 132), 8.0, 1; PY = sys.executable; CH = f'{W}/code/proxy4/next/ka_child.py'; R = dict(job='ka3d trial', dry=DRY, steps=STEPS, runs={})
for q in (OUT, f'{W}/logs'): os.makedirs(q, exist_ok=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def log(*x): print(f'{time.time() - T0:6.0f}s', *x, flush=True)
def save(): json.dump(R, open(f'{OUT}/RESULT_KA3D.json', 'w'), indent=1)
def end(s, rc):
    if not DRY: shutil.rmtree(f'{W}/win', ignore_errors=True); [os.remove(p) for p in glob.glob(f'{W}/*.npy')]
    with zipfile.ZipFile(f'{OUT}/logs.zip', 'w', zipfile.ZIP_DEFLATED) as z: [z.write(p, os.path.basename(p)) for p in sorted(glob.glob(f'{W}/logs/*.txt'))]
    R['out_md5'] = {os.path.basename(p): md5(p) for p in sorted(glob.glob(f'{OUT}/KA__*'))}; R.update(status=s, total_s=round(time.time() - T0)); save(); log('END', s); sys.exit(rc)
def start(tag, args, gpu): h = open(f'{W}/logs/{tag}.txt', 'w'); e = dict(os.environ, A3_KIT=W, PROXY_GB='12', OMP_NUM_THREADS='1'); e |= {} if gpu is None else {'CUDA_VISIBLE_DEVICES': str(gpu)}; return tag, subprocess.Popen([PY, CH, *map(str, args)], stdout=h, stderr=subprocess.STDOUT, env=e), time.time()
def wait(J):
    o = {}
    for tag, p, t in J:
        rc = p.wait(); x = open(f'{W}/logs/{tag}.txt').read(); w = re.findall(r'File "([^"]+)", line (\d+)', x); e = re.findall(r'^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))\b', x, re.M); log(tag, 'rc', rc, '|', x.strip().split('\n')[-1][:300] if rc == 0 else f"ERROR {e[-1] if e else 'unknown type'} at {os.path.basename(w[-1][0]) + ':' + w[-1][1] if w else 'unknown place'}"); o[tag] = (rc, x.strip().split('\n')[-1], round(time.time() - t))
    return o
K = [os.path.dirname(p) for p in glob.glob(f'{IN}/**/MANIFEST.json', recursive=True) if md5(p) == MAN]
if not K: end('NO_KIT', 11)
K = K[0]; M = json.load(open(f'{K}/MANIFEST.json'))
if any(not os.path.exists(f'{K}/{n}') or md5(f'{K}/{n}') != h for n, h in M.items()): end('FAIL_KIT', 11)
import numpy as np, cv2, torch
R['gpu'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]; R['torch'] = [torch.__version__, torch.version.cuda]; R['cpus'] = os.cpu_count(); R['ram_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1); log(R['gpu'], R['torch'], 'cpus', R['cpus'], 'ram', R['ram_gb'])
if not DRY and (len(R['gpu']) != 2 or any('T4' not in g for g in R['gpu'])): end('OTHER_GPUS', 13)
zipfile.ZipFile(f'{K}/KA_CODE.bin').extractall(W); C = json.load(open(f'{K}/CODE_MD5.json'))
if any(md5(f'{W}/{n}') != h for n, h in C.items()): end('FAIL_CODE', 15)
L = np.load(f'{K}/LABELS_1B.npz'); o, t = L['o'], L['t']; np.save(f'{W}/t_1.npy', np.stack([cv2.imdecode(t[a:b], cv2.IMREAD_GRAYSCALE) for a, b in zip(o[:-1], o[1:])])); np.save(f'{W}/pap_1.npy', L['pap']); [shutil.copyfile(f'{K}/{n}', f'{W}/{n}') for n in ('MANIFEST_V5.json', 'STORES.json', 'SPLIT_1B.json', 'REF.npz')]
F = 'LABS/first_painters/data/cgen4/pack_v1/FOLDS.json'                    # the frozen px.py reads this small file (groups of public segments) from this path at import
if not os.path.exists(F): os.makedirs(os.path.dirname(F), exist_ok=True); shutil.copyfile(f'{K}/FOLDS.json', F)
if md5(F) != M['FOLDS.json']: end('FAIL_FOLDS', 19)
t = time.time()
if DRY: assert os.path.isdir(f'{W}/win')
else:
    with open(f'{W}/logs/fetch.txt', 'w') as h: rc = subprocess.run([PY, f'{W}/code/cgen4/fetch5.py', f'{K}/FETCH_1B.json', f'{W}/win', M['FETCH_1B.json']], stdout=h, stderr=subprocess.STDOUT).returncode
    if rc: end('FAIL_FETCH', 16)
R['fetch_s'] = round(time.time() - t); log('58 public training windows in', R['fetch_s'], 's'); save(); DEV = 'cpu' if DRY else 'cuda'; g = (None, None) if DRY else (0, 1); NP = 2 if DRY else 200; nh = 0 if DRY else HELP
x = wait([start('check', ['check', W, ','.join(map(str, SEEDS)), f'{OUT}/CHECK.npz'], g[0])])['check']
if x[0]: end('FAIL_CHECK', 17)
R['same_batches'], R['largest_difference'] = json.loads(x[1]); log('batches and starting weights equal to the Mac:', R['same_batches'], R['largest_difference'])
if not R['same_batches']: end('OTHER_BATCHES', 17)
R['setup_s'] = round(time.time() - T0); pr = lambda tag, s, gp: start(tag, ['probe', W, s, DEV, NP, nh], gp); a = wait([pr('probe_alone', SEEDS[0], g[0])]); b = wait([pr('probe_two_a', SEEDS[0], g[0]), pr('probe_two_b', SEEDS[1], g[1])]); R['probe'] = {k: json.loads(v[1]) if v[0] == 0 else 'FAILED' for k, v in (a | b).items()}; save()
if 'FAILED' in R['probe'].values(): end('FAIL_PROBE', 18)
R['hours_expected'] = round(max(R['probe'][k]['ms_per_step'] for k in ('probe_two_a', 'probe_two_b')) * STEPS / 3.6e6, 2); log('two at once, expected hours', R['hours_expected'])
if (time.time() - T0) / 3600 + 1.2 * R['hours_expected'] > LIMIT: end('TOO_SLOW', 0)
o = wait([start(f'run_{s}', ['run', W, OUT, s, DEV, STEPS, nh], q) for s, q in zip(SEEDS, g)]); R['runs'] = {k: dict(rc=v[0], s=v[2]) for k, v in o.items()}
end('OK' if all(v[0] == 0 for v in o.values()) else 'RUN_FAILED', 0 if all(v[0] == 0 for v in o.values()) else 4)
