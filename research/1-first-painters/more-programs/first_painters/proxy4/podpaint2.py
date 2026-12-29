"""
A painter that fails its venue check paints NOTHING. Printed: verdict of the venue check, names, times, md5s. No statistic of a painted crop.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
T0 = time.time(); KIT, OUT, MAXMIN, MAN, TODO = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5].split(','); DRY = 'PAINT_DRY' in os.environ; W = os.environ.get('PAINT_TMP', '/root/a3p'); PY = sys.executable; P = f'{W}/code/proxy4'; DEV = 'cpu' if DRY else 'cuda'; assert set(TODO) <= {'V2_m0', 'V2_m1', 'A3_0A', 'A3_0B', 'A3_1A', 'A3_1B', 'VENUE'}
for q in (OUT, f'{W}/logs'): os.makedirs(q, exist_ok=True)
R = dict(job='a3-paint', tasks=TODO, dry=DRY, max_minutes=MAXMIN, runs={})
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def save(): json.dump(R, open(f'{OUT}/RESULT_PAINT.json', 'w'), indent=1)
def log(*x): print(f'{time.time() - T0:6.0f}s', *x, flush=True)
def left(): return MAXMIN - 12 - (time.time() - T0) / 60                                      # the last minutes are for the download
def brief(rc, t):
    if rc == 0: return t.strip()[-900:]
    w = re.findall(r'File "([^"]+)", line (\d+)', t); e = re.findall(r'^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))\b', t, re.M); return f"ERROR {e[-1] if e else 'unknown type'} at {os.path.basename(w[-1][0]) + ':' + w[-1][1] if w else 'unknown place'} (full text only in the sealed log)"
def end(s, rc):
    if glob.glob(f'{W}/logs/*.txt'):
        with zipfile.ZipFile(f'{OUT}/logs_paint.zip', 'w', zipfile.ZIP_DEFLATED) as z: [z.write(p, os.path.basename(p)) for p in sorted(glob.glob(f'{W}/logs/*.txt'))]
    if not DRY: [shutil.rmtree(f'{W}/{q}', ignore_errors=True) for q in ('V2', 'A3')]
    R['data_deleted'] = not DRY and not any(os.path.exists(f'{W}/{q}') for q in ('V2', 'A3')); R['out_md5'] = {os.path.relpath(p, OUT): md5(p) for p in sorted(glob.glob(f'{OUT}/**/*', recursive=True)) if p.endswith(('.npz', '.zip')) or 'PAINT_' in os.path.basename(p) or 'VENUE_' in p}; R.update(status=s, total_s=round(time.time() - T0)); save(); log(len(R['out_md5']), 'files,', 'data deleted', R['data_deleted']); log('END', s); sys.exit(rc)
def run(tag, cmd, show=True, tmo=None):
    with open(f'{W}/logs/{tag}.txt', 'w') as h:
        try: rc = subprocess.run(cmd, stdout=h, stderr=subprocess.STDOUT, env=dict(os.environ, A3_KIT=W, PYTHONPATH=f'{W}/code/cgen4:{P}'), timeout=tmo).returncode
        except subprocess.TimeoutExpired: rc = 'timeout'
    t = open(f'{W}/logs/{tag}.txt').read(); log(tag, 'rc', rc, '|', brief(rc, t) if show or rc else ''); return rc
PROBE = "import torch; torch.backends.cudnn.allow_tf32 = False; a = torch.randn(4, 64, 160, 160, device='cuda'); c = torch.nn.Conv2d(64, 64, 3, padding=1).cuda(); s = float(c(a).sum()); assert s == s; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
if not DRY and run('cuda_probe', [PY, '-c', PROBE]): end('FAIL_CUDA_HOST', 10)
if md5(f'{KIT}/MANIFEST.json') != MAN: end('FAIL_KIT', 11)
M = json.load(open(f'{KIT}/MANIFEST.json')); R['kit'] = M
if any(not os.path.exists(f'{KIT}/{n}') or md5(f'{KIT}/{n}') != h for n, h in M.items()): end('FAIL_KIT', 11)
if not DRY:
    from importlib import metadata as md
    pin = {}
    for p in ('torch', 'torchvision', 'torchaudio'):
        try: pin[p] = md.version(p).split('+')[0]
        except md.PackageNotFoundError: pass
    open(f'{W}/constraints.txt', 'w').write(''.join(f'{k}=={v}\n' for k, v in pin.items())); R['pins'] = pin
    t = time.time(); rc = 1
    for k in (1, 2):                                                                         # a slow host gets 7 minutes per try, then the job stops instead of paying for a slow download
        rc = run(f'pip_{k}', [PY, '-m', 'pip', 'install', '-q', '--no-deps', '--break-system-packages', '--retries', '5', '--timeout', '60', '-c', f'{W}/constraints.txt', 'opencv-python-headless', 'scipy'], show=False, tmo=420)
        if rc == 0: break
    R['pip_s'] = round(time.time() - t); log('pip', R['pip_s'], 's')
    if rc or run('pip_check', [PY, '-c', f"import cv2, scipy, numpy; {PROBE}; assert torch.__version__.split('+')[0] == '{pin['torch']}'"]): end('FAIL_PIP', 12)
import numpy as np, cv2, torch
g = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]; R['gpu'] = g
if not DRY and (len(g) != 1 or '4090' not in g[0]): end('FAIL_GPU_TYPE', 13)
zipfile.ZipFile(f'{KIT}/code3.bin').extractall(W); R['code'] = {os.path.relpath(p, f'{W}/code'): md5(p) for p in sorted(glob.glob(f'{W}/code/**/*.py', recursive=True))}; log('code md5', {k: v[:8] for k, v in R['code'].items()})
if any(R['code'].get(k) != v for k, v in json.load(open(f'{KIT}/CODE.json')).items()): end('FAIL_CODE', 15)
FOLDS = 'LABS/first_painters/data/cgen4/pack_v1/FOLDS.json'          #
if not os.path.exists(FOLDS): os.makedirs(os.path.dirname(FOLDS), exist_ok=True); shutil.copyfile(f'{KIT}/FOLDS.json', FOLDS)
if md5(FOLDS) != M['FOLDS.json']: end('FAIL_FOLDS', 19)
mod = lambda t: int(t[-1]) if t[:2] == 'V2' else 1 - int(t[3]); need = sorted({0, 1} if 'VENUE' in TODO else {mod(t) for t in TODO}); good = set(); R['venue'] = {}
for m in need:
    f = f'{OUT}/VENUE_{m}.json'; rc = run(f'venue_{m}', [PY, f'{P}/venue.py', KIT, str(m), f'{KIT}/final_w_{m}.pt', f, '--device', DEV] + (['--n', '1', '--bs', '1', '--steps', '1'] if DRY else [])); R['venue'][m] = json.load(open(f))['verdict'] if rc == 0 else 'ERROR'; save()
    if R['venue'][m] == 'PASS' or DRY: good.add(m)
TODO = [t for t in TODO if t != 'VENUE']; R['refused'] = [t for t in TODO if mod(t) not in good]; TODO = [t for t in TODO if mod(t) in good]
for d in sorted({t[:2] for t in TODO}):
    os.makedirs(f'{W}/{d}', exist_ok=True); L = np.load(f'{KIT}/LABELS_{d}.npz')
    for k in sorted({q[2:] for q in L.files if q[:2] == 't_'}): o = L[f'o_{k}']; t = L[f't_{k}']; np.save(f'{W}/{d}/t_{k}.npy', np.stack([cv2.imdecode(t[a:b], cv2.IMREAD_GRAYSCALE) for a, b in zip(o[:-1], o[1:])])); np.save(f'{W}/{d}/pap_{k}.npy', L[f'pap_{k}'])
    if any(md5(f'{W}/{d}/{n}') != h for n, h in json.load(open(f'{KIT}/UNPACKED_{d}.json')).items()): end('FAIL_LABELS', 14)
    for n in ('MANIFEST_V5.json', 'STORES.json'): shutil.copyfile(f'{KIT}/{d}_{n}', f'{W}/{d}/{n}')
    if DRY: os.symlink(os.environ['PAINT_DRY'], f'{W}/{d}/win')
    elif run(f'fetch_{d}', [PY, f'{W}/code/cgen4/fetch5.py', f'{KIT}/FETCH_{d}.json', f'{W}/{d}/win', M[f'FETCH_{d}.json']], tmo=2400): end('FAIL_FETCH', 16)
for t in TODO:
    d, m = t[:2], mod(t); x = ['0', f'{KIT}/ITEMS_V2.npz'] if d == 'V2' else [t[3], f'{KIT}/ITEMS3_{t[3:]}.npz', ]; rc = run(t, [PY, f'{P}/paint4.py', f'{W}/{d}', *x, str(m), f'{KIT}/final_w_{m}.pt', f'{OUT}/{t}', t, '--device', DEV, '--venue', f'{OUT}/VENUE_{m}.json', '--max_min', f'{left():.1f}'] + (['--split', f'{KIT}/SPLIT3.json', '--cell', t[3:]] if d == 'A3' else []) + (['--dry', '--limit', '2', '--steps', '1', '--bs', '2'] if DRY else [])); R['runs'][t] = rc; save()
end('VENUE_FAIL' if R['refused'] else 'OK' if all(v == 0 for v in R['runs'].values()) else 'INCOMPLETE', 20 if R['refused'] else 0 if all(v == 0 for v in R['runs'].values()) else 4)
