"""lab tune reads on the filed 0211 windows (the test rulesa9b1f46, (242a) 879c00c0, (242b) e5dd25b5). CPU, nice >= 15, 4 threads. No label, no teacher, no reader here.
READ of a window: V = render '0'[3:20, r0:r0+448, c0:c0+448] (17 layers, uint8); P = px mask & ~blank (blank = windows.py's OUT_blank/<name>.npy, md5-checked); V[:, ~P_mask_or_blank] untouched
  except V[:, blank] = 0 BEFORE anything is computed ((92) e). If the filed checks say REVERSED, V = V[::-1] (stack flipped) for every later use.
checks WINDOWS.json OUT.json   (242a) 2's letter-free checks 2 and 3 (check 1 is by code, in the prefile). Per window: the mean over P of each of the 17 layers = its profile; place profile = mean of
  its windows (place = PLACE3D); pooled = mean over places. FWHM of (pooled - its min) in layers printed beside (the pack's is not on file).
  C2 surface index: s = efree surface() (host.py's copy) of the pooled profile; PASS if 7.0 <= s <= 9.0 (the pack's index 8, +-1). The pooled profile's argmax is printed beside.
  C3 normal direction, with r = round(s): D = pooled[r-4] - mean(pooled[r+2 .. min(r+8, 16)]) (the pack: host grey 99 at s-4, 77 at s+2..s+8, so D > 0 there).
     95 % interval of D by 4000 place draws (seed 59). NORMAL if the interval lies above 0; REVERSED if below 0 (then the stack is flipped, filed, binding A, B and every later 0211 use);
     AMBIGUOUS otherwise (filed; the judge rules before any target).
  
a WINDOWS.json CHECKS.json OUT.json   candidate A: host.py bf259d46's stats_window() unchanged on each read window (V, P); window HG = its median over tiles; place = mean of its windows;
  HG_0211 = mean over places (host.py's pooling). Targets = fit_rules.py 79cd66e5's predict(FIT_v2in f11e56fd 'params', {'HG': HG_0211})['R2'] (G8, G9 = a / HG; G5, G6 = the R1 constants).
  Refused unless CHECKS has C2 PASS and C3 NORMAL or REVERSED. Writes OUT (targets, HG, per-window stats) WITHOUT printing any value; prints counts and the md5 only."""
import os, sys, json, hashlib
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
import numpy as np
LB = 'LABS/'; HERE = f'{LB}/tune0211'; FE = f'{LB}/fe3host'; PX = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px'
PIN = {f'{FE}/host.py': 'bf259d46b0e55d201c82eeaa17cd0319', f'{FE}/fit_rules.py': '79cd66e53173ab8f40c92906220e17e7', f'{FE}/out/FIT_v2in.json': 'f11e56fdaa2d7323cea8c1e1ff9c776a'}
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def pins():
    for f, h in PIN.items(): md5f(f) == h or sys.exit(f'REFUSED: {f} md5 differs')
    sys.path.insert(0, FE); import host as H, fit_rules as FR; return H, FR
def windows(wj):
    R = json.load(open(wj)); bd = os.path.splitext(wj)[0] + '_blank'
    for w in R['windows']: md5f(f'{bd}/{w["name"]}.npy') == R['blank_md5'][w['name']] or sys.exit(f'REFUSED: blank mask of {w["name"]} differs')
    return R, bd
def read(R, bd, w, flip=False):
    import zarr
    z = zarr.open(f'{R["render"]}/T{w["turn"]}.zarr', mode='r')['0']; z.shape[0] == 23 or sys.exit('not 23 layers'); S = R['window']; r0, c0 = w['r0'], w['c0']
    b = np.load(f'{bd}/{w["name"]}.npy').astype(bool); V = np.asarray(z[3:20, r0:r0 + S, c0:c0 + S]); m = np.asarray(np.load(f'{PX}/T{w["turn"]}_mask.npy', mmap_mode='r')[r0:r0 + S, c0:c0 + S]).astype(bool)
    V.shape == (17, S, S) and m.shape == (S, S) == b.shape or sys.exit('window outside the turn'); V[:, b] = 0; P = m & ~b
    return (V[::-1].copy() if flip else V), P
def places_mean(vals, pl):
    u = sorted(set(pl)); return np.array([np.mean([v for v, p in zip(vals, pl) if p == q], 0) for q in u]), u
def checks(wj, out):
    os.path.exists(out) and sys.exit('REFUSED: output exists'); H, _ = pins(); R, bd = windows(wj); prof, pl = [], []
    for w in R['windows']:
        V, P = read(R, bd, w); prof.append(V[:, P].astype(np.float64).mean(1)); pl.append(w['place3d'])
    PP, u = places_mean(prof, pl); pooled = PP.mean(0); s = float(H.surface(pooled)); r = int(round(s)); hi = min(r + 8, 16)
    def D(x): return float(x[r - 4] - x[r + 2:hi + 1].mean())
    rng = np.random.default_rng(59); d = [D(PP[rng.integers(0, len(u), len(u))].mean(0)) for _ in range(4000)]; lo, up = np.percentile(d, [2.5, 97.5])
    y = pooled - pooled.min(); hm = y.max() / 2; ab = np.flatnonzero(y >= hm); a0, a1 = ab[0], ab[-1]
    lft = a0 - (y[a0] - hm) / (y[a0] - y[a0 - 1]) if a0 > 0 else float(a0); rgt = a1 + (y[a1] - hm) / (y[a1] - y[a1 + 1]) if a1 < 16 else float(a1); fwhm = float(rgt - lft)
    c2 = 'PASS' if 7.0 <= s <= 9.0 else 'FAIL'; c3 = 'NORMAL' if lo > 0 else 'REVERSED' if up < 0 else 'AMBIGUOUS'
    os.makedirs(f'{HERE}/private', exist_ok=True); os.chmod(f'{HERE}/private', 0o700); np.savez(f'{HERE}/private/CHECK_PROFILES.npz', place_profiles=PP, places=np.array(u))
    Rr = dict(code=md5f(os.path.abspath(__file__)), windows_file=md5f(wj), windows=len(R['windows']), places=len(u), C2=dict(surface=s, argmax=int(np.argmax(pooled)), fwhm_layers_above_min=fwhm, fwhm_note='half max of (pooled - its min), linear interpolation; the pack value is not on file', word=c2), places_2d=len(set(w['place'] for w in R['windows'])),
              C3=dict(r=r, offsets=[r - 4, [r + 2, hi]], D=D(pooled), ci95=[float(lo), float(up)], draws=4000, seed=59, word=c3), flip=(c3 == 'REVERSED'), window_px=R['window'],
              profiles_private=f'{HERE}/private/CHECK_PROFILES.npz', profiles_md5=md5f(f'{HERE}/private/CHECK_PROFILES.npz'))
    json.dump(Rr, open(out, 'w'), indent=1); print(json.dumps(Rr)); print(out, md5f(out))
def candidate_a(wj, cj, out):
    os.path.exists(out) and sys.exit('REFUSED: output exists'); H, FR = pins(); R, bd = windows(wj); C = json.load(open(cj))
    C['windows_file'] == md5f(wj) or sys.exit('REFUSED: checks were run on other windows'); C['C2']['word'] == 'PASS' and C['C3']['word'] in ('NORMAL', 'REVERSED') or sys.exit('REFUSED: checks do not allow A')
    flip = C['C3']['word'] == 'REVERSED'; Wv = {}
    for w in R['windows']:
        V, P = read(R, bd, w, flip); st = H.stats_window(V, P)
        if st is not None: Wv[w['name']] = dict(st, place=w['place3d'], row=w['row'], tag=w['tag'])
    pl = {}
    for n, v in Wv.items(): pl.setdefault(v['place'], []).append(v['HG'])
    hg = float(np.mean([np.mean(L) for L in pl.values()])); par = json.load(open(f'{FE}/out/FIT_v2in.json'))['params']; T = FR.predict(par, {'HG': hg, 'SC': float('nan')})['R2']
    Rr = dict(candidate='A (R2 INVGREY, FIT_v2in f11e56fd, host.py bf259d46 unchanged)', sealed='LIST_ec5: do not open before (240) words are filed ((242) 3)', targets=T, HG_0211=hg,
              windows_used=len(Wv), places=len(pl), window_px=R['window'], flip=flip, windows_file=md5f(wj), checks_file=md5f(cj), code=md5f(os.path.abspath(__file__)), pins=PIN,
              per_window=Wv, tag="rows 4, 5, 11-13 'released, not blind'; window size 448 px (pack 1024)")
    json.dump(Rr, open(out, 'w'), indent=1); os.chmod(out, 0o600); print(f'A written: {len(Wv)} windows, {len(pl)} places (values not printed)'); print(out, md5f(out))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('run at nice >= 15')
    m = sys.argv[1]
    if m == 'checks': checks(sys.argv[2], sys.argv[3])
    elif m == 'a': candidate_a(sys.argv[2], sys.argv[3], sys.argv[4])
    else: sys.exit(__doc__)
