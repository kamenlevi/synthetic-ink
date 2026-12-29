"""
TWO INPUT PATHS for the same 0211 window, no paint:
  RUNNER  = bigchunk0211_v2 eePLACE_Acd9 / firstlook.load_window: V = 0 off the CLEARED px; st = px.norm_stats over the cleared px.
  TRAINER = the shipped kit's own arrays (kit_0211_297W2F/q0211: V = 0 off the T0 px, pack0211_v7 l.161-162); st = px.norm_stats over the kit's papyrus px (= T0), as pool_q0211 (train3p0211fu5_W2M4). Crop = (V - st0) / st1.
WINDOWS: the 8 hosts (finite trainer st). Other kit windows have no trainer path (NaN st, refused by the trainer); listed, not run.
PRINTS (1) per window: T0 / cleared px, T0 px outside cleared, raw voxels that differ on T0 px (layers and alignment), st of both paths, the normalised value of a zeroed px.
       (2) 40 tiles of px.TR drawn from the 8 windows (rng 303; each holds >= 200 T0 px): largest and mean |x_trainer - x_runner| on T0 px and on the other px.
       (3) SHARE >= .5 ON THE T0 PX (the only px the trainer path keeps), STEP2 and FU5, over zeroing (cleared | T0) x stats (cleared | T0): RUNNER = cleared + cleared, TRAINER = T0 + T0; the two mixed cells say which half matters.
       (4) beside: share on ALL cleared px of the 8 windows, zeroing cleared, stats cleared | T0.
READING, by (303) 2, fixed here before any number: INPUT DIFFERS if any tile's largest |difference| > 1e-6. CORRECTED SHARE = STEP2, trainer path, pooled T0 px of the 8 windows. FU5's LEVEL = FU5, runner path, SAME px.
  differs and corrected <= FU5's level -> READ-PIPELINE CAUSE; otherwise -> NOT A1 (A2 decides). Limit, stated: T0 is about 6 % of the cleared px, so A1 cannot correct the other 94 %.
"""
import sys, os, json, time, numpy as np; N = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, N)
import bigchunk0211_v2 as BC
FL, RF = BC.FL, BC.RF; KIT = f'{FL.D}/kit_0211_297W2F'; HOST = [f'Q0211_{h}' for h in ('W00', 'W01', 'W19', 'W20', 'W21', 'W24', 'W25', 'W27')]; WS = 448
def die(m): sys.exit(f'REFUSED: {m}')
def nst(px, V, M):
    """px.norm_stats itself on (V, mask); a fresh cache, so nothing is carried between paths"""
    return px.norm_stats(type('D', (), dict(V=staticmethod(lambda n: V), P=staticmethod(lambda n: M))), ['w'], {})[0]
def norm(V, st): return (V.astype(np.float32) - st[0]) / st[1]
def tile_diff(xa, xb, T0, y, x, n):
    d = np.abs(xa[:, y:y + n, x:x + n] - xb[:, y:y + n, x:x + n]); m = T0[y:y + n, x:x + n]; return float(d[:, m].max()), float(d[:, m].mean()), float(d[:, ~m].max()) if (~m).any() else 0., float(d[:, ~m].mean()) if (~m).any() else 0.
def word(differs, corr, fu5): return 'READ-PIPELINE CAUSE' if differs and corr <= fu5 else 'NOT A1: A2 decides'
def selftest():
    px = RF._env()['px']; r = np.random.default_rng(1); V = r.integers(60, 200, (17, WS, WS)).astype(np.uint8); C = np.zeros((WS, WS), bool); C[40:400, 40:400] = True; T = np.zeros_like(C); T[100:220, 100:220] = True; V[:, T] = V[:, T] // 2 + 20
    Vc, Vt = V.copy(), V.copy(); Vc[:, ~C] = 0; Vt[:, ~T] = 0; sc, st = nst(px, Vc, C), nst(px, Vt, T); same = tile_diff(norm(Vc, sc), norm(Vc, sc), T, 90, 90, 128); df = tile_diff(norm(Vc, sc), norm(Vt, st), T, 90, 90, 128)
    q = V[:, ::8, ::8][:, T[::8, ::8]]; ok = [same == (0., 0., 0., 0.), df[0] > 0 and df[2] > 0, abs(float(np.percentile(q, 50)) - float(st[0])) < 1e-4, sc[0] != st[0], word(True, .2, .3) == 'READ-PIPELINE CAUSE', word(True, .3, .3) == 'READ-PIPELINE CAUSE', word(True, .4, .3) != 'READ-PIPELINE CAUSE', word(False, .1, .3) != 'READ-PIPELINE CAUSE']
    print('SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
def run(out, wspec):
    import torch; os.path.exists(out) and die(f'{out} exists'); BC.md5f(BC.__file__) == 'eePLACE_Acd9197347e50e1fd3d36f87132c' or die('runner changed'); t0 = time.time(); FL.pins(); wts = BC.register_new('STEP2', wspec); torch.set_num_threads(4)
    BC.md5f(f'{KIT}/MANIFEST.json').startswith('9720ffd9') or die('not the shipped kit'); S = json.load(open(f'{KIT}/q0211/STORES.json')); W = [w['id'] if 'id' in w else w['win'] for w in json.load(open(f'{KIT}/q0211/MANIFEST_V5.json'))['windows']]
    man = json.load(open(f'{KIT}/MANIFEST.json')); [BC.md5f(f'{KIT}/q0211/{f}') == man[f'q0211/{f}'] or die(f'kit {f} md5') for f in ('sv_0.npy', 't_0.npy', 'pap_0.npy', 'MANIFEST_V5.json')]
    sv, tt, pp = (np.load(f'{KIT}/q0211/{k}_0.npy', mmap_mode='r', allow_pickle=False) for k in ('sv', 't', 'pap')); import locate0211 as L; MK, WC = L.K.lab(); px = RF._env()['px']; f = {n: RF.reader(n, device='cpu') for n in ('STEP2', 'FU5')}
    cl = np.load(f'{FL.D}/CLEARED_0211.npz', allow_pickle=False); cleared = {k: cl[k] for k in cl.files if k != 'meta'}; P = FL.positions(); Js, D, rows = {}, {}, {}; cells = [('cleared', 'cleared'), ('cleared', 'T0'), ('T0', 'cleared'), ('T0', 'T0')]
    n = px.TR; acc = {(r,) + c: 0 for r in f for c in cells}; al = {(r, s): 0 for r in f for s in ('cleared', 'T0')}; nT = nC = 0
    for nm in HOST:
        w = P[nm]; j = W.index(nm)
        if w['cut'] not in Js: Js[w['cut']] = json.load(open(f"{w['cut']}/WINDOWS.json")); Js[('cache', w['cut'])] = {}
        Vr, C, _ = FL.load_window(nm, w, cleared, MK, WC, Js[('cache', w['cut'])], Js[w['cut']]); K = np.asarray(sv[j]); Pk = np.unpackbits(np.asarray(pp[j]), axis=-1).astype(bool)
        (K[:, WS:].any() or K[:, :, WS:].any() or Pk[WS:].any() or Pk[:, WS:].any()) and die(f'{nm}: kit data outside the 448 window'); Tk = Pk[:WS, :WS]; K0 = K[:, :WS, :WS]; (np.asarray(tt[j])[:WS, :WS][Tk] == 0).all() or die(f'{nm}: P is not T0')
        s = {'cleared': nst(px, Vr, C), 'T0': nst(px, K, Pk)}; np.isfinite(s['T0']).all() or die(f'{nm}: no trainer stats'); Vm = {'cleared': Vr, 'T0': K0}; raw = int((Vr[:, Tk] != K0[:, Tk]).sum()); nT += int(Tk.sum()); nC += int(C.sum())
        rows[nm] = dict(T0_px=int(Tk.sum()), cleared_px=int(C.sum()), T0_outside_cleared=int((Tk & ~C).sum()), raw_voxels_differ_on_T0=raw, st_runner=[float(q) for q in s['cleared']], st_trainer=[float(q) for q in s['T0']], zero_px_runner=float(-s['cleared'][0] / s['cleared'][1]), zero_px_trainer=float(-s['T0'][0] / s['T0'][1]), share={})
        D[nm] = (norm(Vr, s['cleared']), norm(K0, s['T0']), Tk)
        for r in f:
            for z, q in cells:
                y = np.asarray(f[r](Vm[z], s[q])); y.shape == C.shape or die('shape'); h = int((y[Tk] >= .5).sum()); acc[(r, z, q)] += h; rows[nm]['share'][f'{r} zero:{z} stats:{q}'] = h / int(Tk.sum())
                if z == 'cleared': al[(r, q)] += int((y[C] >= .5).sum())
        print('WINDOW', nm, {k: v for k, v in rows[nm].items() if k != 'share'}, f'{time.time() - t0:.0f} s', flush=True)
    r = np.random.default_rng(303); T = []
    while len(T) < 40:
        nm = HOST[int(r.integers(8))]; y, x = (int(q) for q in r.integers(0, WS - n + 1, 2)); xr, xt, Tk = D[nm]
        if Tk[y:y + n, x:x + n].sum() >= 200: T.append((nm, y, x) + tile_diff(xr, xt, Tk, y, x, n))
    mx = max(max(t[3], t[5]) for t in T); differs = mx > 1e-6; sh = {' '.join((a, f'zero:{b}', f'stats:{c}')): v / nT for (a, b, c), v in acc.items()}; corr, lev = sh['STEP2 zero:T0 stats:T0'], sh['FU5 zero:cleared stats:cleared']
    print(f'\n(2) 40 tiles of {n} px: largest |x_trainer - x_runner| on T0 px {max(t[3] for t in T):.4f} (mean of tile means {np.mean([t[4] for t in T]):.4f}); on the other px {max(t[5] for t in T):.4f} (mean {np.mean([t[6] for t in T]):.4f}); in units of the normalised input')
    print(f'\n(3) SHARE >= .5 on the {nT} T0 px of the 8 host windows (RUNNER = zero:cleared stats:cleared; TRAINER = zero:T0 stats:T0)'); [print(f'  {k:38s} {v:.4f}') for k, v in sh.items()]
    print(f'\n(4) beside, all {nC} cleared px of the 8 windows, zeroing cleared'); al = {f'{a} stats:{b}': v / nC for (a, b), v in al.items()}; [print(f'  {k:38s} {v:.4f}') for k, v in al.items()]
    wd = word(differs, corr, lev); print(f'\nA1: INPUT {"DIFFERS" if differs else "IDENTICAL"} (largest {mx:.4f}); corrected share STEP2 {corr:.4f} vs FU5 level {lev:.4f} -> {wd}')
    json.dump(dict(filed='(303) 1614a66c 2 A1', code=BC.md5f(os.path.abspath(__file__)), runner=BC.md5f(BC.__file__), weights=wts, windows=rows, tiles=T, tile_px=n, share_T0=sh, share_cleared=al, n_T0=nT, n_cleared=nC, differs=bool(differs), corrected=corr, fu5_level=lev, word=wd, not_run=[q for q in W if q not in HOST]), open(out, 'w'), indent=1); print('JSON', out, BC.md5f(out))
if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']: sys.exit(0 if selftest() else 1)
    len(sys.argv) == 4 and sys.argv[1] == 'run' or die('usage'); run(*sys.argv[2:])
