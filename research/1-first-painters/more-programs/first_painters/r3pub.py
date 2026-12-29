"""R3 diagnosis (REPORT-ONLY, never a gate verdict). Why argus3 strokes on v02_rep synthetic strong ink on 0211 are wider / differently deep.
  pub   : r3.strokes() on PUBLIC D1 TRAIN windows, real strong ink (real SV + real argus3 maps, the painter lab/real_d1_maps) vs v02_rep synthetic
          strong ink (the painter lab/v02/r2/40aea598..._n16 <win>_S: sv, planted.npy, truth, argus3 maps). Domain D = <= 16 px (EDT) from the strong
          ink mask & > 8 px from any other ink & pap & 72-px inner margin & map finite. Map frame: unitscore (-8, -8) shift applied (option --noshift).
          r3 depth = l* - 11 (l* = sub-layer argmax of unit-minus-ring CT profile); public depth := l* - 13.5 = r3 depth - 2.5, sign flipped for
          windows whose air side is LOW (data-checked) so > 0 = toward air on every window.  + public surface h statistics per window.
  h0211 : 0211 fold-X crops (r3.FoldXSampler T20-22, factory.Sampler all fold-X turns), S = 384: mean profile, air side, h (shell_op anchored
          definition and an anchor-free variant).
  dryz  : DRY (not a result): re-plant v02_rep (public variant) on <= 4 public windows with surf_dst shifted by dz, CT-only depth of max on the
          FIXED argus3 components of the dz = 0 plant (map recomputed only if --argus).
Threads <= 6, CPU, nice 10. Writes only logs/r3pub_*.json."""
import sys, os, json, glob, zlib, argparse, hashlib
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '6')
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3, shell_op as SO
assert r3.SELF_MD5 == '5ff92ba369629ed2da0b3b2fbbb2e0a6'
cv2.setNumThreads(6)
D1ROOT = 'DISK/prizes_renders/READERWORK8/pod_out/a8-d1_salvage/out/d1data/D1'; REALM = 'DISK/prizes_renders/the painter lab/real_d1_maps'
SYN = 'DISK/prizes_renders/the painter lab/v02/r2/40aea59802ffd2c9a83d2d1ff083a2c0_n16'; LOG = 'LABS/first_painters/logs'
A8 = 'LABS/READERWORK/ds'
DEVSEGS = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE',
           'PLACE', 'PLACE', 'PLACE'}
SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
def check_seg(seg, name):
    assert seg not in r3.RES and seg not in DEVSEGS and SPL.get(seg) == 'TRAIN', f'REFUSED {seg} {name}'
    assert not any(x in name for x in ('0841', 'TEST', 'LIST_9f7', 'devdata')), name
def shift(p, dy, dx):   # = unitscore.shift: q[y, x] = p[y + dy, x + dx]
    q = np.full_like(p, np.nan); H, W = p.shape
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    q[yd, xd] = p[ys, xs]; return q
CUT_STRONG = 226.0; MARG = 72
def comps(t):
    ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    med = ndi.median(t.astype(np.float32), lab, index=np.arange(1, n + 1)) if n else np.zeros(0); return lab, np.asarray(med)
def strong_units(t):
    """unitscore units (ink components, closing 3, cut by the 192-px window grid); strong iff the unit's teacher median >= 226 (P5 cut)."""
    lab, _ = comps(t); ink = (t >= 128) & (lab > 0); H, W = t.shape; cell = (np.arange(H)[:, None] // 192) * 1000 + (np.arange(W)[None, :] // 192)
    unit = np.where(ink, lab.astype(np.int64) * 1000000 + cell, 0); ids, inv = np.unique(unit[ink], return_inverse=True)
    med = np.array([np.median(t[ink][inv == k]) for k in range(len(ids))]); keep = ids[med >= CUT_STRONG]
    return np.isin(unit, keep) & ink, keep
def h_free(p, sgn, contrast=6.0):
    """Anchor-free h: per column of the sigma-1 smoothed profile (air-high frame) papyrus peak = argmax over layers 1..L-3, air min = argmin above
    it, h = half-max crossing (largest z below the air min with p >= level). Original layer index; NaN if contrast < 6."""
    L = p.shape[0]; q = p if sgn > 0 else p[::-1]; z = np.arange(L)[:, None, None]
    zpk = 1 + np.argmax(q[1:L - 2], 0); big = np.where(z > zpk[None], q, np.inf); zmn = np.argmin(big, 0)
    pk = np.take_along_axis(q, zpk[None], 0)[0]; mn = np.take_along_axis(q, zmn[None], 0)[0]; lev = (pk + mn) / 2
    cond = (q >= lev[None]) & (z >= zpk[None]) & (z < zmn[None]); zc = (L - 1) - np.argmax(cond[::-1], 0)
    a = np.take_along_axis(q, zc[None], 0)[0]; b = np.take_along_axis(q, np.minimum(zc + 1, L - 1)[None], 0)[0]
    hh = zc + np.clip((a - lev) / np.maximum(a - b, 1e-6), 0, 1); ok = (pk - mn >= contrast) & (zmn > zpk)
    hh = np.where(ok, hh, np.nan); return (hh if sgn > 0 else (L - 1) - hh), ok
def prof_halfmax(m, sgn):
    """half-max rising edge (from the air side) of a 1-D mean profile; peak = argmax, min = argmin above it (air-high frame)."""
    L = len(m); q = m if sgn > 0 else m[::-1]; k = int(np.argmax(q[1:L - 2])) + 1; j = k + int(np.argmin(q[k:])); lev = (q[k] + q[j]) / 2
    z = max(i for i in range(k, j) if q[i] >= lev); h = z + (q[z] - lev) / max(q[z] - q[z + 1], 1e-6); return float(h if sgn > 0 else L - 1 - h), k if sgn > 0 else L - 1 - k
def hstats(sv, ok, s0):
    svf = sv.astype(np.float32); sgn, slope = SO.air_side(svf, ok, s0); p = SO.smooth3(svf, 1.0)
    ha, va = SO.surface_h(p, sgn, s0); hf, okf = h_free(p, sgn); m = svf[:, ok].mean(1); hm, kpk = prof_halfmax(m, sgn)
    q = lambda v: [float(x) for x in np.nanpercentile(v, [25, 50, 75])]
    return dict(sgn=int(sgn), slope=float(slope), h_anch=q(ha[ok]), h_free=q(hf[ok & okf]), h_free_valid=float(okf[ok].mean()), h_meanprof=hm, peak_meanprof=int(kpk),
                prof=np.round(m, 1).tolist())
def side_strokes(p, sv, pap, Sm, O, noshift):
    H, W = Sm.shape; inner = np.zeros((H, W), bool); inner[MARG:H - MARG, MARG:W - MARG] = True
    q = p.astype(np.float32) if noshift else shift(p.astype(np.float32), -8, -8)
    cov = np.isfinite(q) & inner & pap
    D = (ndi.distance_transform_edt(~Sm) <= r3.FOOT) & cov
    if not NOOTH: D &= ndi.distance_transform_edt(~O) > 8
    rows, cnt = r3.strokes(q, cov, sv, pap, D, 0, 0, 1.0)
    if rows:   # controls: ink width under each stroke component; share of the component's edge cut by D (argus blob continues outside D)
        B = cv2.GaussianBlur(np.nan_to_num(q, nan=0.0).astype(np.float32), (0, 0), 1.5); hi = B > r3.TAU; lab, _ = ndi.label(hi & D, structure=np.ones((3, 3), bool))
        e = ndi.distance_transform_edt(Sm); sk = r3.thin(Sm); outD = ndi.binary_dilation(hi & ~D)
        for x in rows:
            c = lab == x['comp']; k = sk & c; x['ink_w'] = float(2 * np.median(e[k])) if k.any() else float('nan')
            edge = c & ~ndi.binary_erosion(c); x['cut'] = float((edge & outD).sum() / max(edge.sum(), 1))
    return rows, cnt
NOOTH = False
def pub(a):
    global NOOTH; NOOTH = a.nooth
    W = sorted(d for d in glob.glob(f'{D1ROOT}/a8_*') if os.path.exists(f'{d}/win.json')); assert len(W) == 62
    if a.limit: W = W[:a.limit]
    out = dict(DIAGNOSTIC_NOT_A_VERDICT=True, r3_md5=r3.SELF_MD5, noshift=a.noshift, windows={}, real=[], syn=[])
    for wd in W:
        wn = os.path.basename(wd); j = json.load(open(f'{wd}/win.json')); check_seg(j['seg'], wd)
        sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy')
        near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap
        hs = hstats(sv, blank, 13.5); sgn = hs['sgn']
        Sm, sid = strong_units(t); O = (t >= 128) & ~Sm
        rr, cr = side_strokes(np.load(f'{REALM}/{wn}/p1_k+0.npy'), sv, pap, Sm, O, a.noshift)
        sd = f'{SYN}/{wn}_S'; js = json.load(open(f'{sd}/win.json')); assert js['src_win'] == wn
        svs = np.load(f'{sd}/sv.npy'); ts = np.load(f'{sd}/truth.npy'); pl = np.load(f'{sd}/planted.npy')
        ids = [i + 1 for i, u in enumerate(js['units']) if u['scored'] and u.get('stratum_truth_mask') == 'strong']
        Ss = np.isin(pl, ids) & (ts >= 128); Os = (t >= 128) | ((ts >= 128) & ~Ss)
        rs, cs = side_strokes(np.load(f'{sd}/p1_k+0.npy'), svs, pap, Ss, Os, a.noshift)
        for side, rows in (('real', rr), ('syn', rs)):
            for x in rows:
                ls = x['depth'] + r3.SURF; out[side].append(dict(win=wn, seg=j['seg'], amp=x['amp'], width=x['width'], ls=ls, depth=sgn * (ls - 13.5), npx=x['npx'], prof=x['prof'], ink_w=x['ink_w'], cut=x['cut']))
        out['windows'][wn] = dict(seg=j['seg'], h=hs, n_strong_real=int(len(sid)), n_strong_syn=len(ids), cnt_real=cr, cnt_syn=cs, n_real=len(rr), n_syn=len(rs))
        print(wn, 'sgn', sgn, 'h_anch', np.round(hs['h_anch'], 2), 'h_free', np.round(hs['h_free'], 2), 'hm %.2f' % hs['h_meanprof'], '| strokes real', len(rr), 'syn', len(rs), flush=True)
    json.dump(out, open(f'{LOG}/r3pub_pub{"_noshift" if a.noshift else ""}{"_nooth" if a.nooth else ""}.json', 'w'), default=float)
def h0211(a):
    import factory
    R = dict(DIAGNOSTIC_NOT_A_VERDICT=True, S=384, sets={})
    for name, smp in (('T20_22', r3.FoldXSampler(20261216)), ('allfoldX', factory.Sampler(384, 20261217))):
        rows = []
        for i in range(a.n):
            d = smp.draw(); T, y0, x0, bg = d[:4]; ok = np.ones(bg.shape[1:], bool); ok[:8] = ok[-8:] = False; ok[:, :8] = ok[:, -8:] = False
            hs = hstats(bg, ok, 11.0); hs.update(turn=T, y0=y0, x0=x0, pitch=d[4]); rows.append(hs)
            print(name, T, y0, x0, hs['sgn'], np.round(hs['h_anch'], 2), np.round(hs['h_free'], 2), '%.2f' % hs['h_meanprof'], flush=True)
        R['sets'][name] = rows
    json.dump(R, open(f'{LOG}/r3pub_h0211.json', 'w'), default=float)
def dryz(a):
    """DRY: not a result. Re-plant v02_rep public variant with surf_dst = 13.5 + dz on <= 4 windows, same seed / rng as r2 build."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('gen_dry', f'{HERE}/gen.py'); gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    man = json.load(open(f'{SYN}/MANIFEST.json')); cfg0 = man['public_variant']; sig = json.load(open(cfg0['sig'])) if os.path.exists(cfg0['sig']) else None
    W = sorted(d for d in glob.glob(f'{D1ROOT}/a8_*') if os.path.exists(f'{d}/win.json'))
    W = [w for w in W if os.path.basename(w) in a.wins.split(',')][:4]; assert len(W) <= 4
    if a.argus: import a3k0; a3k0.check_verbatim(); a3k0.load('cpu', 6)
    res = dict(DRY='DRY: not a result', dz={})
    for dz in [float(x) for x in a.dz.split(',')]:
        rows = []
        for wd in W:
            wn = os.path.basename(wd); j = json.load(open(f'{wd}/win.json')); check_seg(j['seg'], wd)
            sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy'); H, Wd = t.shape
            inner = np.zeros((H, Wd), bool); inner[MARG:H - MARG, MARG:Wd - MARG] = True
            allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap & inner
            bank = gen.Bank(cfg0['bank'], exclude=r3.RES | DEVSEGS | {j['seg']}); rs = np.random.default_rng(zlib.crc32(f"R2|{cfg0['seed']}|{wn}".encode()))
            cfg = dict(cfg0, surf_dst=13.5 + dz); o, tg, units, masks = gen.plant(sv, allow, bank, cfg, rs, sig, n=man['n_per_window'])
            sd = f'{SYN}/{wn}_S'
            if dz == 0: assert np.array_equal(o, np.load(f'{sd}/sv.npy')), 'dz=0 replant != r2 build'
            p = a3k0.predict(o[6:23].astype(np.float32)) if a.argus else np.load(f'{sd}/p1_k+0.npy').astype(np.float32)
            Ss = np.zeros((H, Wd), bool)
            for u, m in zip(units, masks):
                if u['strength'] == 'strong': Ss |= m
            Os = (t >= 128) | (np.any(masks, 0) & ~Ss) if masks else (t >= 128)
            rr, _ = side_strokes(p, o, pap, Ss, Os, False)
            rows += [dict(win=wn, ls=x['depth'] + r3.SURF, width=x['width'], amp=x['amp']) for x in rr]
        res['dz'][str(dz)] = rows; d = np.array([r['ls'] for r in rows])
        print('DRY dz', dz, 'n', len(rows), 'median l* (not a result)', np.round(np.median(d), 2) if len(d) else None, flush=True)
    json.dump(res, open(f'{LOG}/r3pub_dryz{"_argus" if a.argus else ""}.json', 'w'), default=float)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--noshift', action='store_true')
    ap.add_argument('--n', type=int, default=60); ap.add_argument('--dz', default='0,-1,-2,1'); ap.add_argument('--wins', default=''); ap.add_argument('--argus', action='store_true'); ap.add_argument('--nooth', action='store_true')
    a = ap.parse_args(); {'pub': pub, 'h0211': h0211, 'dryz': dryz}[a.cmd](a)
