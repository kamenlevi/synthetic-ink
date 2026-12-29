"""
  time  CELL DIALS OUT   (g): one build; blocks of 50 batches alternating U (dials off) / D (the dials) over k 0..199 each; sec per batch, ratio D / U (PF0_DIVERSE_A1 3's rule)
  audit CELL DIALS OUT   (f): CROP_AUDIT_PUBF's rule as audit_fu5 99d19e8e applies it, on the D stream, k 0..199: every pair (ea | eb) & bad == 0 and & miss == 0, host a kit window
                         (bad = cg5.dil((T >= 64) | ~pap, 8) on the WHOLE host window, cut at the pair's OWN tile (dv logs ty, tx: the spot may have moved)); real / blank slots equal U's
                         (dials off) for k 0..2; batch shape = the level's; pairs per batch = the level's.
  prov  CELL DIALS OUT   (e): every item whose outline the D painter can draw (SP weight > 0, or the faint bin when SP is off): donor window (cgen5 fold-0 train pack), sample, component; PASS = samples
                         in {PHerc0139, PHerc0814}, no Paris4 window. Also every item actually drawn in k 0..199.
CELL in dv_run.CELLS (DVA1, DVA4: side A; DVB4: side B)."""
import os, sys, json, time, argparse, hashlib, resource
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('PROXY_GB', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
import numpy as np, cv2
import dv_measure as DM
DR, dv = DM.DR, DM.dv; R2, X15 = DR.R2, DR.X15
def build(cell, dials):
    Z = DR.CELLS[cell]; S = DM.SIDES[Z['side']]; a = argparse.Namespace(**DM.COM, kit=S['kit'], hosts=S['hosts'], cfile=S['cfile'])
    cg5, px, a2, run = DR.A.frozen(); DR.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split)); D, dmd5 = DR.load_dials(dials, False, Z['side'])
    cap = {}; orig = R2.mbuild.paint_source
    def ps(*q): cap['DP'], cap['ink'] = q[2], q[6]; return orig(*q)
    R2.mbuild.paint_source = ps; t = time.time(); z, F, info = DR.build(a, px, a2, '0B', DM.SEED, sp, cell, dict(dv.OFF)); R2.mbuild.paint_source = orig
    print(f'build {cell} {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True); return z, D, dmd5, cap['DP'], cap['ink'], px, a
def setd(z, px, D): return dv.install(z.paint, z.paint.ink_, px, X15, D)
def timing(cell, dials, out):
    z, D, dmd5, DP, ink, px, a = build(cell, dials); T = dict(U=[], D=[])
    for blk in range(4):
        for arm in ('U', 'D'):
            setd(z, px, dict(dv.OFF) if arm == 'U' else D)
            for k in range(50 * blk, 50 * blk + 50): t = time.perf_counter(); z.at(k); T[arm].append(time.perf_counter() - t)
        print(f'block {blk}: U {np.mean(T["U"]):.3f} s/batch, D {np.mean(T["D"]):.3f}', flush=True)
    u, d = float(np.mean(T['U'])), float(np.mean(T['D'])); return dict(cell=cell, dials_file=dmd5, k=200, sec_U=u, sec_D=d, ratio=d / u, med_U=float(np.median(T['U'])), med_D=float(np.median(T['D'])), per_batch_U=T['U'], per_batch_D=T['D'])
def audit(cell, dials, out):
    import items3; cg5 = items3.cg5; z, D, dmd5, DP, ink, px, a = build(cell, dials); Z = DR.CELLS[cell]; KW = set(DP.names); lvl = Z['level']; npair = 2 if lvl == 1 else 8; nreal = 12 if lvl == 1 else 16
    setd(z, px, dict(dv.OFF)); U3 = [z.at(k) for k in range(3)]; setd(z, px, D)
    st = json.load(open(f'{a.kit}/STORES.json'))['stores']; MISS = np.load(f'{a.kit}/miss_0.npy', mmap_mode='r'); BAD, MS = {}, {}
    def bad(w):
        if w not in BAD: BAD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8); MS[w] = np.unpackbits(MISS[int(st[w][1])], axis=-1).astype(bool)
        return BAD[w], MS[w]
    V = dict(pairs=0, labelled_px=0, bad_px=0, miss_px=0, foreign_host=0, moved_spot=0); shapes = set(); same = True; X15.LOG = []
    for k in range(200):
        Xb, Yb = z.at(k); shapes.add(tuple(Xb.shape))
        if k < 3: same &= bool(np.array_equal(Xb[:nreal], U3[k][0][:nreal]) and np.array_equal(Yb[:nreal], U3[k][1][:nreal]))
        len(X15.LOG) == npair or sys.exit(f'batch {k}: {len(X15.LOG)} pairs logged')
        for e in X15.LOG:
            w, (ty, tx) = e['w'], e['tyx']; B, Ms = bad(w); h = (slice(ty, ty + 160), slice(tx, tx + 160)); q = np.asarray(e['ea']) | np.asarray(e['eb'])
            V['pairs'] += 1; V['labelled_px'] += int(q.sum()); V['bad_px'] += int((q & B[h]).sum()); V['miss_px'] += int((q & Ms[h]).sum()); V['foreign_host'] += int(w not in KW)
            V['moved_spot'] += int((ty, tx) != (int(ink.I[e['i']][7]), int(ink.I[e['i']][8])) or w != ink.w[e['i']])
        X15.LOG = []
    X15.LOG = None; want = (12 + 2 * npair) if lvl == 1 else 32
    ok = same and all(sh[0] == want for sh in shapes) and V['bad_px'] == V['miss_px'] == V['foreign_host'] == 0 and V['pairs'] == npair * 200
    return dict(result='PASS' if ok else 'FAIL', cell=cell, dials_file=dmd5, k=200, real_blank_slots_equal_U_k012=same, batch_shapes=sorted(shapes), pairs=V, rule='CROP_AUDIT_PUBF 5a9ccfa7 as audit_fu5 99d19e8e, at the pair\'s own tile')
def prov(cell, dials, out):
    import items3; z, D, dmd5, DP, ink, px, a = build(cell, dials); info = setd(z, px, D); I = np.asarray(ink.I); P = items3.cg5.Pack(a.pack, 0, 'train'); n = len(I)
    if D['SP']: ok = dv.usable(np.asarray(ink.lab), info['MIN']); cum, _ = dv.pool_weights(np.asarray(ink.lab), ok, D['SP']); pw = np.diff(np.concatenate([[0], cum])); can = np.flatnonzero(pw > 0)
    else: can = np.flatnonzero(I[:, 0] == 0)
    X15.LOG = []; drawn = set()
    for k in range(200):
        z.at(k); [drawn.update((e['dv']['ia'], e['dv']['jb'])) for e in X15.LOG]; X15.LOG = []
    X15.LOG = None
    rows = [dict(item=int(i), donor_window=P.names[int(I[i, 3])] if int(I[i, 3]) < len(P.names) else None, sample=str(ink.sc[i]), comp=int(I[i, 2]), bin=int(I[i, 0])) for i in can]
    samples = sorted({r['sample'] for r in rows}); wins = sorted({r['donor_window'] for r in rows}); paris = [w for w in wins if w is None or 'paris' in str(w).lower() or 'P4' in str(w)]
    ok = set(samples) <= {'PHerc0139', 'PHerc0814'} and not paris and set(drawn) <= set(int(i) for i in can)
    return dict(result='PASS' if ok else 'FAIL', cell=cell, dials_file=dmd5, pack=a.pack, fold=0, part='train', items_drawable=len(can), items_drawn_k200=len(drawn), samples=samples, donor_windows=wins, paris_like=paris, rows=rows)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['time', 'audit', 'prov']); p.add_argument('cell', choices=list(DR.CELLS)); p.add_argument('dials'); p.add_argument('out'); a = p.parse_args()
    os.path.exists(a.out) and sys.exit(f'{a.out} exists'); t = time.time(); R = dict(time=timing, audit=audit, prov=prov)[a.cmd](a.cell, a.dials, a.out)
    R.update(code=dict(dv_check=md5f(os.path.abspath(__file__))) | DR.code(), sec=round(time.time() - t), when=time.strftime('%F %T'))
    json.dump(R, open(a.out, 'w'), indent=1, default=str); print(R.get('result', ''), {k: v for k, v in R.items() if k not in ('rows', 'per_batch_U', 'per_batch_D', 'code')}, a.out, md5f(a.out), flush=True)
