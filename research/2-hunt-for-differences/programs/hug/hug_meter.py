"""lab hug (B): the simple realism meter with hugging arms (PF0_HUG.md section 2). A thin wrapper: realism.py a5c7625d and meter_mr.py 3d9e3e0c imported UNCHANGED (feats, canv, lines, boot,
letter_mr); the arms are surface.py 74212e2e's Plants.edits (the same edits as hug.py's readers) painted on each letter's NEAR 1 (realism's NEAR 1: the first NEAR not cut at margin 48).
TR2 (i)'s letters ONLY: realism.gather's TR2i rule replicated for TR2 (i) alone (TRATIO, inside B, is never loaded); RE_RUN / MRM_RUN rows sliced to set == 'TR2i' on load.
Bridges (exact, else STOP): letters / places equal RE_RUN's TR2i rows in order; NEAR 1 recomputed vs F_N1; gate (b)'s MR (meter_mr.letter_mr, R_W' on TR2 (i)) vs F_MR.
The reading ((168)(c)): CROSS-FITTED BY G-HALVES: realism's rule (fit, no intercept, scaled) is fitted on P1's rows and scores P2's, and the reverse; held-out correctness per letter;
places resampled (realism.boot), 99 %. The gate (NO PAINT above FLOOR NEAR and FLOOR RING) per half; METER BLIND unless it passes in both. Words (realism.aword / pword) on the pooled
cross-fitted correctness: each arm (HUG1s deciding; HUG1, FLATS, MR2, FLAT1, HUGW1, MR beside); pairs HUG1s - MR2, HUG1s - FLAT1; beside HUG1s - FLATS, HUGW1 - FLAT1, HUG1s - HUG1.
Profiles (no word): F[x] - F[N1] per feature (MEAN / FINE / MIDDLE, s-3..s+4) for REAL and each arm, places resampled, 99 %.
Commands: pre (paint, bridges; no accuracy) | run (the one reading). CPU: nice 17, 4 threads."""
import argparse, json, os, sys, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE)
sys.path[:0] = [HERE, f'{LB}/mr', f'{LB}/surface', f'{LB}/mr2', f'{LB}/plant3', f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/tplant', f'{LB}/efree']
import meter_mr as MM
import surface as SU, tr2 as T2, hug as HG
RM, E, np, cg5, YC = MM.RM, MM.E, MM.np, MM.cg5, MM.YC; TR = RM.TR
OUT = f'{HERE}/meter_out'; CHECKED = f'{HERE}/CHECKED_EXT2_HUG.txt'
PINS = {MM.__file__: '3d9e3e0c6ae7b782ff3349f9ad8920f4', RM.__file__: 'a5c7625deb2b3ed21ae3a96172a36cc2', SU.__file__: '74212e2e51cbc7dbca19f6d3c9b78bc0', T2.__file__: '560c8351fdc9f525d8402448fa4b5a01',
        MM.RE_RUN: '83f95106e426fae04df6b23f446df6ef', f'{LB}/mr/meter_out/MRM_RUN.npz': 'b94027339f394c53a72d0c6fff24782f', SU.GH: SU.GH_MD5, f'{HERE}/PF0_HUG.md': '3599f1e8af12a317c4cca57ff72fe9de', HG.__file__: 'caa16e39180fe5ae7fb958c5008969ed'}
ARMS = ('HUG1s', 'HUG1', 'FLATS', 'MR2', 'FLAT1', 'HUGW1')
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    for f, m in PINS.items(): E.md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}')
def tr2i_letters(P):
    """realism.gather's rule, TR2 (i) only (no TRATIO letter is loaded)"""
    z2, K2 = T2.load_letters('i', T2.LET_MD5['i']); T2.no_h1([P.names[int(w)] for w in set(z2['w'].tolist())]); L = []
    for q in range(len(K2)):
        w = int(z2['w'][q]); H = P.sv[w].shape[1]; k = K2[q]; s = float(z2['surf'][q]); r = int(round(s)); own = tuple(int(v) for v in z2['own'][q])
        if r + RM.OFFS[0] < 0 or r + RM.OFFS[-1] > 16 or TR.regions(k, own, H, RM.M)[2] or TR.masks(k, RM.M)['CORE'].sum() < RM.MINPX: continue
        near = [tuple(int(v) for v in p) for p in z2['near'][q] if p[0] >= 0 and not TR.regions(k, tuple(int(v) for v in p), H, RM.M)[2]]
        if near: L.append(dict(idx=q, w=w, k=k, s=s, own=own, near=near, place=str(z2['place'][q]), scroll=str(z2['scroll'][q])))
    return L
def build():
    P = cg5.Pack(E.PACK, 0, 'train'); L = tr2i_letters(P); n = len(L); Z = np.load(MM.RE_RUN); rows = Z['set'] == 'TR2i'; Zm = np.load(f'{LB}/mr/meter_out/MRM_RUN.npz')
    same = n == int(rows.sum()) and np.array_equal(np.array([l['idx'] for l in L]), Z['idx'][rows]) and np.array_equal(np.array([l['place'] for l in L]), Z['place'][rows])
    print(f'hug_meter.py {E.md5f(os.path.abspath(__file__))}: {n} TR2 (i) letters; same letters and places as RE_RUN\'s TR2i rows, in order: {same}', flush=True); same or stop('other letters')
    F = {k[2:]: Z[k][rows] for k in Z.files if k.startswith('F_')}; CL = {k[3:]: Z[k][rows] for k in Z.files if k.startswith('CL_')}; F['MR'] = Zm['F_MR'][rows]; CL['MR'] = Zm['CL_MR'][rows]
    plants = SU.Plants(); FN1, FMR = np.full((n, 3 * RM.NZ), np.nan), np.full((n, 3 * RM.NZ), np.nan); FA = {a: np.full((n, 3 * RM.NZ), np.nan) for a in ARMS}; CA = {a: np.full(n, np.nan) for a in ARMS}; refused = 0; t0 = time.time()
    for w in sorted(set(l['w'] for l in L)):
        V = P.sv[w]
        for i in [i for i, l in enumerate(L) if l['w'] == w]:
            l = L[i]; p = l['near'][0]; FN1[i], FMR[i], _, _ = MM.letter_mr(V, l['k'], l['s'], p, 'TR2i'); ev = HG.all_edits(plants, V, p, l['k'], l['s'])
            if ev is None: refused += 1; continue
            X1, RG1, cut1, (y0, y1, x0, x1) = RM.canv(V, l['k'], p); C = RG1['CORE']; zz = int(round(l['s'])) + RM.OFFS
            for a in ARMS:
                wy, wx, val = ev[a]; m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); m.all() or stop('an edit leaves the meter canvas'); Y = X1.copy(); Y[:, wy - y0, wx - x0] = val
                FA[a][i] = RM.feats(Y, C, zz); ed = Y != X1; CA[a][i] = float(((Y == 0) | (Y == 255))[ed].mean()) if ed.any() else 0.
    d1 = float(np.nanmax(np.abs(FN1 - F['N1']))); f1 = np.array_equal(np.isfinite(FN1), np.isfinite(F['N1'])); d2 = float(np.nanmax(np.abs(FMR - F['MR']))); f2 = np.array_equal(np.isfinite(FMR), np.isfinite(F['MR']))
    print(f'BRIDGES (TR2i rows): NEAR 1 vs RE_RUN F_N1 largest |d| {d1:.2e} (pattern {f1}); gate (b)\'s MR (R_W\') vs MRM_RUN F_MR {d2:.2e} (pattern {f2}) (must be 0 / True); Plants refused {refused}; {time.time() - t0:.0f} s', flush=True)
    (d1 == 0 and f1 and d2 == 0 and f2) or stop('bridge failed')
    for a in ARMS: F[a] = FA[a]; CL[a] = CA[a]
    return L, F, CL
def profiles(F, place, out=print):
    out('  PROFILES (no word; F[x] - F[N1], mean over letters, places resampled, 99 %; MEAN = log mean CT, FINE / MIDDLE = log rms; layers s-3..s+4):')
    for g in range(3):
        for x in ('REAL',) + ARMS + ('MR',):
            d = F[x] - F['N1']; es = [RM.boot(d[:, g * RM.NZ + j], place, RM.PC99) for j in range(RM.NZ)]
            out(f'    {RM.GROUPS[g]:6s} {x:6s}: ' + ' '.join(f's{o:+d} {e[0]:+.3f}[{e[1]:+.3f},{e[2]:+.3f}]' for o, e in zip(RM.OFFS, es)))
def xfit(D, half, ok):
    """realism.heldout's rule with the G-halves as the two folds: fit on one half's rows, score the other's -> correctness (1 / .5 tie / 0), nan off ok"""
    c = np.full(len(D), np.nan)
    for h in ('P1', 'P2'):
        te = ok & (half == h); tr = ok & (half != h); sc = np.sqrt((D[tr] ** 2).mean(0)); sc[sc == 0] = 1; w = RM.fit(D[tr] / sc); mm = (D[te] / sc) @ w; c[te] = (mm > 0) + .5 * (mm == 0)
    return c
def xlines(F, place, half, CL, out=print):
    nan = np.full_like(F['N1'], np.nan); D = {'NO PAINT': F['REAL'] - F['N1'], 'FLOOR NEAR': F.get('N23', nan) - F['N1'], 'FLOOR RING': F.get('RING_OWN', nan) - F.get('RING_N1', nan)}
    names = ARMS + ('MR',); D.update({a: F['REAL'] - F[a] for a in names}); fin = {k: np.isfinite(v).all(1) for k, v in D.items()}; base = fin['NO PAINT'].copy()
    for a in names: base &= fin[a]
    sub = {k: (base & fin[k]) for k in D}; c = {k: xfit(D[k], half, sub[k]) for k in D}; bt = lambda v, s_: RM.boot(v[s_], place[s_], RM.PC99)
    out(f'lab hug (B) METER, CROSS-FITTED BY G-HALVES ((168)(c)): {int(base.sum())} letters in the base set ({len(set(place[base]))} places; P1 {int((base & (half == "P1")).sum())}, P2 {int((base & (half == "P2")).sum())}); '
        f'floors NEAR on {int(sub["FLOOR NEAR"].sum())}, RING on {int(sub["FLOOR RING"].sum())}')
    for k in D: out(f'  ACCURACY (cross-fitted, 99 %): {k:10s} pooled {RM.fe(bt(c[k], sub[k]))}; P1 {RM.fe(bt(c[k], sub[k] & (half == "P1")))}; P2 {RM.fe(bt(c[k], sub[k] & (half == "P2")))}')
    gate = True
    for h in ('P1', 'P2'):
        for fl in ('FLOOR NEAR', 'FLOOR RING'):
            s_ = sub[fl] & (half == h); e = bt(c['NO PAINT'] - c[fl], s_) if s_.any() else (np.nan,) * 5; ok = bool(e[1] > 0); gate &= ok
            out(f'  GATE {h}: NO PAINT - {fl} (paired, 99 %): {RM.fe(e)} -> ' + ('above' if ok else 'NOT above'))
    out('  POSITIVE CONTROL ' + ('PASSES in both halves: words follow' if gate else 'FAILS: METER BLIND, no words; every line below is printed only'))
    for a in names:
        e = bt(c[a] - c['NO PAINT'], base); wd = (RM.aword(e) if gate else 'METER BLIND') if a == 'HUG1s' else 'beside'
        kc = base & (np.nan_to_num(CL.get(a, np.zeros(len(base))), nan=0) <= RM.CLIPMAX); e2 = bt(c[a] - c['NO PAINT'], kc)
        sh = []
        for fl in ('FLOOR NEAR', 'FLOOR RING'):
            t_ = base & sub[fl]
            if t_.any(): es = RM.boot((c['NO PAINT'] - c[a])[t_], place[t_], RM.PC99, extra=(c['NO PAINT'] - c[fl])[t_]); sh.append(f'{fl} {es[0]:.2f} [{es[1]:.2f}, {es[2]:.2f}]')
        out(f'  {"DECIDING" if a == "HUG1s" else "beside"} {a} - NO PAINT (99 %): {RM.fe(e)} -> {wd if a == "HUG1s" else RM.aword(e) + " (no word)"}; clip-free ({int((base & ~kc).sum())} out) {RM.fe(e2)}; share of the gap closed: ' + '; '.join(sh)
            + f'; P1 {RM.fe(bt(c[a] - c["NO PAINT"], base & (half == "P1")))}; P2 {RM.fe(bt(c[a] - c["NO PAINT"], base & (half == "P2")))}')
    for x, y, dec in (('HUG1s', 'MR2', True), ('HUG1s', 'FLAT1', True), ('HUG1s', 'FLATS', False), ('HUGW1', 'FLAT1', False), ('HUG1s', 'HUG1', False), ('MR2', 'FLAT1', False)):
        e = bt(c[x] - c[y], base); wd = RM.pword(e, x, y) if gate else 'METER BLIND'
        out(f'  {"DECIDING" if dec else "beside"} {x} - {y} (paired, 99 %): {RM.fe(e)} -> {wd if dec else wd + " (no word)"}; P1 {RM.fe(bt(c[x] - c[y], base & (half == "P1")))}; P2 {RM.fe(bt(c[x] - c[y], base & (half == "P2")))}')
    rk = sorted(('NO PAINT',) + names, key=lambda a: np.nanmean(c[a][base])); out('  RANKING by cross-fitted accuracy (lower = closer to real): ' + ' < '.join(f'{a} {np.nanmean(c[a][base]):.3f}' for a in rk))
def pre(a):
    pins(); L, F, CL = build(); print(f'PRE (no accuracy): {len(L)} letters; arms finite on ' + ', '.join(f'{a_} {int(np.isfinite(F[a_]).all(1).sum())}' for a_ in ARMS) + f'; peak {YC.foot()}', flush=True)
def run(a):
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop('CHECKED_EXT2_HUG.txt does not name this code'); pins()
    HG.ruled()
    f = f'{OUT}/HUGM_RUN.npz'; os.path.exists(f) and stop('the one reading exists already'); os.makedirs(OUT, exist_ok=True); t0 = time.time(); L, F, CL = build()
    place = np.array([l['place'] for l in L]); GHm = json.load(open(SU.GH))['place_half']; half = np.array([f'P{GHm[p]}' for p in place]); scroll = np.array([l['scroll'] for l in L])
    np.savez(f + '.tmp.npz', **{f'F_{a_}': F[a_] for a_ in ARMS}, **{f'CL_{a_}': CL[a_] for a_ in ARMS}, place=place, half=half, meta=json.dumps(dict(code=me))); os.replace(f + '.tmp.npz', f)
    print(f'saved {f} md5 {E.md5f(f)}; THE ONE READING (TR2 (i) only; 99 % two-sided per word; places resampled {RM.NB}, seed {RM.SEED})', flush=True)
    xlines(F, place, half, CL); profiles(F, place); print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. An error meter: which arm these 24 features tell from real least; not a certificate of realism.', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['pre', 'run']); a = p.parse_args(); dict(pre=pre, run=run)[a.cmd](a)
