"""lab bench, the test rules §4 GATE (b): the realism meter with an MR arm (AMEND2_MR_METER.md). A thin wrapper around lab realism's the checker-CHECKED realism.py a5c7625d,
imported UNCHANGED (its gather, canv, feats, plane_w, render, heldout, boot and lines). Only the MR arm is new:
  MR = NEAR 1 + R_W[o] x (NEAR 1's mean over K at layer round(s)+o) x w at every R_W layer inside the volume (w = realism.plane_w, TPLANT's LETTER w; x1).
  Cross-fit by halves ((147) / (149)): TRATIO's letters (0B TEST) carry R_W (measured on TR2 (i)'s letters); TR2 (i)'s letters (0B TRAIN) carry R_W' (measured on TRATIO's).
Every other feature is the one lab realism's single run saved (out/RE_RUN.npz 83f95106): the letters must be the same, in order, and NEAR 1's features recomputed here must
equal the saved F_N1 exactly (bridge), else STOP. Manipulation check before any accuracy: MR's mean rise per layer on NEAR 1's CORE equals its half's profile within
max(10 %, .01) at every layer inside the volume, else STOP.
The reading: realism.lines with arms = ('MR',) at 99 % two-sided (one deciding line; realism's PCB set to 99 %), the other arms beside (99 %); GATE (b) PASSES iff MR is NOT tagged
WIDER GAP THAN NO PAINT, in the full form and without letters over 1 % clipped, and the meter's gate passes (else METER BLIND: not passed). Beside: MR - ADD and MR - MX, paired, 99 %.
Commands: dry (made-up input only) | run (the one reading; refuses a second). CPU, nice 17, thread caps 4; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LR = 'LABS/LAB_REALISM_0211'; sys.path.insert(0, LR)
import realism as RM
E, T, TR, np, cg5, YC = RM.E, RM.T, RM.TR, RM.np, RM.cg5, RM.YC
RM_MD5, RE_RUN, RE_RUN_MD5 = 'a5c7625deb2b3ed21ae3a96172a36cc2', f'{LR}/out/RE_RUN.npz', '83f95106e426fae04df6b23f446df6ef'
R147, R147_MD5 = f'{RM.PRE}/FILED_MR_EXT.md', '40c07411a25241266155063c8a9dd137'; R149, R149_MD5 = f'{RM.PRE}/FILED_RW_SURFACE_EXT.md', '7d1dace7d7b947d74875a37353c3ae17'; R150, R150_MD5 = f'{RM.PRE}/FILED_MR_HOSTS_EXT.md', '710886e5274c9f08b83bd08dfccff323'
RW_NPZ, RW_MD5 = f'{HERE}/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'; OUT = f'{HERE}/meter_out'; CHECKED = f'{HERE}/CHECKED_EXT2_MRMETER.txt'
R_W_OFFS = np.array([-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]); R_W = np.array([0.0183, 0.0205, 0.0096, 0.0479, 0.1283, 0.1440, 0.0769, 0.0166, -0.0122, -0.0241, -0.0339, -0.0090])
R_WP_OFFS = np.arange(-7, 7); R_WP = np.array([0.0103, 0.0209, 0.0389, 0.0346, 0.0310, 0.0257, 0.0357, 0.0651, 0.1284, 0.1635, 0.1216, 0.0711, 0.0318, 0.0165])
PROF = {'TRATIO': (R_W_OFFS, R_W), 'TR2i': (R_WP_OFFS, R_WP)}          # (147): TRATIO's letters carry R_W (from TR2 (i)); TR2 (i)'s carry R_W' (from TRATIO)
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    E.md5f(RM.__file__) == RM_MD5 or stop('realism.py is not a5c7625d'); RM.pins(); RM.pins_rzp(); E.md5f(R147) == R147_MD5 or stop('(147)'); E.md5f(R149) == R149_MD5 or stop('(149)'); E.md5f(R150) == R150_MD5 or stop('(150)')
    E.md5f(RW_NPZ) == RW_MD5 or stop('RW.npz is not ad299587'); z = np.load(RW_NPZ)
    (np.array_equal(z['offs'], R_W_OFFS) and np.array_equal(np.round(z['rw'], 4), R_W) and np.array_equal(z['offsp'], R_WP_OFFS) and np.array_equal(np.round(z['rwp'], 4), R_WP)) or stop('R_W / R_W\' differ from RW.npz')
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_MRMETER.txt does not name this code {me}'); RM.checked(); return me
def mr_delta(Xc, Kc, w, s, offs, vals):
    D = np.zeros_like(Xc); r = int(round(s))
    for o, v in zip(offs, vals):
        z = r + int(o)
        if 0 <= z < Xc.shape[0]: D[z] = v * float(Xc[z][Kc].mean(dtype=np.float64)) * w
    return D.astype(np.float32)
def letter_mr(V, k, s, near1, half):
    """NEAR 1's canvas (realism.canv) -> (its features as realism computes them, MR's features, MR's clip share, MR's mean rise per profile layer on the CORE (nan outside the volume))"""
    zz = int(round(s)) + RM.OFFS; X1, RG1, cut1, _ = RM.canv(V, k, near1); cut1 and stop('NEAR 1 cut'); C = RG1['CORE']; w = RM.plane_w(RG1['K']); offs, vals = PROF[half]
    Y, cl = RM.render(X1, mr_delta(X1, RG1['K'], w, s, offs, vals)); r = int(round(s))
    rise = np.array([Y[r + int(o)][C].mean(dtype=np.float64) / X1[r + int(o)][C].mean(dtype=np.float64) - 1 if 0 <= r + int(o) < 17 else np.nan for o in offs])
    return RM.feats(X1, C, zz), RM.feats(Y, C, zz), cl, rise
def tol(v): return np.maximum(.1 * np.abs(v), .01)
def manip_mr(RISE, sets, out=print):
    fail = []
    for hf, (offs, vals) in PROF.items():
        o = sets == hf; R = np.stack([RISE[i] for i in np.flatnonzero(o)]); m = np.nanmean(R, 0); n = np.isfinite(R).sum(0); bad = np.abs(m - vals) > tol(vals)
        out(f'MANIPULATION CHECK MR {hf} (NEAR 1 CORE; mean over letters where the layer is inside; tolerance max(10 %, .01)): ' + ', '.join(f's{o_:+d} {m_:+.4f} (want {v_:+.4f}, n {n_})' for o_, m_, v_, n_ in zip(offs, m, vals, n)) + (f' -> MISS at {offs[bad].tolist()}' if bad.any() else ' -> PASSED'))
        bad.any() and fail.append(hf)
    return fail
def extra_pairs(F, place, CL, out=print):
    """beside: MR - ADD and MR - MX, paired held-out accuracy differences (each refitted leave-one-place-out on the shared letters), 99 %"""
    for y in ('ADD', 'MX'):
        D = {a: F['REAL'] - F[a] for a in ('MR', y)}; s_ = np.isfinite(D['MR']).all(1) & np.isfinite(D[y]).all(1)
        c = {a: RM.heldout(D[a][s_], place[s_]) for a in D}; e = RM.boot(c['MR'] - c[y], place[s_], RM.PC99); out(f'  beside, no word: MR - {y} (paired, {int(s_.sum())} letters, 99 %): {RM.fe(e)} (negative = MR closer to real)')
def gate_word(R, txt):
    w = R['words'].get('MR', ''); clipwide = any(t.startswith('  DECIDING MR - NO PAINT') and 'clipped:' in t and 'WIDER GAP' in t.split('clipped:')[1].split('; share')[0] for t in txt)
    if not R['gate']: return 'METER BLIND: gate (b) NOT PASSED (the meter cannot say)'
    return 'MR tagged WIDER GAP THAN NO PAINT: gate (b) FAILS' if ('WIDER GAP' in w or clipwide) else 'MR NOT tagged WIDER GAP THAN NO PAINT: gate (b) PASSES'
def reading(F, place, CL, grp, out=print):
    RM.PCB = RM.PC99; RM.NDEC = 1; txt = []
    def o_(x): txt.append(x); out(x)
    out('  (150): MR is painted at every profile layer inside the volume; letters whose profile is cut by the volume edge keep the in-volume layers (n per layer in the manipulation lines)')
    out(f'  MR per half: TRATIO\'s letters painted with R_W s{R_W_OFFS[0]:+d}..s{R_W_OFFS[-1]:+d} {R_W.tolist()}; TR2 (i)\'s with R_W\' s{R_WP_OFFS[0]:+d}..s{R_WP_OFFS[-1]:+d} {R_WP.tolist()} '
        '(the BY HALF header below names R_Z / R_Z\', which paint ADD / MULT; MR\'s profiles are these)')
    R = RM.lines(F, place, CL, arms=('MR',), beside=('ADD', 'MULT', 'SHIFT', 'HALF_UP', 'HALF_DOWN', 'MX'), pairs=(), groups=grp, diag=True, out=o_)
    extra_pairs(F, place, CL, out=out); g = gate_word(R, txt); out(f'  GATE (b) ((147) section 4): {g}'); return R, g
def run(a):
    me = checked(); pins(); f = f'{OUT}/MRM_RUN.npz'; os.path.exists(f) and stop('the one reading exists already'); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    Z = np.load(RE_RUN); E.md5f(RE_RUN) == RE_RUN_MD5 or stop('RE_RUN.npz is not 83f95106'); P = cg5.Pack(E.PACK, 0, 'train'); L, drop = RM.gather(P); n = len(L)
    same = n == len(Z['idx']) and np.array_equal(np.array([l['set'] for l in L]), Z['set']) and np.array_equal(np.array([l['idx'] for l in L]), Z['idx']) and np.array_equal(np.array([l['place'] for l in L]), Z['place'])
    print(f'meter_mr.py {me} on realism.py {RM_MD5}: {n} letters; same letters, sets and places as RE_RUN.npz, in order: {same}', flush=True); same or stop('other letters')
    FN1, FMR, CLM, RISE = np.full((n, 3 * RM.NZ), np.nan), np.full((n, 3 * RM.NZ), np.nan), np.full(n, np.nan), [None] * n
    for w in sorted(set(l['w'] for l in L)):
        V = P.sv[w]
        for i in [i for i, l in enumerate(L) if l['w'] == w]: l = L[i]; FN1[i], FMR[i], CLM[i], RISE[i] = letter_mr(V, l['k'], l['s'], l['near'][0], l['set'])
    d = float(np.nanmax(np.abs(FN1 - Z['F_N1']))); fin = np.array_equal(np.isfinite(FN1), np.isfinite(Z['F_N1']))
    print(f'BRIDGE: NEAR 1 features recomputed here vs RE_RUN.npz F_N1: largest |difference| {d:.2e}, same finite pattern {fin} (must be 0 / True); {time.time() - t0:.0f} s', flush=True); (d == 0 and fin) or stop('bridge failed')
    sets = np.array([l['set'] for l in L]); fl = manip_mr(RISE, sets); fl and stop(f'MR manipulation check failed: {fl}')
    np.savez(f + '.tmp.npz', F_MR=FMR, CL_MR=CLM, rise=np.array([np.r_[x, np.full(14 - len(x), np.nan)] for x in RISE]), meta=json.dumps(dict(code=me, re_run=RE_RUN_MD5, n=n))); os.replace(f + '.tmp.npz', f)
    F = {k[2:]: Z[k] for k in Z.files if k.startswith('F_')}; F['MR'] = FMR; CL = {k[3:]: Z[k] for k in Z.files if k.startswith('CL_')}; CL['MR'] = CLM
    print(f'saved {f} md5 {E.md5f(f)}; THE ONE READING follows (MR decides at 99 % two-sided; places resampled {RM.NB}, seed {RM.SEED})', flush=True)
    reading(F, Z['place'], CL, dict(set=Z['set'], scroll=Z['scroll'])); print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. An ERROR GATE ((147) section 2): it says whether MR shows a giveaway these 24 features see; not a certificate of realism.', flush=True)
def dry(a):
    """made-up input only: (1) mr_delta adds exactly v x the K mean at each in-volume profile layer and nothing elsewhere; (2) the reading and the gate word on made-up features:
    MR planted = REAL's distribution -> PASSES; MR planted at twice NO PAINT's gap -> FAILS; meter blind (no ink) -> NOT PASSED"""
    pins(); print(f'meter_mr.py {E.md5f(os.path.abspath(__file__))}: DRY RUN on made-up input only', flush=True); ok = []
    r = np.random.default_rng(4); Xc = np.rint(r.uniform(30, 200, (17, 90, 100))).astype(np.float32); Kc = np.zeros((90, 100), bool); Kc[30:60, 35:70] = True; w = RM.plane_w(Kc)
    for s, (offs, vals) in ((2.2, PROF['TRATIO']), (12.6, PROF['TR2i'])):
        D = mr_delta(Xc, Kc, w, s, offs, vals); rr = int(round(s)); zin = [rr + int(o) for o in offs if 0 <= rr + int(o) < 17]
        e1 = max(abs(float(D[rr + int(o)][Kc].mean(dtype=np.float64)) - v * float(Xc[rr + int(o)][Kc].mean(dtype=np.float64))) for o, v in zip(offs, vals) if 0 <= rr + int(o) < 17); e2 = float(np.abs(D[np.setdiff1d(np.arange(17), zin)]).max()) if len(zin) < 17 else 0.
        print(f'  mr_delta at made-up s {s}: {len(zin)} of {len(offs)} layers inside; mean addition on K vs v x K mean, largest |d| {e1:.1e}; outside its layers {e2:.1e}'); ok += [e1 < 1e-3, e2 == 0]
    r3 = np.random.default_rng(9); n3 = 800; mu = np.full(3 * RM.NZ, .25); nz = lambda: r3.normal(0, 1, (n3, 3 * RM.NZ)); half = np.arange(n3) < n3 // 2; pl = np.repeat(np.arange(40).astype(str), 20)
    for nm_, mk, want in (('MR like real', lambda: mu + nz(), 'PASSES'), ('MR at twice the gap', lambda: -mu + nz(), 'FAILS'), ('no ink (blind)', None, 'NOT PASSED')):
        G = dict(N1=nz(), N23=nz(), RING_OWN=nz(), RING_N1=nz(), REAL=(mu + nz()) if mk else nz()); G['MR'] = mk() if mk else nz()
        for a_ in ('ADD', 'MULT', 'SHIFT', 'HALF_UP', 'HALF_DOWN', 'MX'): G[a_] = nz()
        CL = {a_: np.zeros(n3) for a_ in ('MR', 'ADD', 'MULT', 'SHIFT', 'HALF_UP', 'HALF_DOWN', 'MX')}; print(f'  made-up: {nm_}', flush=True)
        _, g = reading(G, pl, CL, dict(set=np.where(half, 'TRATIO', 'TR2i')), out=lambda x: print('    ' + x[:300])); ok.append(want in g); print(f'  -> {g} (want {want}): {want in g}')
    print(f'DRY RUN {"PASSED" if all(ok) else "FAILED"} ({sum(ok)} of {len(ok)})'); all(ok) or sys.exit(1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'run']); a = p.parse_args(); dict(dry=dry, run=run)[a.cmd](a)
