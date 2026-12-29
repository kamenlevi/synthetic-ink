"""lab bench, MR2 GATE (b) (PF0_MR2 fa636cb9, the test rulesc193268): the realism meter with an MR2 arm. A thin wrapper around lab realism's realism.py a5c7625d and lab bench's meter_mr.py 3d9e3e0c
(both the checker CHECKED, imported UNCHANGED). Only the MR2 arm is new:
  MR2 = NEAR 1 + the painter lab's mr2paint.delta (the test rules: THE one paint function, imported unchanged, md5 asserted) with NEAR 1's outline K as the mask, x1; rendered clip(rint(X + D)).
  Cross-fit by halves ((147), (157)): TRATIO's letters carry R_W + the gate's gains to T_W (GATE_GAINS.npz); TR2 (i)'s carry R_W' + the gate's gains to T_W' (GATE_GAINS_P.npz).
  lab under's slot: empty (RESULT_UNDER 6db120df shows no term).
Every other feature is lab realism's saved one (RE_RUN.npz 83f95106); MR's is gate (b)'s saved one (MRM_RUN.npz b9402733). Bridges (exact, else STOP): the letters; NEAR 1's features recomputed
vs F_N1; MR's features recomputed (meter_mr.letter_mr) vs F_MR. Manipulation check before any accuracy: per half, MR2's mean rise per profile layer on NEAR 1's CORE within max(10 %, .01) of
the profile (STOP on a miss), and its band log rms change per layer against T_W / T_W' (printed; tagged MANIPULATION OFF (METER) if any band-layer misses by more than TWICE max(10 %, .01), (156)).
The reading: realism.lines with arms = ('MR2',) at 99 % two-sided (one deciding line), MR and the other arms beside; GATE (b) PASSES iff MR2 is NOT tagged WIDER GAP THAN NO PAINT, full and
clip-free, and the meter's gate passes. Beside: MR2 - MR, MR2 - ADD, MR2 - MX, paired, 99 %.
Commands: pre (paint, bridges, manipulation; no accuracy) | run (the one reading; refuses a second). CPU, nice 17, thread caps 4; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); MRD = f'{LB}/mr'; sys.path.insert(0, MRD)
import meter_mr as MM
RM, E, np, cg5, YC, cv2 = MM.RM, MM.E, MM.np, MM.cg5, MM.YC, MM.RM.cv2
MM_MD5, MRM, MRM_MD5 = '3d9e3e0c6ae7b782ff3349f9ad8920f4', f'{MRD}/meter_out/MRM_RUN.npz', 'b94027339f394c53a72d0c6fff24782f'
FAC = 'LABS/first_painters/'; PAINT, PAINT_MD5 = f'{FAC}/code/proxy4/next/mr2paint.py', 'd3d1e854d070937b91c8a96304a6c65c'          # (153): THE one MR2 paint function
GN, GN_MD5, GP, GP_MD5 = f'{HERE}/out/GATE_GAINS.npz', '7632956730e65bf9764a17db6e701e9d', f'{HERE}/out/GATE_GAINS_P.npz', 'df6c609a6ae05d4d4953d3c3dfa3e947'          # (157): the GATE's gains (mr2paint, mask K, k = 1, (iii)'s hosts)
R157, R157_MD5 = f'{RM.PRE}/FILED_MR2_GAINS_PER_HOSTS_EXT.md', 'a41b14f0b20be61d1256cf40c079f811'
TWN, TW_MD5 = f'{MRD}/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'; R152, R152_MD5 = f'{RM.PRE}/FILED_MR2_GAIN_EXT.md', 'bf5ab828738de4672084012fe6055fb6'
R_PF0, R_PF0_MD5 = f'{RM.PRE}/FILED_MR2_PF0_EXT.md', '7c193268c89ceb332b20f42c43639c4d'; OUT = f'{HERE}/meter_out'; CHECKED = f'{HERE}/CHECKED_EXT2_MR2METER.txt'; SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi)
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def prof():
    g, p, t = np.load(GN), np.load(GP), np.load(TWN)
    (np.array_equal(g['offs'], MM.R_W_OFFS) and np.array_equal(np.round(np.asarray(g['prof'], float), 4), MM.R_W) and np.array_equal(p['offs'], MM.R_WP_OFFS) and np.array_equal(np.round(np.asarray(p['prof'], float), 4), MM.R_WP)) or stop('gain files do not match R_W / R_W\'')
    return {'TRATIO': (MM.R_W_OFFS, MM.R_W, g['G_FINE'], g['G_MIDDLE'], np.round(t['tw'], 4)), 'TR2i': (MM.R_WP_OFFS, MM.R_WP, p['G_FINE'], p['G_MIDDLE'], np.round(t['twp'], 4))}
def pins():
    E.md5f(MM.__file__) == MM_MD5 or stop('meter_mr.py is not 3d9e3e0c'); MM.pins(); E.md5f(MRM) == MRM_MD5 or stop('MRM_RUN.npz is not b9402733')
    E.md5f(PAINT) == PAINT_MD5 or stop('mr2paint.py is not d3d1e854'); E.md5f(GN) == GN_MD5 or stop('GATE_GAINS.npz is not 76329567'); E.md5f(GP) == GP_MD5 or stop('GATE_GAINS_P.npz is not df6c609a'); E.md5f(R157) == R157_MD5 or stop('the test rules'); E.md5f(TWN) == TW_MD5 or stop('TW.npz'); E.md5f(R152) == R152_MD5 or stop('(152)')
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_MR2METER.txt does not name this code {me}'); MM.checked()
    (R_PF0 and os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5) or stop('the judge\'s test rules on PF0_MR2 is not pinned'); return me
def under_delta(X1, K, w, s, half): return None          # SLOT for lab under's correction
def paint_mod():
    import importlib.util as IU; sp = IU.spec_from_file_location('mr2paint', PAINT); mod = IU.module_from_spec(sp); sp.loader.exec_module(mod); return mod
PM2 = paint_mod()
def mr2_delta(X1, K, s, offs, vals, GF, GM):
    """(153): the painter lab's mr2paint.delta, unchanged; mask = the outline K; dose 1; the half's profile from its first offset"""
    return PM2.delta(X1, K, int(round(s)), 1., vals, int(offs[0]), GF, GM)[0]
def letter_mr2(V, k, s, near1, half, P_):
    """-> NEAR 1's features (realism), MR's (meter_mr.letter_mr, the bridge), MR2's features, MR2's clip share, rise per profile layer, band change (2, layers) on the CORE"""
    sys.path.insert(0, MRD); import tw as TWm
    fn1, fmr, _, _ = MM.letter_mr(V, k, s, near1, half); zz = int(round(s)) + RM.OFFS; X1, RG1, cut1, _ = RM.canv(V, k, near1); cut1 and stop('NEAR 1 cut'); C = RG1['CORE']; w = RM.plane_w(RG1['K'])
    offs, vals, GF, GM, _ = P_[half]; D = mr2_delta(X1, RG1['K'], s, offs, vals, GF, GM); U = under_delta(X1, RG1['K'], w, s, half); D = D if U is None else D + U          # RM.render: clip(rint(X + D)) where D != 0
    Y, cl = RM.render(X1, D); r = int(round(s)); js = [j for j, o in enumerate(offs) if 0 <= r + int(o) < 17]; zi = [r + int(offs[j]) for j in js]
    rise = np.full(len(offs), np.nan); rise[js] = [Y[z][C].mean(dtype=np.float64) / X1[z][C].mean(dtype=np.float64) - 1 for z in zi]
    bd = np.full((2, len(offs)), np.nan); bd[:, js] = TWm.band_lrms(Y[zi], C) - TWm.band_lrms(X1[zi], C)
    return fn1, fmr, RM.feats(Y, C, zz), cl, rise, bd
def manip(RISE, BD, sets, P_, out=print):
    fail, bfl, off = [], [], []
    for hf, (offs, vals, _, _, tw) in P_.items():
        o = np.flatnonzero(sets == hf); R = np.stack([RISE[i] for i in o]); m = np.nanmean(R, 0); n = np.isfinite(R).sum(0); bad = np.abs(m - vals) > MM.tol(vals)
        out(f'MANIPULATION CHECK MR2 {hf} brightness (NEAR 1 CORE; tolerance max(10 %, .01)): ' + ', '.join(f's{o_:+d} {m_:+.4f} (want {v_:+.4f}, n {n_})' for o_, m_, v_, n_ in zip(offs, m, vals, n)) + (f' -> MISS at {offs[bad].tolist()}' if bad.any() else ' -> PASSED'))
        bad.any() and fail.append(hf); B = np.nanmean(np.stack([BD[i] for i in o]), 0)
        for b, nb in enumerate(('FINE', 'MIDDLE')):
            bb = np.abs(B[b] - tw[b]) > MM.tol(tw[b]); b2 = np.abs(B[b] - tw[b]) > 2 * MM.tol(tw[b]); b2.any() and off.append(f'{hf} {nb} {offs[b2].tolist()}'); out(f'  MR2 {hf} {nb} (band log rms change vs the half\'s target, out of sample on the meter\'s NEAR 1 sites): ' + ', '.join(f's{o_:+d} {x:+.4f} (want {t:+.4f})' for o_, x, t in zip(offs, B[b], tw[b])) + (f' -> MISS at {offs[bb].tolist()}' if bb.any() else ' -> within') + (f'; beyond TWICE the tolerance at {offs[b2].tolist()}: MANIPULATION OFF (METER) ((156))' if b2.any() else ''))
            bb.any() and bfl.append(f'{hf} {nb}')
    return fail, bfl, off
def gate_word(R, txt):
    w = R['words'].get('MR2', ''); clipwide = any(t.startswith('  DECIDING MR2 - NO PAINT') and 'clipped:' in t and 'WIDER GAP' in t.split('clipped:')[1].split('; share')[0] for t in txt)
    if not R['gate']: return 'METER BLIND: gate (b) NOT PASSED (the meter cannot say)'
    return 'MR2 tagged WIDER GAP THAN NO PAINT: gate (b) FAILS' if ('WIDER GAP' in w or clipwide) else 'MR2 NOT tagged WIDER GAP THAN NO PAINT: gate (b) PASSES'
def extra_pairs(F, place, out=print):
    for y in ('MR', 'ADD', 'MX'):
        D = {a: F['REAL'] - F[a] for a in ('MR2', y)}; s_ = np.isfinite(D['MR2']).all(1) & np.isfinite(D[y]).all(1)
        c = {a: RM.heldout(D[a][s_], place[s_]) for a in D}; e = RM.boot(c['MR2'] - c[y], place[s_], RM.PC99); out(f'  beside, no word: MR2 - {y} (paired, {int(s_.sum())} letters, 99 %): {RM.fe(e)} (negative = MR2 closer to real)')
def reading(F, place, CL, grp, out=print):
    RM.PCB = RM.PC99; RM.NDEC = 1; txt = []
    def o_(x): txt.append(x); out(x)
    out('  MR2 per half: TRATIO\'s letters R_W + G (to T_W); TR2 (i)\'s R_W\' + G\' (to T_W\') (the BY HALF header below names R_Z / R_Z\', which paint ADD / MULT)')
    R = RM.lines(F, place, CL, arms=('MR2',), beside=('MR', 'ADD', 'MULT', 'SHIFT', 'HALF_UP', 'HALF_DOWN', 'MX'), pairs=(), groups=grp, diag=True, out=o_)
    extra_pairs(F, place, out=out); g = gate_word(R, txt); out(f'  GATE (b) ((147) section 4, MR2): {g}'); return R, g
def build(me):
    Z = np.load(MM.RE_RUN); Zm = np.load(MRM); P_ = prof(); P = cg5.Pack(E.PACK, 0, 'train'); L, drop = RM.gather(P); n = len(L); t0 = time.time()
    same = n == len(Z['idx']) and np.array_equal(np.array([l['set'] for l in L]), Z['set']) and np.array_equal(np.array([l['idx'] for l in L]), Z['idx']) and np.array_equal(np.array([l['place'] for l in L]), Z['place'])
    print(f'meter_mr2.py {me} on meter_mr.py {MM_MD5} / realism.py {MM.RM_MD5}: {n} letters; same letters, sets and places as RE_RUN.npz, in order: {same}', flush=True); same or stop('other letters')
    FN1, FMR, F2, CL2, RISE, BD = np.full((n, 3 * RM.NZ), np.nan), np.full((n, 3 * RM.NZ), np.nan), np.full((n, 3 * RM.NZ), np.nan), np.full(n, np.nan), [None] * n, [None] * n
    for w in sorted(set(l['w'] for l in L)):
        V = P.sv[w]
        for i in [i for i, l in enumerate(L) if l['w'] == w]: l = L[i]; FN1[i], FMR[i], F2[i], CL2[i], RISE[i], BD[i] = letter_mr2(V, l['k'], l['s'], l['near'][0], l['set'], P_)
    d1 = float(np.nanmax(np.abs(FN1 - Z['F_N1']))); f1 = np.array_equal(np.isfinite(FN1), np.isfinite(Z['F_N1'])); d2 = float(np.nanmax(np.abs(FMR - Zm['F_MR']))); f2 = np.array_equal(np.isfinite(FMR), np.isfinite(Zm['F_MR']))
    print(f'BRIDGES: NEAR 1 vs RE_RUN F_N1 largest |d| {d1:.2e} (pattern {f1}); MR vs MRM_RUN F_MR {d2:.2e} (pattern {f2}) (must be 0 / True); {time.time() - t0:.0f} s', flush=True); (d1 == 0 and f1 and d2 == 0 and f2) or stop('bridge failed')
    sets = np.array([l['set'] for l in L]); fl, bfl, off = manip(RISE, BD, sets, P_); return Z, Zm, F2, CL2, RISE, BD, fl, bfl, off
def pre(a):
    pins(); me = E.md5f(os.path.abspath(__file__)); Z, Zm, F2, CL2, RISE, BD, fl, bfl, off = build(me); os.makedirs(OUT, exist_ok=True); f = f'{OUT}/MR2M_PRE.npz'
    np.savez(f, rise=np.array([np.r_[x, np.full(14 - len(x), np.nan)] for x in RISE]), meta=json.dumps(dict(code=me, fail=fl, band=bfl, off=off)))
    print(f'PRE (no accuracy): brightness {"FAILED " + str(fl) if fl else "PASSED"}; bands {"outside at " + str(bfl) if bfl else "within"}; MANIPULATION OFF (METER): {off if off else "no"}; saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True)
def run(a):
    me = checked(); pins(); f = f'{OUT}/MR2M_RUN.npz'; os.path.exists(f) and stop('the one reading exists already'); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    Z, Zm, F2, CL2, RISE, BD, fl, bfl, off = build(me); fl and stop(f'MR2 manipulation check failed: {fl}')
    np.savez(f + '.tmp.npz', F_MR2=F2, CL_MR2=CL2, meta=json.dumps(dict(code=me, re_run=MM.RE_RUN_MD5, mrm=MRM_MD5, band=bfl, off=off))); os.replace(f + '.tmp.npz', f)
    F = {k[2:]: Z[k] for k in Z.files if k.startswith('F_')}; F['MR'] = Zm['F_MR']; F['MR2'] = F2; CL = {k[3:]: Z[k] for k in Z.files if k.startswith('CL_')}; CL['MR'] = Zm['CL_MR']; CL['MR2'] = CL2
    print(f'saved {f} md5 {E.md5f(f)}; THE ONE READING follows (MR2 decides at 99 % two-sided; places resampled {RM.NB}, seed {RM.SEED})', flush=True)
    R_, g_ = reading(F, Z['place'], CL, dict(set=Z['set'], scroll=Z['scroll'])); off and print(f'  TAG ((156)): MANIPULATION OFF (METER) at {off}: gate (b)\'s word needs the judge\'s reading before MR2\'s conditional start counts it', flush=True); print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. An ERROR GATE: whether MR2 shows a giveaway these 24 features see beyond NO PAINT\'s; not a certificate of realism.', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['pre', 'run']); a = p.parse_args(); dict(pre=pre, run=run)[a.cmd](a)
