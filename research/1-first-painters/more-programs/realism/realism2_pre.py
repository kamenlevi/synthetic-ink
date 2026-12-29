"""lab realism2 pre-check on the real letters, NO CNN and no new accuracy: imports realism2.py UNCHANGED (md5 asserted) and runs its steps before the CNN:
the logistic bridge (realism.lines via meter_mr2.reading on the SAVED features: reprints already-published numbers), crops / features / statistics for all 751 letters,
the feature bridges (exact), MR2 / MR manipulation checks, IDENTITY byte-equality, letter counts per line, the bench disjointness. Writes nothing but its log."""
import os, sys, time; sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import realism2 as R2
np, E, RM, M2, MM = R2.np, R2.E, R2.RM, R2.M2, R2.MM
WANT = 'a2a576a24eefcc257968300ab846081c'; me = E.md5f(R2.__file__); me == WANT or R2.stop(f'realism2.py is {me}, not {WANT}')
R2.pins(); t0 = time.time(); P_ = M2.prof(); P = R2.cg5.Pack(E.PACK, 0, 'train'); L, drop = RM.gather(P); n = len(L); Z = np.load(MM.RE_RUN); Zm = np.load(R2.MR2M)
place = np.array([l['place'] for l in L]); sets = np.array([l['set'] for l in L]); grp = dict(set=sets, scroll=np.array([l['scroll'] for l in L]))
print(f'realism2_pre on realism2.py {me}: {n} letters; TR2 (i) places shared with the bench (MIXREAD_scores e90eefb4, 47 places): {R2.bench_disjoint(L)}', flush=True)
FF = {k[2:]: Z[k] for k in Z.files if k.startswith('F_')}; FF['MR'] = np.load(M2.MRM)['F_MR']; FF['MR2'] = Zm['F_MR2']; CC = {k[3:]: Z[k] for k in Z.files if k.startswith('CL_')}; CC['MR'] = np.load(M2.MRM)['CL_MR']; CC['MR2'] = Zm['CL_MR2']
Rl, _ = M2.reading(FF, place, CC, grp, out=lambda x: None)
got = dict(NP=round(Rl['est']['acc NO PAINT'][0], 3), FN=round(Rl['est']['acc FLOOR NEAR'][0], 3), FR=round(Rl['est']['acc FLOOR RING'][0], 3), MR2=round(Rl['est']['acc MR2'][0], 3), MX=round(Rl['est']['acc MX'][0], 3), D=tuple(round(x, 3) for x in Rl['est']['MR2 - NO PAINT'][:3]))
print(f'LOGISTIC BRIDGE: got {got} -> {"EXACT" if got == dict(NP=.613, FN=.495, FR=.535, MR2=.570, MX=.596, D=(-.043, -.103, .012)) else "DIFFERS"}', flush=True)
D, HAS, ST, F, CL, RISE, BD, RISE_MR = R2.gather_build(P, L, P_, lambda x: print(x, flush=True))
for k_, ref in (('REAL', Z['F_REAL']), ('N1', Z['F_N1']), ('MR2', Zm['F_MR2']), ('MX', Z['F_MX'])): print(f'FEATURE BRIDGE {k_}: largest |d| {np.nanmax(np.abs(F[k_] - ref)):.2e}, same finite pattern {np.array_equal(np.isfinite(F[k_]), np.isfinite(ref))}', flush=True)
fl, bfl, off = M2.manip(RISE, BD, sets, P_); flm = MM.manip_mr(RISE_MR, sets); print(f'MANIPULATION: MR2 brightness {"FAILED " + str(fl) if fl else "PASSED"}; bands outside {bfl}; MANIPULATION OFF (METER) {off}; MR (unit gains, K) {"FAILED " + str(flm) if flm else "PASSED"}', flush=True)
ide = float(max(np.abs(D['IDENTITY'][i].astype(np.float32) - D['N1'][i].astype(np.float32)).max() for i in range(n))); print(f'IDENTITY byte-equal to NEAR 1 in the crops: largest |d| {ide:.1e}', flush=True)
base = D['S'].reshape(n, -1).sum(1) >= R2.MINS; print(f'LETTERS PER LINE: base {int(base.sum())}; FLOOR NEAR {int((HAS["N2"] & base).sum())}; FLOOR RING {int(((D["SR"].reshape(n, -1).sum(1) >= R2.MINS) & base).sum())}; MX {int((HAS["MX"] & base).sum())}; support px median {int(np.median(D["S"].reshape(n, -1).sum(1)))}', flush=True)
print('CLIPPED (share of letters over 1 %): ' + ', '.join(f'{k_} {np.nanmean(v > RM.CLIPMAX):.3f}' for k_, v in CL.items()) + f'; statistics finite (REAL): ' + ', '.join(f'{s} {int(np.isfinite(ST["REAL"][:, j]).sum())}' for j, s in enumerate(R2.STATS)), flush=True)
print(f'done, {time.time() - t0:.0f} s; peak {R2.YC.foot()}; no CNN was trained and no new accuracy computed', flush=True)
