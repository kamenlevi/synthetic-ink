"""the judge the test rules, SHAPE power on 0139, filed design and redesign. Spent rows only (REF51 3a93c780, the sweep's w 1 deltas). Painter-independent. Everything below was fixed before the first number.
Reference ((30) 1): per place, mean of its real mid + strong profiles minus mean of the same window's blank spots; then the mean over 0139's places. Split-half P95 on the same difference, 1,000 splits.
Painted look: n components drawn with replacement; each = a stand-in's shape + one real delta component's residual. Residuals: w 1 deltas, mid + strong, on 0139 (model 0 unseen + training, model 1 training), each component's mean minus its group's mean, scaled by |reference| / |group mean| (relative spread kept, so a weak painter's spread counts fully). DECIDES: the three groups pooled. Report-only: each group alone.
Stand-ins: IDEAL = the reference's own shape (as ruled). Controls = the reference shifted 3 layers, both ways. Filed design only: also a Gaussian at the papyrus depth (layer 8, the crop's middle; sd 3; sd 2 and 4 printed).
REPORT-ONLY stand-in TRUTH: a perfect painter of 0139's TRUE ink, which the reference only estimates: each look paints a place-bootstrap redraw of the reference. The ruled ideal leaves that error out.
Bars per look, joint bootstrap (1,000) over painted components and reference places: corr CI low > 0; distance (point) <= P95; DEPTH: 95 % CI of the offset inside +-T. Offset = the shift within +-6 (step .25, linear interpolation, edge values held) that maximises the correlation; report-only variant: only overlapping layers are compared.
T = largest value <= 2.5 (step .05) at which DEPTH ALONE fails each 3-layer control in >= 80 % of looks. Redesign PASSES at a structure if IDEAL passes all three bars at that T in >= 80 % and both controls fail. 400 looks."""
import numpy as np, sys, json, hashlib
S = 'LABS/first_painters/'; print('shapepower.py', hashlib.md5(open(__file__, 'rb').read()).hexdigest()); R = np.load(f'{S}/data/cgen51/power/REF51.npz'); Z = np.load('DISK/prizes_renders/the painter lab/cgen5_deltaw/run/PROFILES.npz'); NB, NL = 1000, 400
s = np.char.count(R['win'].astype(str), '0139') > 0; r = R['kind'] == 'real'; D = []
for q in np.unique(R['place'][s & r]):
    a = s & r & (R['place'] == q); b = s & ~r & np.isin(R['win'], R['win'][a])
    if b.any(): D.append(R['prof'][a].astype(float).mean(0) - R['prof'][b].astype(float).mean(0))
D = np.array(D); REF = D.mean(0); n0 = len(np.unique(R['place'][s & r])); x = np.arange(17.); cc = lambda a, b: ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).sum(-1) / np.sqrt(((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) * ((b - b.mean(-1, keepdims=True)) ** 2).sum(-1)); un = lambda p: p / np.linalg.norm(p, axis=-1, keepdims=True); dist = lambda a, b: np.linalg.norm(un(a) - un(b), axis=-1)
SH = np.arange(-6, 6.01, .25); M = np.zeros((len(SH), 17, 17))
for i, d in enumerate(SH):
    for j in range(17): M[i, :, j] = np.interp(x + d, x, np.eye(17)[j])
IN = np.array([(x + d >= 0) & (x + d <= 16) for d in SH]).astype(float)
def offset(P, Q, overlap=False):  # P painted, Q reference; + = painted deeper (higher layer)
    A = np.einsum('slj,nj->nsl', M, P); W = IN if overlap else np.ones_like(IN); w = W.sum(1); B = Q[:, None] * 1.; ma, mb = (A * W).sum(-1) / w, (B * W).sum(-1) / w; a, b = (A - ma[..., None]) * W, (B - mb[..., None]) * W; return SH[((a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))).argmax(1)]
rg = np.random.default_rng(31); h = []
for _ in range(1000): q = rg.permutation(len(D)); h.append(dist(D[q[:len(D) // 2]].mean(0), D[q[len(D) // 2:]].mean(0)))
LIM = float(np.percentile(h, 95)); bw = lambda n, N: rg.multinomial(n, np.full(n, 1 / n), N) / n; shift = lambda p, k: np.interp(x - k, x, p); gauss = lambda c, sd: np.exp(-.5 * ((x - c) / sd) ** 2); rn = np.linalg.norm(REF)
print(f'0139 places with real mid + strong {n0}, of them with same-window blanks {len(D)} | reference {[round(float(v), 2) for v in REF]} | split-half P95 {LIM:.3f}'); print('distance of the 3-layer shifts (shallower / deeper): %.2f / %.2f' % tuple(dist(shift(REF, k), REF) for k in (-3, 3)), '| best Gaussian', min((round(float(dist(gauss(c, sd), REF)), 2), float(c), float(sd)) for c in np.arange(0, 16.1, .5) for sd in np.arange(1, 6.1, .25)))
o = offset(np.repeat(REF[None], 4000, 0), bw(len(D), 4000) @ D); print(f"the reference's own depth uncertainty (reference against redraws of itself): offset 95 % [{np.percentile(o, 2.5):.2f}, {np.percentile(o, 97.5):.2f}]")
G = {}
for nm, f, p in (('model 0 unseen', 0, 'inner'), ('model 0 training', 0, 'train'), ('model 1 training', 1, 'train')):
    k = (Z['setting'] == 'w 1') & (Z['fold'] == f) & (Z['part'] == p) & (np.char.count(Z['scroll'].astype(str), '0139') > 0) & (Z['st'] != 'faint'); C = np.array([Z['prof'][k & (Z['comp'] == c)].mean(0) for c in np.unique(Z['comp'][k])]); m = C.mean(0); G[nm] = (C - m) * rn / np.linalg.norm(m); print(f'{nm}: {len(C)} components, relative spread {np.sqrt((G[nm] ** 2).sum(1).mean()) / rn:.2f} x the mean ink')
G = {'pooled': np.concatenate(list(G.values())), **G}
def looks(shape, n, E, truth=False, boot=True):
    o = []
    for _ in range(NL):
        base = bw(len(D), 1)[0] @ D if truth else shape; P = base + E[rg.integers(0, len(E), n)]; p, q = bw(n, NB) @ P, bw(len(D), NB) @ D; c, f, g = cc(p, q), offset(p, q), offset(p, q, True); o.append((np.percentile(c, 2.5), dist(P.mean(0), REF), np.abs(np.percentile(f, [2.5, 97.5])).max(), np.abs(np.percentile(g, [2.5, 97.5])).max()))
    return np.array(o)
def run(tag, n, src='pooled'):
    E = G[src]; L = {k: looks(v, n, E) for k, v in (('ideal', REF), ('shift -3', shift(REF, -3)), ('shift +3', shift(REF, 3)), ('gauss sd 2', gauss(8, 2) / np.linalg.norm(gauss(8, 2)) * rn), ('gauss sd 3', gauss(8, 3) / np.linalg.norm(gauss(8, 3)) * rn), ('gauss sd 4', gauss(8, 4) / np.linalg.norm(gauss(8, 4)) * rn))}; L['truth'] = looks(REF, n, E, True); old = {k: (v[:, 0] > 0) & (v[:, 1] <= LIM) for k, v in L.items()}
    print(f"\n{tag}: {n} components, spread from {src}\n  FILED design, share of looks passing: " + ', '.join(f'{k} {v.mean():.2f}' for k, v in old.items()) + f" -> {'HAS POWER' if old['ideal'].mean() >= .8 and all(old[k].mean() <= .2 for k in ('shift -3', 'shift +3', 'gauss sd 3')) else 'NO POWER'}")
    for c, nm in ((2, 'REDESIGN'), (3, '  report-only, overlap variant')):
        Ts = [t for t in np.arange(2.5, .04, -.05) if all((L[k][:, c] > t).mean() >= .8 for k in ('shift -3', 'shift +3'))]
        if not Ts: print(f'  {nm}: no T lets DEPTH fail the shifts -> NO POWER'); continue
        T = Ts[0]; f = {k: (old[k] & (v[:, c] <= T)).mean() for k, v in L.items()}; i = L['ideal']; print(f"  {nm}: T {T:.2f}; share passing all bars: " + ', '.join(f'{k} {v:.2f}' for k, v in f.items()) + f" | ideal by bar: corr {(i[:, 0] > 0).mean():.2f}, distance {(i[:, 1] <= LIM).mean():.2f}, DEPTH {(i[:, c] <= T).mean():.2f}; ideal's CI edge, median {np.median(i[:, c]):.2f} -> {'PASS' if f['ideal'] >= .8 and f['shift -3'] <= .2 and f['shift +3'] <= .2 else 'FAIL'}", flush=True)
J = json.load(open(f'{S}/data/cgen51/FRESH51_V2.json'))['windows']; V = [w for w in J if w['sample'] == 'PHerc0139']; nv = len({w['comp'] for w in V if w['units']['mid'] + w['units']['strong'] > 0}); print(f"V2 on 0139: {len(V)} windows, {sum(w['units']['mid'] + w['units']['strong'] for w in V)} mid + strong letters in {nv} components (counts from its index only)")
run("V2's 0139 structure (DECIDES)", nv)
for n in (5, 6, 8, 10, 12, 15): run("(b2)'s held-out structure" + (' (the ruled minimum, DECIDES for 5)' if n == 5 else ''), n)
for src in list(G)[1:]: run("report-only, V2's structure", nv, src); run('report-only, held-out', 5, src)
