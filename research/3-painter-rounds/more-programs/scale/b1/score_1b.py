"""lab scale 1b: the 1x / 4x / 8x readers on PAINTED letters (fresh draws) and on REAL ones (scores on record). Report-only; CPU, one process, nice 19, 2 threads. Rule: the test page.

       score_1b.py painttest OUT.json   the painter on k 90000-90019 with two UNTRAINED nets: shapes, labels, places, speed, memory. No reader is run and no reader score is made
       score_1b.py run                  the filed run; only drive_1b.py calls it (it checks the pins and the yes files first)"""
import os, sys
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ['PROXY_GB'] = '11'; os.environ['LE_DIALS'] = 'LABS/first_painters/data/teach/dials'
import argparse, csv, hashlib, json, resource, time
import numpy as np
F = 'LABS/first_painters/'; NX = f'{F}/code/proxy4/next'; P = f'{F}/data/teach/paris4'; LB = 'LABS/'; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{HERE}/out'
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(m): print('STOP:', m, flush=True); sys.exit(3)
K0, K1, PAIRS = 800000, 800600, (0, 1); S3 = (511, 512, 513); DV = ('DVA1', 'DVA4', 'DVA8'); U = 'U4R0'
CELLS = {'DVA1': S3, 'DVA4': S3, 'DVA8': S3, U: (511, 512)}
NAME = lambda c, s: f'T3__{"R2" if c == U else ""}{c}__0B__s{s}'
PT = lambda c, s: f'{F}/data/pod_out/{"r2-u4r0" if c == U else "r3-" + c.lower()}-{s}/out/{NAME(c, s)}.pt'
WMD5 = {('DVA1', 511): '875d7560d4c80c256c6da9b407da3121', ('DVA1', 512): '407d243faeea19b6d407e3ba9b758ee6', ('DVA1', 513): 'cccf5f232dcd1dd8bf56ca0f4c78096e', ('DVA4', 511): '1e1b2fc9fa2a7677b8b1ad2665630877', ('DVA4', 512): '8675919450cef41a369fbb80205761db',
        ('DVA4', 513): 'fa3494385a4fa8efec1508119f44ca2d', ('DVA8', 511): 'b53f651eedd896260f551f8e416be37d', ('DVA8', 512): '27cd984bf26a3d9ceee5fbfe22eefe8f', ('DVA8', 513): '33aff1902083cdab0317da26e6f6f7d0', (U, 511): '73d278c8fdd90e55808a2fdea3930faf', (U, 512): 'fab4ce6abfa7386e5e85ce8aa980601f'}
DEV = f'{P}/devscores/DEV_P4A.npz'; PE = f'{P}/r3/paint/POWER_EVEN.json'; PLACES = f'{LB}/p4build/PLACES_P4.tsv'; STEPLOG = f'{F}/data/pod_out/r3-dva4-511/out/T3__DVA4__0B__s511.steplog.json'; DON = f'{P}/r3/paint/DONOR108_IN_OLD_TESTS.tsv'
even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
Z95, T6 = 1.96, 2.447          # real: s2 of the 20 filed cells on 30 df, z as in the filed reads; painted: s2 of the three DVA cells, 6 df, t

# ---------------------------------------------------------------- the reading
class Frame:
    """read_p4dva8's place statistic: a place = the mean of its items and weighs sqrt(items); 4 000 redraws of places, rng 59"""
    def __init__(s, place, nb=4000):
        s.up, s.g = np.unique(place, return_inverse=True); n = len(s.up); s.nl = np.bincount(s.g, minlength=n); rng = np.random.default_rng(59); s.WP = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nb)], float); s.sq = np.sqrt(s.nl)
    def pm(s, V): return np.bincount(s.g, V, len(s.up)) / s.nl
    def val(s, V): return float((s.sq * s.pm(V)).sum() / s.sq.sum())
    def sd(s, V): w = s.WP * s.sq; return float(((w @ s.pm(V)) / w.sum(1)).std(ddof=1))
def contrast(Fr, it, a, b, s2, crit):
    """a - b with place redraws + seed variance, and the same with each single seed of a or b left out"""
    def one(A, B): V = A.mean(0) - B.mean(0); v, sb = Fr.val(V), Fr.sd(V); h = crit * np.sqrt(sb ** 2 + s2 * (1 / len(A) + 1 / len(B))); return dict(value=v, lo=v - h, hi=v + h, sd_boot=sb, half=h)
    r = one(it[a], it[b]); r['leave_one_out'] = {f'without {c} s{CELLS[c][j]}': one(*((np.delete(it[q], j, 0) if q == c else it[q]) for q in (a, b))) for c in (a, b) for j in range(len(it[c]))}; return r
def per_seed(Fr, V, crit=Z95): v, h = Fr.val(V), crit * Fr.sd(V); return [v, v - h, v + h]
def reading(rit, rpl, dit, dpl, pe):
    """rit / dit: {cell: (seeds, items)} real letters / painted pairs. -> the filed word and every number"""
    J = dict(faults=[]); R, D = Frame(rpl), Frame(dpl)
    ps = {c: [D.val(v) for v in dit[c]] for c in DV}; s2p = float(np.mean([np.var(v, ddof=1) for v in ps.values()])); s2r = pe['s2']
    J['seed_var'] = dict(real_filed=s2r, painted_6df=s2p, real_own_6df=float(np.mean([np.var([R.val(v) for v in rit[c]], ddof=1) for c in DV])))
    J['cells'] = {c: dict(real=[per_seed(R, v) for v in rit[c]], painted=[per_seed(D, v) for v in dit[c]], real_mean=R.val(rit[c].mean(0)), painted_mean=D.val(dit[c].mean(0)), painted_share_at_ceiling=float((dit[c] > .49).mean()), real_half=Z95 * float(np.sqrt(R.sd(rit[c].mean(0)) ** 2 + s2r / len(rit[c]))), painted_half=T6 * float(np.sqrt(D.sd(dit[c].mean(0)) ** 2 + s2p / len(dit[c])))) for c in rit}
    Q = J['contrasts'] = {'painted 4x - 1x': contrast(D, dit, 'DVA4', 'DVA1', s2p, T6), 'painted 8x - 4x': contrast(D, dit, 'DVA8', 'DVA4', s2p, T6), 'real 8x - 4x': contrast(R, rit, 'DVA8', 'DVA4', s2r, Z95), 'real 4x - 1x (beside)': contrast(R, rit, 'DVA4', 'DVA1', s2r, Z95)}
    # tie-out: the real side's widths must equal POWER_EVEN.json, filed before
    for q, n in (('real 8x - 4x', 'painted - painted (DVA8 - DVA4)'), ('real 4x - 1x (beside)', 'painted - painted (DVA4 - DVA1)')):
        abs(Q[q]['sd_boot'] - pe[n][0]) < 1e-9 and abs(Q[q]['half'] - pe[n][1]) < 1e-9 or J['faults'].append(f'{q}: width {Q[q]["sd_boot"]:.6f} / {Q[q]["half"]:.6f} is not POWER_EVEN {pe[n][0]:.6f} / {pe[n][1]:.6f}')
    J['real'] = dict(letters=len(rpl), places=len(R.up)); J['painted'] = dict(pairs=len(dpl), places=len(D.up)); len(dpl) >= 300 and len(D.up) >= 30 or J['faults'].append(f'too few painted pairs or places: {J["painted"]}')
    T = [('painted 4x - 1x', 'lo', 1), ('painted 8x - 4x', 'lo', 1), ('real 8x - 4x', 'hi', -1)]; J['holds'] = {q: Q[q][e] * s > 0 for q, e, s in T}; J['holds_without_any_one_seed'] = {q: all(x[e] * s > 0 for x in Q[q]['leave_one_out'].values()) for q, e, s in T}; J['direction'] = {q: Q[q]['value'] * s > 0 for q, e, s in T}
    return word(J)
def word(J):
    J['word'] = 'NO WORD (FAULT)' if J['faults'] else 'DOMAIN GAP' if all(J['holds'].values()) and all(J['holds_without_any_one_seed'].values()) else 'NOT SHOWN'
    J['line'] = J['word'] + ('; consistent with a domain gap, not shown' if J['word'] == 'NOT SHOWN' and all(J['direction'].values()) else ''); return J

# ---------------------------------------------------------------- the painter
class Painter:
    """today's painter exactly as DVA4 was trained (dv_run_v8 build, cell DVA4, s511); pair i of batch k = the trainer's own draw rng([ts, 8686, k, i])"""
    def __init__(s):
        a0 = sys.argv; sys.argv = a0[:1]; sys.path.insert(0, NX); os.environ['DV_NEXT'] = NX; import dv_run_v8 as T; sys.argv = a0; s.T = T; cg5, px, a2, run = T.A.frozen(); T.stem3.add(px, a2); import torch; torch.set_num_threads(2); T.stem3.full_precision(); T.cv2.setNumThreads(1); T.F0.m0_check(); s.px, s.a2, s.torch = px, a2, torch
        a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='', kit=f'{P}/kits/kit_P4A', items=f'{P}/items', hosts=f'{LB}/p4mirror/big/HOSTS_P4M.npz', cfile=f'{LB}/p4mirror/out/C_PUBF_M.json', r10=None, steps=19200, device='cpu', helpers=0, dry=False)
        Z = T.mcell.CELLS['P4A']; md5f(a.cfile) == Z['c_file'] and md5f(a.hosts) == Z['hosts'] or stop('C file or host table changed'); s.D, m = T.load_dials(f'{NX}/DIALS_A_c2off.json', False, 'A'); m == 'b469c5abc7c577083c1fed5d83afa273' and md5f(T.dv.__file__) == '62777a9fae4e494b0488f9934cafae56' or stop('dials or dv.py changed')
        s.z, s.F, s.info = T.build(a, px, a2, '0B', 511, json.load(open(a.split)), 'DVA4', s.D); s.pool = s.z.paint; s.sm = T.M.ts('0B', 511); s.pl = {r['win']: (r['half'], r['place']) for r in csv.DictReader(open(PLACES), delimiter='\t')}
    def identity(s, n=5):
        """batches 0..n-1 of the DVA4 s511 run rebuilt here against the cloud's own log"""
        L = json.load(open(STEPLOG))['batches']; o = []
        for k in range(n): X, Y = s.z.at(k); h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest(); o.append(dict(k=k, same=bool(h(X) == L[k]['x_md5'] and h(Y) == L[k]['y_md5']), rel_sum=abs(float(X.astype(np.float64).sum()) - L[k]['x_sum']) / abs(L[k]['x_sum'])))
        return o
    def dials(s, on): s.T.dv.install(s.pool, s.pool.ink_, s.px, s.T.X15, s.D if on else dict(s.T.dv.OFF))
    def pair(s, k, i): return s.pool.duo(np.random.default_rng([s.sm, 8686, k, i]))
    def net(s, f=None):
        m = s.px.build_net(s.a2.NETS[s.T.X.NET])
        if f: m.load_state_dict(s.torch.load(f, map_location='cpu'))
        return m.eval()
    def score(s, m, X, LB_):
        """X (2, 17, 128, 128), labels (2, 128, 128): 1 = the painted letter, 0 = the other letter's place, bare here. -> per crop: mean rank of the letter's pixels among the bare place's pixels, minus .5 (0 = no better than chance, .5 = perfect)"""
        with s.torch.no_grad(): q = s.torch.sigmoid(m(s.torch.from_numpy(X))).float().numpy()
        o = []
        for p, l in zip(q, LB_): p = s.px.smooth(p); o.append(float(s.px.rank_in(np.sort(p[l == 0]), p[l == 1]).mean()) - .5)
        return o
def sweep(Pt, nets, ks, tag):
    """"""
    S, pl, wins, C, bare = {n: [] for n in nets}, [], [], dict(drawn=0, wrong_half=0, odd_place=0, no_place=0, used=0), []; t = time.time(); don = open(DON).read()
    for j, k in enumerate(ks):
        for i in PAIRS:
            va, vb, la, lb, g, (w, _) = Pt.pair(k, i); C['drawn'] += 1
            if str(w) not in Pt.pl: C['no_place'] += 1; continue
            h, p = Pt.pl[str(w)]
            if h != 'P4B': C['wrong_half'] += 1; continue
            if not even(p): C['odd_place'] += 1; continue
            C['used'] += 1; pl.append(p); wins.append(str(w)); Y = np.stack([la, lb]); X = np.stack([va, vb]).astype(np.float32); (la == 1).any() and (la == 0).any() and ((la == 1) == (lb == 0)).all() or stop(f'labels of pair {k} {i}')
            for n, m in nets.items(): S[n].append(float(np.mean(Pt.score(m, X, Y))))
            if len(bare) < 20: bare.append(sum(Pt.score(next(iter(nets.values())), np.stack([g, g]).astype(np.float32), Y)))
        if j % 50 == 49: Pt.px.guard(); print(tag, 'k', k, C, round(time.time() - t), 's', flush=True)
    C['windows'] = len(set(wins)); C['hosts_on_donor_list'] = sum(w in don for w in set(wins)); return S, pl, C, float(np.abs(bare).max())
def real_scores():
    md5f(DEV) == 'd7342066e08bcc464ef108598380f2b8' or stop('DEV_P4A.npz changed'); z = np.load(DEV); n = z['names'].tolist(); pl = z['place']; all(even(p) for p in set(pl.tolist())) and (len(pl), len(set(pl.tolist()))) == (807, 79) or stop('not the 807 letters on 79 even places'); o = {}
    for c, ss in CELLS.items():
        ix = [n.index(NAME(c, s)) for s in ss]; all(str(z['weight'][i]) == WMD5[c, s] for i, s in zip(ix, ss)) or stop(f'{c}: a score is not from the listed weight'); o[c] = z['letter'][ix] - z['bare'][ix]; np.isfinite(o[c]).all() or stop(f'{c}: empty scores')
    return o, pl

# ---------------------------------------------------------------- commands
def table(J):
    f = lambda q: f'{q["value"]:+.3f} [{q["lo"]:+.3f}, {q["hi"]:+.3f}]'; sd = lambda v: ' / '.join(f'{a:+.3f} [{b:+.3f}, {c:+.3f}]' for a, b, c in v); C = J['cells']; Q = J['contrasts']; ci = lambda x, k: f'{x[k + "_mean"]:+.3f}' + (f' [{x[k + "_mean"] - x[k + "_half"]:+.3f}, {x[k + "_mean"] + x[k + "_half"]:+.3f}]' if k + '_half' in x else '')
    o = ['# RESULT 1b: 1x / 4x / 8x readers on painted and on real letters (lab scale)', '', f'**Filed word: {J["line"]}**', '', 'Report-only. Rule the test page. Painted and real scores are on different scales: compare the direction over dose, never the size.', '', '| Reader | Painted, mean [95 %, with seed noise] | Painted, per seed [95 % over places] | Real, mean [95 %, with seed noise] | Real, per seed [95 % over places] |', '|---|---|---|---|---|']
    o += [f'| {c}{" (beside; its own painter)" if c == U else ""} | {ci(C[c], "painted")} | {sd(C[c]["painted"])} | {ci(C[c], "real")} | {sd(C[c]["real"])} |' for c in C]
    o += ['', '| Contrast | Value [95 %, with seed noise] | Points the filed way | Holds | Holds without any one seed |', '|---|---|---|---|---|'] + [f'| {q} | {f(v)} | {J["direction"].get(q, "beside")} | {J["holds"].get(q, "beside")} | {J["holds_without_any_one_seed"].get(q, "beside")} |' for q, v in Q.items()]
    o += ['', '| One seed left out | Value [95 %] |', '|---|---|'] + [f'| {q}, {w} | {f(x)} |' for q, v in Q.items() for w, x in v['leave_one_out'].items()]
    o += ['', f'- Painted: {J["painted"]}, {J.get("counts")}. Real: {J["real"]}.', '- Painted pairs at the ceiling (score above .49): ' + ', '.join(f'{c} {C[c]["painted_share_at_ceiling"]:.0%}' for c in C), f'- Seed variance: {J["seed_var"]}', f'- Controls: {J.get("controls")}; faults: {J["faults"] or "none"}',
          '- COMPOSITION, a fact about the setup and not a cause: real crops fall from 50 % to 25 % to 15 % of the batch from 1x to 4x to 8x.', '- The real letters are part of a reading already on record (8x - 4x, all places: -.024 [-.045, -.002], seed-sensitive), so they are not new evidence.', '- DOMAIN GAP could not separate a paint mismatch from the dilution of real ink. NOT SHOWN does not mean there is no gap. A rising painted score may be memory of the 997 training outlines.', '- Not yet checked by a skeptic or by the checker.']
    return '\n'.join(o) + '\n'
def run():
    os.getpriority(os.PRIO_PROCESS, 0) >= 19 or stop('nice 19'); os.makedirs(OUT, exist_ok=True); any(os.path.exists(f'{OUT}/{x}') for x in ('PAINTED.json', 'READ_1B.json', 'RESULT_1B.md')) and stop('run once already')
    all(md5f(PT(c, s)) == h for (c, s), h in WMD5.items()) or stop('a weight changed'); t = time.time(); Pt = Painter(); I = Pt.identity(); print('identity', I, flush=True); ok_i = sum(x['same'] for x in I) >= 3 and all(x['rel_sum'] < .005 for x in I); ks = range(K0, K1)
    Pt.dials(True); S, pl, C, b1 = sweep(Pt, {NAME(c, s): Pt.net(PT(c, s)) for c in DV for s in S3}, ks, 'today'); Pt.dials(False); SU, plu, CU, b2 = sweep(Pt, {NAME(U, s): Pt.net(PT(U, s)) for s in CELLS[U]}, ks, 'older')
    json.dump(dict(S=S, place=pl, counts=C, S_older=SU, place_older=plu, counts_older=CU, identity=I, bare_cancel=[b1, b2]), open(f'{OUT}/PAINTED.json', 'w')); print('painted scores saved', md5f(f'{OUT}/PAINTED.json'), round(time.time() - t), 's', flush=True)
    rit, rpl = real_scores(); u = {U: rit.pop(U)}; J = reading(rit, rpl, {c: np.array([S[NAME(c, s)] for s in S3]) for c in DV}, np.array(pl), json.load(open(PE))['even'])
    R, D = Frame(rpl), Frame(np.array(plu)); dU = np.array([SU[NAME(U, s)] for s in CELLS[U]]); J['cells'][U] = dict(real=[per_seed(R, v) for v in u[U]], painted=[per_seed(D, v) for v in dU], real_mean=R.val(u[U].mean(0)), painted_mean=D.val(dU.mean(0)), painted_share_at_ceiling=float((dU > .49).mean()))
    J['counts'], J['counts_older'] = C, CU; J['controls'] = dict(painter_batches_same_as_cloud=f'{sum(x["same"] for x in I)} of {len(I)}', bare_crops_cancel=max(b1, b2)); ok_i or J['faults'].append('the painter does not rebuild the training batches'); max(b1, b2) < 1e-6 or J['faults'].append('scores on unpainted crops do not cancel'); C['wrong_half'] == CU['wrong_half'] == 0 or J['faults'].append('a host is outside half P4B'); word(J)
    J['peak_gb'], J['sec'], J['code'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, time.time() - t, md5f(os.path.abspath(__file__)); json.dump(J, open(f'{OUT}/READ_1B.json', 'w'), indent=1, default=float); open(f'{OUT}/RESULT_1B.md', 'w').write(table(J)); print('DONE', md5f(f'{OUT}/READ_1B.json'), md5f(f'{OUT}/RESULT_1B.md'), flush=True)
def selftest():
    rng = np.random.default_rng(1); rpl = np.array([f'r{i}' for i in rng.integers(0, 79, 807)]); dpl = np.array([f'd{i}' for i in rng.integers(0, 80, 600)])
    def world(r, d, sr, sd, noise=.15):          # cell means, seed sds
        mk = lambda m, s, pl, base: {c: np.array([base + m[j] + rng.normal(0, s) + rng.normal(0, noise / 4, len(pl)) for _ in S3]) for j, c in enumerate(DV)}
        eff = lambda pl: (lambda q: q[np.unique(pl, return_inverse=True)[1]])(rng.normal(0, .05, len(set(pl)))) + rng.normal(0, noise, len(pl)); return mk(r, sr, rpl, eff(rpl)), mk(d, sd, dpl, eff(dpl))
    def pe_of(rit, s2=1.75e-4): R = Frame(rpl); o = dict(s2=s2); [o.__setitem__(n, [(b := R.sd(rit[x].mean(0) - rit[y].mean(0))), Z95 * np.sqrt(b ** 2 + s2 * 2 / 3)]) for n, x, y in (('painted - painted (DVA8 - DVA4)', 'DVA8', 'DVA4'), ('painted - painted (DVA4 - DVA1)', 'DVA4', 'DVA1'))]; return o
    tab = []
    for nm, r, d, sr, sd, want in (('clear gap', (.03, .15, .05), (.1, .2, .3), .005, .005, 'DOMAIN GAP'), ('painted rises, real rises', (.03, .07, .12), (.1, .2, .3), .005, .005, 'NOT SHOWN'), ('right way, real drop too small', (.03, .073, .055), (.1, .2, .3), .001, .001, 'NOT SHOWN; consistent with a domain gap, not shown'), ('painted falls at 8x', (.03, .15, .05), (.1, .3, .2), .005, .005, 'NOT SHOWN')):
        rit, dit = world(r, d, sr, sd); J = reading(rit, rpl, dit, dpl, pe_of(rit)); tab.append((nm, J['line'] == want)); print(nm, '->', J['line'], '| expected', want)
    rit, dit = world((.03, .15, .05), (.1, .2, .3), .005, .005); p = pe_of(rit); p['painted - painted (DVA8 - DVA4)'][0] += 1e-6; J = reading(rit, rpl, dit, dpl, p); tab.append(('width tie-out', J['word'] == 'NO WORD (FAULT)')); print('width off by 1e-6 ->', J['word'])
    J = reading(rit, rpl, {c: v[:, :200] for c, v in dit.items()}, dpl[:200], pe_of(rit)); tab.append(('too few pairs', J['word'] == 'NO WORD (FAULT)')); print('200 pairs ->', J['word'])
    dit['DVA8'][0] -= .25; J = reading(rit, rpl, dit, dpl, pe_of(rit)); tab.append(('one bad seed', J['word'] == 'NOT SHOWN')); print('one 8x seed .25 lower ->', J['line'])
    J['counts'] = 'made up'; J['controls'] = 'made up'; len(table(J)) > 500 or stop('table'); n = 0
    for _ in range(300): rit, dit = world((.05,) * 3, (.2,) * 3, .013, .013); Fr = Frame(dpl, 400); q = contrast(Fr, dit, 'DVA8', 'DVA4', float(np.mean([np.var([Fr.val(v) for v in dit[c]], ddof=1) for c in DV])), T6); n += q['lo'] > 0 or q['hi'] < 0
    print(f'no true difference, seed sd .013: the painted 95 % interval misses 0 in {n} of 300 worlds (about 15 expected)'); tab.append(('coverage', n <= 25)); bad = [a for a, b in tab if not b]; print('SELFTEST', 'PASS' if not bad else f'FAIL {bad}'); sys.exit(bool(bad))
def painttest(out):
    os.path.exists(out) and stop('exists'); t = time.time(); Pt = Painter(); b = time.time() - t; I = Pt.identity(); Pt.torch.manual_seed(1); nets = {'untrained1': Pt.net(), 'untrained2': Pt.net()}; ks = range(90000, 90020); R = dict(build_sec=b, identity=I, info=str(Pt.info)[:1500])
    for on in (True, False): Pt.dials(on); t = time.time(); S, pl, C, c = sweep(Pt, nets, ks, f'dials {on}'); R[f'dials_{on}'] = dict(counts=C, places=len(set(pl)), bare_cancel=c, sec=time.time() - t, finite=bool(np.isfinite(list(S.values())).all()))
    Pt.dials(True); a, b_ = Pt.pair(90000, 0), Pt.pair(90000, 0); R['repeatable'] = bool(np.array_equal(a[0], b_[0]) and np.array_equal(a[2], b_[2])); R['crop'] = [list(a[0].shape), str(a[0].dtype), sorted(set(np.unique(a[2]).tolist()))]
    for (c, s), h in WMD5.items(): md5f(PT(c, s)) == h or stop(f'weight {c} {s}'); Pt.net(PT(c, s))
    R['weights'] = 'all 11 load, md5s as listed, none run'; R['peak_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9; R['code'] = md5f(os.path.abspath(__file__))
    R['pass'] = bool(sum(x['same'] for x in I) >= 3 and all(x['rel_sum'] < .005 for x in I) and R['repeatable'] and all((q := R[f'dials_{o}'])['finite'] and q['bare_cancel'] < 1e-6 and q['counts']['wrong_half'] == 0 and q['counts']['used'] >= 8 for o in (True, False))); json.dump(R, open(out, 'w'), indent=1, default=float); print(json.dumps(R, indent=1, default=float)); R['pass'] or stop('the rehearsal did not pass')
if __name__ == '__main__': dict(selftest=selftest, run=run, painttest=painttest)[sys.argv[1]](*sys.argv[2:])
