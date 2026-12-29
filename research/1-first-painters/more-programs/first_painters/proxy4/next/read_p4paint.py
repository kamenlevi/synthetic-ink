"""
Made from read_p4dva8.py 5cc61ffb (imported, with read_p4dva 5b2712e0 and read_p4r2 4d262088, all UNCHANGED). One new cell, NEW = the painter named in the --adopt file, trained exactly as DVA4 (level 4, U4R0 world, 8 / 8 / 8, seeds 511-513,
mirror: trained on P4B, scored on P4A); its weights carry the trainer's own tag T3__DVA4__0B__sS and are told apart from today's by folder, dials md5, dv.py md5 and dv_run.py md5.
WHICH LETTERS: ODD places (odd md5(place + 'V4FIT')) DECIDE; EVEN places are printed beside, painter-tuned (the judge 10:51:41). Score and read refuse without the --go file (the painter chosen + the judge's one-time yes to open the odd places).
  CONTROLS: read_p4dva8's lines on all places equal READ_R2_1 and READ A, else FAULT and no word.
  THE ONE WORD (95 %, the judge 11:03:48): NEW - DVA4 on odd places: AHEAD if the lower end > 0; NON-INFERIOR if > -.02; else NOT SHOWN NON-INFERIOR. It is printed again without the 55 windows of TOUCHED_ODD_P4A.tsv: if that interval says the opposite
    (all below 0 against AHEAD; all below -.02 against NON-INFERIOR, the judge 11:22:52; all above 0 against NOT SHOWN NON-INFERIOR) the word becomes 'CONTRADICTED: not decided'. SEED-SENSITIVE: the word changes when one seed of either cell is left out.
  BESIDE, no word: NEW - AR (our goal: painted letters teach as much as real ones), the same gaps on even and on all places, NEW - PUB, WORTH(NEW), WORTH(DVA4), on odd places. BARE-FIRING tag if NEW - DVA4 on bare spots is above 0 at 95 %.
  Seed noise is pooled over the 20 cells, separately for each set of places. DVA4's letter scores are READ A's own (same scorer, same letters); no re-scoring.
"""
import argparse, hashlib, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_a = sys.argv; sys.argv = _a[:1]; import read_p4dva8 as D8; sys.argv = _a
A, R2, R, P, PM, S3 = D8.A, D8.R2, D8.R, D8.P, D8.PM, D8.S3; R.md5(D8.__file__) == '5cc61ffbc44b8d7ff9dad5bbfbd26846' or R.stop('read_p4dva8.py is not 5cc61ffb')
ME = lambda: R.md5(os.path.abspath(__file__)); TOUCH = ('LABS/inkphys/loop/TOUCHED_ODD_P4A.tsv', 'e660811407da692e6e1fd3b252c29422'); even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
CELLS = dict(A.CELLS) | {'NEW': ('U', S3)}; ND = 4000; TAG = lambda s: f'T3__DVA4__0B__s{s}'
def adopt(a): C = json.load(open(a.adopt)); all(len(C['md5'][k]) == 32 for k in ('dv.py', 'dv_run.py', 'dials')) and C['md5']['dials'] != A.DIALS_A or R.stop('adopt file not filled, or it names today\'s painter'); return C
def go(a, C):
    t = open(a.go).read() if a.go and os.path.exists(a.go) else ''; '[the judge]' in t and C['name'] in t and 'ODD PLACES MAY BE OPENED' in t or R.stop(f'no --go file with the judge\'s line for {C["name"]}: the odd places stay sealed')
def weight_new(a, root, s, C):
    n = TAG(s); J, c = P.rec(root, n); I = J['info']
    (J['arm'], J['cell'], J['p4cell'], J['train_half'], J['seed'], J['steps'], J['dry'], J['off'], J['kit'], J['items'], J['hosts'], J['mode'], J['dials_file']) == ('DVA4', '0B', 'P4A', 'P4B', s, 19200, False, False, A.KIT_M, A.ITEMS_M, A.HOSTS_M, 'FE3', C['md5']['dials']) \
        and (I['base'], I['half'], I['side'], I['layout']) == ('U4R0', 'P4A', 'A', A.DV['DVA4'][2]) and c.get('dv_run.py') == C['md5']['dv_run.py'] and c.get('dv.py') == C['md5']['dv.py'] and c.get('train3p4r2.py') == A.TR2 \
        and abs(J['F_FE3'] - R2.FV['U']) < 1e-12 and R.md5(f'{root}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, code, dials, layout, kit or weights differ'); return J['weights']
def score(a):
    P.common(a); C = adopt(a); go(a, C); s = int(a.seed); s in S3 or R.stop('seed'); n = TAG(s); h = weight_new(a, a.root, s, C); f = f'{a.partdir}/part_NEW__s{s}.npz'; os.path.exists(f) and R.stop('scored once already'); a.roots = a.root
    Pk, L, Cn = PM.letters_p4m(); a.device = 'cpu'; Sc = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps({'NEW': Sc[n]}), seed=s, painter=C['name'], weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(Cn), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
class Frame:
    """read_p4dva8's frame / stat on the letters of mask k: common letters, est()'s place weights, rng 59, pooled between-seed variance"""
    def __init__(z, IT, BA, pl, k):
        z.k = np.all([np.isfinite(v).all(0) for v in IT.values()], 0) & k; z.IT = {x: v[:, z.k] for x, v in IT.items()}; z.up, z.g = np.unique(pl[z.k], return_inverse=True); z.nl = np.bincount(z.g, minlength=len(z.up)); rng = np.random.default_rng(59)
        z.W = np.stack([np.bincount(rng.integers(0, len(z.up), len(z.up)), minlength=len(z.up)) for _ in range(ND)]); z.CM = {x: v.mean(0) for x, v in z.IT.items()}; z.CB = {x: v[:, z.k].mean(0) for x, v in BA.items()}
        ps = {x: [z.f(r) for r in v] for x, v in z.IT.items()}; z.dof = sum(len(v) - 1 for v in ps.values()); z.s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / z.dof; z.n = {x: len(v) for x, v in IT.items()}
    def pm(z, V): return np.sqrt(z.nl) * np.bincount(z.g, V, len(z.up)) / z.nl
    def f(z, V): return float(z.pm(V).sum() / np.sqrt(z.nl).sum())
    def boot(z, V): return (z.W @ z.pm(V)) / (z.W @ np.sqrt(z.nl))
    def gap(z, a, b, M=None, n=None):
        M = M or z.CM; n = n or z.n; V = M[a] - M[b]; v = z.f(V); sb = float(z.boot(V).std(ddof=1)); sv = float(z.s2 * (1 / n[a] + 1 / n[b])); h = 1.96 * np.sqrt(sb ** 2 + sv); return v, v - h, v + h, sb, sv ** .5
W1 = lambda lo, hi: 'AHEAD' if lo > 0 else 'NON-INFERIOR' if lo > -.02 else 'NOT SHOWN NON-INFERIOR'
opposite = lambda w, h: h[1] > 0 if w.startswith('NOT') else h[2] < 0 if w == 'AHEAD' else h[2] < -.02      # h = the gap without the 55 windows
fmt = lambda g: f'{g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] (sd over places {g[3]:.4f}, seed part {g[4]:.4f})'
def lines(IT, BA, pl, wn, touched, ok, out, J):
    ev = np.array([even(p) for p in pl]); sets = {'ODD, DECIDES': ~ev, 'ODD without the 55 touched windows': ~ev & ~np.isin(wn, list(touched)), 'EVEN, painter-tuned': ev, 'ALL': np.ones(len(pl), bool)}; Z = {k: Frame(IT, BA, pl, m) for k, m in sets.items()}; o, t = Z['ODD, DECIDES'], Z['ODD without the 55 touched windows']
    for k, z in Z.items(): out.append(f'LETTERS {k}: {int(z.k.sum())} on {len(z.up)} places; seed-to-seed sd {z.s2 ** .5:.4f} ({z.dof} df)'); J['set ' + k] = dict(letters=int(z.k.sum()), places=len(z.up), s2=float(z.s2))
    g, h = o.gap('NEW', 'DVA4'), t.gap('NEW', 'DVA4'); w = W1(*g[1:3]); fl = []
    for x in ('NEW', 'DVA4'):
        for j in range(o.n[x]):
            M = dict(o.CM); M[x] = np.delete(o.IT[x], j, 0).mean(0); n = dict(o.n); n[x] -= 1; w3 = W1(*o.gap('NEW', 'DVA4', M, n)[1:3]); w3 != w and fl.append(f'{x} seed {j + 1} -> {w3}')
    word = 'NO WORD (controls)' if not ok else 'CONTRADICTED: not decided' if opposite(w, h) else w; J['Q'] = dict(gap=g, word=word, seed_sensitive=fl, without_touched=h, behind=bool(g[2] < 0))
    out.append(f"THE WORD (95 %, odd places): does the new painter teach a reader at least as well as today's? NEW - DVA4: {fmt(g)} -> {word}" + (' (and the whole interval is below 0)' if g[2] < 0 else '') + (f'; SEED-SENSITIVE ({"; ".join(fl)})' if fl else '; not seed-sensitive')); out.append(f'   without the 55 touched windows: {fmt(h)}')
    J['0211'] = 'new painter for the next 0211 round' if word in ('AHEAD', 'NON-INFERIOR') else "today's painter stays"; out.append(f"   THE 0211 DECISION: {J['0211']} (that round itself still waits on (303a) F2)")
    g = o.gap('NEW', 'AR'); J['NEW - AR'] = g; out.append(f'BESIDE, no word, odd places: painted letters against real ones, NEW - AR: {fmt(g)}; today\'s painter, DVA4 - AR: {fmt(o.gap("DVA4", "AR"))}')
    for k in ('ODD without the 55 touched windows', 'EVEN, painter-tuned', 'ALL'):
        for b in ('DVA4', 'AR'): e = Z[k].gap('NEW', b); J[f'NEW - {b} {k}'] = e; out.append(f'   beside, no word, {k}: NEW - {b} {fmt(e)}')
    e = o.gap('NEW', 'PUB'); J['NEW - PUB'] = e; out.append(f'BESIDE, odd places: NEW - PUB (no letters of its own, no paint): {fmt(e)}'); B0 = Frame(BA, BA, pl, o.k); e = B0.gap('NEW', 'DVA4'); J['bare'] = e; out.append(f'BARE-FIRING CHECK, odd places: NEW - DVA4 on bare spots near letters: {fmt(e)}; ' + ('BARE-FIRING (warning): the new painter\'s readers fire more on bare papyrus at 95 %' if e[1] > 0 else 'not bare-firing'))
    xs = np.log2(1 + np.array([0, 10, 40, R2.N_ALL])); anc = ['PUB', 'A10', 'A40', 'AR']; B = {x: o.boot(o.CM[x]) for x in anc + ['NEW', 'DVA4']}
    def worth(d, ys): return np.nan if not np.all(np.diff(ys) > 0) else -1. if d < ys[0] else np.inf if d > ys[-1] else float(2 ** np.interp(d, ys, xs) - 1)
    for x in ('NEW', 'DVA4'):
        w0 = worth(o.f(o.CM[x]), [o.f(o.CM[y]) for y in anc]); wb = [worth(B[x][i], [B[y][i] for y in anc]) for i in range(ND)]; lo, hi = np.nanpercentile(np.where(np.isinf(wb), 1e9, wb), [2.5, 97.5]); F = lambda v: 'n/a' if np.isnan(v) else '< 0' if v < 0 else '> all' if v >= 1e9 else f'{v:.0f}'; J['worth ' + x] = [float(w0), float(lo), float(hi)]
        out.append(f'BESIDE, odd places: WORTH({x}) in real letters: {F(w0)} [{F(lo)}, {F(hi)}] (all real letters = {R2.N_ALL}; places only, seed noise not in it)')
def read(a):
    P.common(a); C = adopt(a); go(a, C); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); R.md5(TOUCH[0]) == TOUCH[1] or R.stop('touched list'); R.md5(a.r2read) == D8.R2READ and R.md5(a.reada) == D8.READA or R.stop('READ_R2_1 / READ A'); X2, XA = json.load(open(a.r2read))['x'], json.load(open(a.reada))['x']; S, LET, parts = {}, None, []
    for x, (_, ss) in CELLS.items():
        for s in ss:
            if x == 'NEW': f = f'{a.partdir_new}/part_NEW__s{s}.npz'; Q = np.load(f, allow_pickle=False); h, code, key = weight_new(a, a.root_new.replace('SEED', str(s)), s, C), ME(), 'NEW'; str(Q['painter']) == C['name'] and int(Q['seed']) == s or R.stop(f'{f}: other painter / seed')
            else: n = D8.NM(x, s); f = f'{a.partdir_dv if x in A.DV else a.partdir}/part_{n}.npz'; Q = np.load(f, allow_pickle=False); h, code, key = A.weight(a, n), A.ME() if x in A.DV else R2.ME(), n
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'{f}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S[x, s] = json.loads(str(Q['S']))[key]; parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, Cn = PM.letters_p4m(); json.dumps(Cn) == LET or R.stop('letters now differ'); pl = np.array([e['place'] for e in L]); wn = np.array([e['n'] for e in L]); V = {x: np.array([[q[:2] for q in S[x, s]] for s in ss], float) for x, (_, ss) in CELLS.items()}; IT = {x: v[:, :, 0] - v[:, :, 1] for x, v in V.items()}; BA = {x: v[:, :, 1] for x, v in V.items()}
    out = [f'PAINTER TEST: {C["name"]} (dv {C["md5"]["dv.py"][:8]}, dials {C["md5"]["dials"][:8]}) against today\'s painter DVA4; P4A faint letters {Cn}; code {ME()}; parts {parts}']; J = {}
    k = np.isfinite(IT['AR']).all(0); v = R.est(IT['AR'][:, k], pl[k]); ta = 'CONTROL (a): AR alone INTACT (ii)'; tb = 'CONTROL (b): AR - PUB, letter and NEAR swapped by a coin'; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = {x: np.where(coin, -IT[x], IT[x]) for x in ('AR', 'PUB')}; dB = sw['AR'] - sw['PUB']; kb = np.isfinite(dB).all(0); vb = R.est(dB[:, kb], pl[kb])
    base = Frame({x: IT[x] for x in R2.CELLS}, {x: BA[x] for x in R2.CELLS}, pl, np.ones(len(pl), bool)); y = base.gap('AR', 'PUB'); eq = lambda g, X: all(abs(g[i] - X[q]) < 1e-9 for i, q in enumerate(('value', 'lo', 'hi'))); same = all(eq(v, X[ta]) and eq(vb, X[tb]) for X in (X2, XA)) and eq(y, X2[A.YTAG]) and eq(y, XA['yardstick']); ok = bool(same and v[1] > 0 and vb[1] <= 0 <= vb[2])
    out.append(f'CONTROLS (all places): AR alone {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; coin-swapped {vb[0]:+.4f} [{vb[1]:+.4f}, {vb[2]:+.4f}]; AR - PUB {y[0]:+.4f} [{y[1]:+.4f}, {y[2]:+.4f}]; ' + ('equal to READ_R2_1 and READ A; PASS' if ok else 'DIFFER OR FAIL: FAULT, NO WORD')); J['controls_pass'] = ok
    lines(IT, BA, pl, wn, {t.split('\t')[0] for t in open(TOUCH[0]).read().split('\n')[1:] if t}, ok, out, J); a.note294 and out.append('DISCLOSED ((294) 1): ' + open(a.note294).read().strip())
    out += ["DISCLOSED: the odd places were scored before with READ A's and R2-1's readers, never with this painter's design; the painter's dials for this side come from P4B, but its version was picked on P4A and P4B EVEN places.", 'DISCLOSED: every reader learns from the same teacher; DVA4 and AR were trained on 19-20 Dec, NEW later, on the same trainer, kit and GPU type.', 'HONESTY: read once; one worded question at 95 %, so a false AHEAD has a chance of about 2.5 %; the other printed gaps carry no word; no claim about 0211 itself.']; print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, painter=C, code=ME(), parts=parts, letters=Cn), open(a.out + '.json', 'w'), indent=1, default=float)
def selftest():
    global ND; ND = 1000; g = np.random.default_rng(7); pl = np.array([f'P{i // 10}' for i in range(1600)]); wn = np.array([f'w{i // 10}' for i in range(1600)]); ok = []
    def world(eff, tw=None):
        base = g.normal(0, .05, len(pl)); ef = {'PUB': 0., 'A10': .04, 'A40': .07, 'AR': .143, 'NEW': eff, 'DVA4': .045}; IT = {x: base + ef.get(x, .05) + g.normal(0, .004, (len(ss), 1)) + g.normal(0, .02, (len(ss), len(pl))) for x, (_, ss) in CELLS.items()}
        if tw is not None: IT['NEW'][:, np.isin(wn, tw)] += .9
        J = {}; lines(IT, {x: v * 0 for x, v in IT.items()}, pl, wn, set(tw if tw is not None else ()), True, [], J); return J
    J = world(.143); ok.append(J['Q']['word'] == 'AHEAD' and abs(J['NEW - AR'][0]) < .02 and J['worth NEW'][0] > 300); print('as good as real:', J['Q']['word'], '| NEW - AR', round(J['NEW - AR'][0], 4), '| worth', J['worth NEW'][0]); J = world(.0); ok.append(J['Q']['word'] == 'NOT SHOWN NON-INFERIOR' and J['Q']['behind'] and J['0211'].startswith('today')); print('useless:', J['Q']['word'], '|', J['0211']); J = world(.045); ok.append(J['Q']['word'] == W1(*J['Q']['gap'][1:3]) != 'AHEAD'); print("equal to today's:", J['Q']['word'], np.round(J['Q']['gap'][:3], 4))
    odd = [w for w in sorted(set(wn)) if not even('P' + w[1:])]; J = world(.0, odd[:20]); ok.append(J['Q']['word'].startswith('CONTRADICTED')); print('touched windows carry the gain:', J['Q']['word'], '| without them', np.round(J['Q']['without_touched'][:3], 4))
    H = lambda lo, hi: (0, lo, hi); c = [opposite('AHEAD', H(-.03, -.001)), not opposite('AHEAD', H(-.03, .001)), not opposite('NON-INFERIOR', H(-.03, -.001)), opposite('NON-INFERIOR', H(-.05, -.021)), opposite('NOT SHOWN NON-INFERIOR', H(.001, .03)), not opposite('NOT SHOWN NON-INFERIOR', H(-.001, .03))]; ok.append(all(c)); print('CONTRADICTED by word (the judge 11:22:52):', c)
    for t, want in (('', False), ('2026 [the judge] v9: ODD PLACES MAY BE OPENED', True), ('2026 [the judge] v8: ODD PLACES MAY BE OPENED', False)):
        f = f'TMP'; open(f, 'w').write(t)
        try: go(argparse.Namespace(go=f), dict(name='v9')); r = True
        except SystemExit: r = False
        ok.append(r == want)
    print('seal:', ok[-3:]); print('SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__':
    c = (sys.argv + [''])[1]; c == 'selftest' and sys.exit(0 if selftest() else 1); c in ('score', 'read') or sys.exit(__doc__); p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('root', 'partdir') if c == 'score' else ('roots', 'partdir', 'partdir_dv', 'partdir_new', 'out'))]
    [p.add_argument(f'--{x}', default='') for x in ('seed', 'go', 'adopt', 'root-new', 'r2read', 'reada', 'note294')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args(); score(a) if c == 'score' else read(a)
