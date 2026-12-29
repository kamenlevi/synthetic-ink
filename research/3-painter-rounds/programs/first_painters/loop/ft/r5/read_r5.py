"""loop/ft/r5/read_r5.py: the word of round 5 (the test page). CLEAR LETTERS DECIDE (the judge 21 Dec 23:47:00), the interval is ROUND5_INTERVAL.md e2c71bed's, over the starting readers' means.
A row's gap = the mean of its gaps on the two halves; a half's gap = Places.f's weighting (sqrt of a place's letters) of (row - parent), letter minus its bare spots, averaged over the starts. ONE look; the three ranked rows share 4 % (not 5, see AL). A question has its own 95 %.
  read GO OUT F [F ...]   F = eight score files (P4A and P4B, starts 511-514), once | false W | selftest"""
import sys, os, json, numpy as np; from scipy import stats
ME = os.path.abspath(__file__); STARTS = (511, 512, 513, 514); RANK = ('page', 'ink', 'blank'); ASK = (('ink', 'page', 'the look alone'), ('pagefew', 'page', 'reuse of 400 pages'), ('ink139', 'page', "0139's look, a question arm")); stop = lambda m: sys.exit(f'REFUSED: {m}')
class Lay:
    """the two halves' letters: places, segments, weights (each half carries one half)"""
    def __init__(s, pa, pb):
        s.pl = [np.asarray(p) for p in (pa, pb)]; s.u = [np.unique(p, return_inverse=True) for p in s.pl]; s.n = [np.bincount(i) for _, i in s.u]; w = [np.sqrt(n) for n in s.n]; s.w = np.concatenate([v / v.sum() / 2 for v in w]); s.h = np.repeat([0, 1], [len(n) for n in s.n]); sg = np.unique([x.split('_')[1] for u, _ in s.u for x in u], return_inverse=True)[1]; s.T = np.eye(sg.max() + 1)[sg]; s.G = s.T.shape[1]
    def means(s, a, b): return np.concatenate([np.bincount(i, x) / n for (u, i), n, x in zip(s.u, s.n, (a, b))])
    def halves(s, m): return np.array([2 * (m[s.h == h] * s.w[s.h == h]).sum() for h in (0, 1)])
    def errors(s, m): r = s.w * (m - s.halves(m)[s.h]); e = lambda t: len(t) / (len(t) - 1) * float((t ** 2).sum()); return e(r), e(r @ s.T)
AL = .04          # shared by the three ranked rows. ONE look: at .05 the hardest made-up worlds (whole segments share all their luck) let 5.4 % false words through, at .045 up to 5.2 % (the judge 23:47:00: none may pass 5 %)
def judge(D, lay, m, al=AL, pool=None):
    """D: {row: (starts, places)} of gaps -> per row dict; the start error is pooled over pool (default: D's rows)"""
    R = {}; H = {a: np.array([lay.halves(x) for x in v]) for a, v in D.items()}; k = len(next(iter(H.values()))); P = pool or list(D); v = float(np.mean([H[a].mean(1).var(ddof=1) for a in P])) / k; dv = len(P) * (k - 1)
    for a, x in D.items():
        ep, es = lay.errors(x.mean(0)); big = es > ep; E, de = (es, lay.G - 1) if big else (ep, len(lay.w) - 2); df = (E + v) ** 2 / (E ** 2 / de + v ** 2 / dv); hw = float(stats.t.ppf(1 - al / (2 * m), df) * np.sqrt(E + v)); h = H[a].mean(0); g = float(h.mean())
        R[a] = dict(gap=g, hw=hw, halves=h.tolist(), starts=H[a].mean(1).tolist(), df=float(df), place_err=ep ** .5, segment_err=es ** .5, start_err=v ** .5, uses='segments' if big else 'places', word='BETTER' if g > hw and (h > 0).all() else 'WORSE' if g < -hw and (h < 0).all() else 'NOT SHOWN')
    return R
def line(a, b, r): return f"{a} minus {b}: {r['gap']:+.4f} [{r['gap'] - r['hw']:+.4f}, {r['gap'] + r['hw']:+.4f}] {r['word'] if b == 'parent' else ''} | halves P4A {r['halves'][0]:+.4f}, P4B {r['halves'][1]:+.4f} | starts {' / '.join(f'{x:+.4f}' for x in r['starts'])} | errors: {r['uses']} {max(r['place_err'], r['segment_err']):.4f}, starts {r['start_err']:.4f}, df {r['df']:.1f}"
def read(go, out, *F):
    from hashlib import md5; t = open(go).read() if os.path.exists(go) else ''; mm = md5(open(ME, 'rb').read()).hexdigest(); any('[the judge]' in l and 'ROUND 5 MAY BE READ' in l and mm in l and '3b23fa1a' in l for l in t.splitlines()) or stop('no line of the judge names this file'); os.path.exists(out + '.json') and stop('read once already'); X = {}; pl = {}
    for f in F:
        z = np.load(f, allow_pickle=False); h, s = str(z['half']), int(z['start']); (h, s) in X and stop('a start twice'); X[h, s] = {str(n): z['letter'][i] - z['bare'][i] for i, n in enumerate(z['names'])}; q = z['place']; pl.setdefault(h, q); np.array_equal(pl[h], q) or stop('other letters')
    set(X) == {(h, s) for h in ('P4A', 'P4B') for s in STARTS} or stop('both halves of starts 511 to 514, no more and no less'); lay = Lay(pl['P4A'], pl['P4B']); have = lambda a: all(f'r5{a}{h[-1]}_p{s}_b{s}' in X[h, s] for h, s in X)
    all(have(a) for a in ('parent',) + RANK) or stop('NOT READ, INCOMPLETE: a ranked row or the parent lacks a start; nothing was computed'); g = lambda a, b: np.stack([lay.means(*[X[h, s][f'r5{a}{h[-1]}_p{s}_b{s}'] - X[h, s][f'r5{b}{h[-1]}_p{s}_b{s}'] for h in ('P4A', 'P4B')]) for s in STARTS])
    J = judge({a: g(a, 'parent') for a in RANK}, lay, len(RANK)); o = ['ROUND 5, CLEAR LETTERS, both halves of Paris 4, starts 511 to 514, one look; raw screen units; the three ranked rows share a 96 % interval', *[line('r5' + a, 'parent', J[a]) for a in RANK]]; A = {}
    for a, b, what in ASK:
        if have(a) and have(b): A[f'{a}-{b}'] = judge({a: g(a, b)}, lay, 1, .05)[a]; o.append(f'QUESTION, own 95 %, no rank: {what}: ' + line('r5' + a, 'r5' + b, A[f'{a}-{b}']))
        else: o.append(f'QUESTION not answered (not every start trained): r5{a} minus r5{b}')
    win = [a for a in RANK if J[a]['word'] == 'BETTER']; o += [f"THE WORD: {'BETTER: ' + ', '.join('r5' + a for a in win) if win else 'no row is shown to beat the parent'}. BETTER means better on the mean of these two halves.", "Best of three on the same letters; only a fresh set can confirm it. The teacher's outlines may run wide, so read the width prints first (b1). NOT SHOWN is no evidence against a small gain."]
    print('\n'.join(o)); open(out + '.log', 'w').write('\n'.join(o) + '\n'); json.dump(dict(ranked=J, asked=A, code=mm, files={os.path.basename(f): md5(open(f, 'rb').read()).hexdigest() for f in F}), open(out + '.json', 'x'), indent=1)
def layout(): L = [np.array([q['place'] for q in json.load(open(f'LABS/first_painters/loop/ft/clear/CLEAR2_{h}.json'))['letters']]) for h in ('P4A', 'P4B')]; return Lay(*L)
def worlds(lay, W, true=(0., 0., 0.), P=.0044, S=.0142, share=.5, q=0., seed=0):
    """made-up rounds on the real layout: P = one half's place error of a gap, S = one run's start noise of a gap (raw, clear letters); share = part of the start noise that belongs to the reader and is the same on both halves; q = part of the place noise a whole segment shares"""
    r = np.random.default_rng([seed, int(share * 10), int(q * 10), int(S * 1e4)]); n = len(lay.w); sd = np.array([P / 2 ** .5 / (2 * np.sqrt((lay.w[lay.h == h] ** 2).sum())) for h in (0, 1)])[lay.h]; bet, first = 0, 0
    for _ in range(W):
        e = sd * ((1 - q) ** .5 * r.normal(0, 1, (4, n)) + q ** .5 * r.normal(0, 1, (4, lay.G)) @ lay.T.T); b = r.normal(0, S * (share / 2) ** .5, (4, 4, 1)) + r.normal(0, S * ((1 - share) / 2) ** .5, (4, 4, 2)); D = {a: (e[i + 1] - e[0])[None] + (b[i + 1] - b[0])[:, lay.h] + true[i] for i, a in enumerate(RANK)}; J = judge(D, lay, 3); w = [J[a]['word'] == 'BETTER' for a in RANK]; bet += any(w); first += w[0]
    return bet / W, first / W
def false(W='2000'):
    lay = layout(); w = 0
    for S in (.0142, .0278):
        for sh in (0., .5, 1.):
            for q in (0., .2, 1.): f = worlds(lay, int(W), share=sh, q=q, S=S)[0]; w = max(w, f); print(f'equal painters: start noise {S}, reader share {sh}, luck shared by a segment {q}: any false BETTER {100 * f:.1f} %', flush=True)
    print(f'worst {100 * w:.1f} % (limit 5)'); [print(f'a true gain of {g} raw is seen in {100 * worlds(lay, int(W), true=(g, 0., 0.))[1]:.0f} %') for g in (.01, .02, .03, .04)]; return w <= .05
def selftest():
    """made-up score files through the real read(): one better, one worse, one equal row; the lock; an incomplete set; a second read"""
    import tempfile, io, contextlib; from hashlib import md5; d = tempfile.mkdtemp(dir='TMP'); r = np.random.default_rng(1); PL = {h: np.array([q['place'] for q in json.load(open(f'LABS/first_painters/loop/ft/clear/CLEAR2_{h}.json'))['letters']]) for h in ('P4A', 'P4B')}; TR = dict(parent=0., page=.06, ink=-.06, blank=0., pagefew=.03); F = []
    for h in PL:
        for s in STARTS: n = [f'r5{a}{h[-1]}_p{s}_b{s}' for a in TR]; b = r.uniform(.4, .6, (len(n), len(PL[h]))); np.savez(f'{d}/{h}_{s}.npz', letter=b + .2 + np.array(list(TR.values()))[:, None] + r.normal(0, .004, (len(n), 1)) + r.normal(0, .03, b.shape), bare=b, names=np.array(n), place=PL[h], half=h, start=s); F.append(f'{d}/{h}_{s}.npz')
    go = f'{d}/GO'; mm = md5(open(ME, 'rb').read()).hexdigest()
    def run(*a):
        x = io.StringIO()
        try:
            with contextlib.redirect_stdout(x): read(*a)
            return x.getvalue()
        except SystemExit as e: return str(e)
    ok = ['no line' in run(go, d + '/o', *F)]; open(go, 'w').write(f'[the judge] ROUND 5 MAY BE READ {"0" * 32} 3b23fa1a\n'); ok.append('no line' in run(go, d + '/o', *F)); open(go, 'w').write(f'[the judge] ROUND 5 MAY BE READ {mm} (114) 3b23fa1a\n'); ok.append('both halves' in run(go, d + '/o', *F[:7])); t = run(go, d + '/o', *F); L = t.splitlines(); ok += [' BETTER ' in L[1], ' WORSE ' in L[2], ' NOT SHOWN ' in L[3], 'not answered' in t and 'r5ink139' in t, 'THE WORD: BETTER: r5page.' in t, 'once already' in run(go, d + '/o', *F)]
    lay = Lay(PL['P4A'], PL['P4B']); sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q; x = [r.normal(0, 1, len(PL[h])) for h in PL]; m = lay.means(*x); ok.append(np.allclose(lay.halves(m), [Q.Places(PL[h]).f(v) for h, v in zip(PL, x)])); print(t); print('selftest read_r5', [bool(v) for v in ok]); return all(ok)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; sys.exit(0 if dict(selftest=selftest, false=false)[c](*a) else 1) if c in ('selftest', 'false') else read(*a)
