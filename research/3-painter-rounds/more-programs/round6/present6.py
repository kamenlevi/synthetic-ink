"""present6.py FOLDER SIDE K0 N: is there paint in every letter? PAINT_PRESENT.md's number (7bf6a507) for every row of one round 6 folder, on one light build a side.
One letter = its own px K; mean of |painted view minus the same papyrus unpainted| over the layers s-1 to s+2 at its own depth s. PASS: mean over letters >= 2.0 grey and >= 90 % of the letters at .5 or more: round 5's formula and bars (present_r5.py cc3138ad).
TWO DIFFERENCES, both needed by whole rows: the reference is the unpainted papyrus, not the other view, because both views hold paint there; and a letter is found in its own view's page.
LOOK ROWS (dial Ci) paint fixed CT layers whatever depth was drawn. As in the test page the four neighbouring layers with the largest sum of the look's own table decide, fixed before any picture is seen; the filed formula stands beside. r6mix and r6both blend two tables, so there the layers come from (1 - m) x table a + m x table b, m being the crop's own, drawn from its seed. (Until 22 Dec 04:50 this took the strongest four layers of each letter as painted, a lower bar; the skeptic found it before it was ever used.)
Draws: tests 924800 to 924999, the real check 925000 to 926199. No reader, no real letter."""
import sys, os, json, hashlib, time
os.environ.setdefault('LITE_GB', '2.0')
H = os.path.dirname(os.path.abspath(__file__)); md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); F, s, k0, n = os.path.realpath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); (924800 <= k0 and k0 + n <= 925000) or (925000 <= k0 and k0 + n <= 926200) or sys.exit('draws outside the ranges'); md(f'{H}/tests/lite6.py') == 'cff4b5195c93b9a26c3605e0727e6f4a' or sys.exit('tests/lite6.py is not the proven one')
def own(ci, crop):
    """first of the four layers where the look's table is brightest"""
    t = json.load(open(ci['tab']))
    if 'a' in t: M = N.MODS['Ci']; m = M.mix(t, crop); d = (1 - m) * np.array(json.load(open(t['a']['tab']))['d']) + m * np.array(json.load(open(t['b']['tab']))['d'])
    else: d = np.array(t['d'])
    return int(np.argmax([d[q:q + 4].sum() for q in range(14)]))
def score(E, ci=None):
    """per letter: the filed formula, and for a look row the four layers its table names"""
    r = []
    for e in E:
        B = np.asarray(e['B'], float)
        for t in e['letters']:
            two = 'ID1' in e; v = t[0] % 2 if two else 1 - t[0] % 2; K = (e['ID1'] if v else e['ID']) == t[0] // 2 if two else e['ID'] == t[0]; a = np.abs(np.asarray(e['ub' if v else 'ua'], float)[:, K] - B[:, K]).mean(1); d = int(t[4]); z = [q for q in range(d - 1, d + 3) if 0 <= q < 17]; o = own(ci, t[5].get('crop', t[5]['ci'])) if ci else 0; r.append((a[z].mean() if d >= 0 else 0., a[o:o + 4].mean(), o))
    return np.array(r).T
if __name__ == '__main__':
    sys.argv = [f'{H}/tests/lite6.py', F, s, 'present']; src = open(f'{H}/tests/lite6.py').read(); __file__ = f'{H}/tests/lite6.py'; exec(compile(src[:src.index("if __name__=='__main__':")], 'lite6-head', 'exec')); __file__ = f'{H}/present6.py'; N = DM.dv; R = [q for q in ('r6parent', 'r6whole', 'r6bare', 'r6mix', 'r6both') if os.path.exists(f'{F}/VERSION_{q}.json')]
    V = {q: json.load(open(f'{F}/VERSION_{q}.json')) for q in R}; all(V[q]['dv_md5'] == md(N.__file__) and V[q]['dials_md5'][s] == md(V[q]['dials'][s]) for q in R) or sys.exit('md5'); P = DM.Painter(s, V['r6parent']['dials'][s]); print(f'{s} {os.path.basename(F)} dv.py {md(N.__file__)}; draws {k0} to {k0 + n - 1}', flush=True)
    w = lambda r: f'{r.mean():.2f} grey (bar 2.0), {100 * (r >= .5).mean():.0f} % of {len(r)} letters at .5 or more (bar 90): {"PASS" if r.mean() >= 2 and (r >= .5).mean() >= .9 else "MISS"}'
    bad = 0
    for q in R: d = json.load(open(V[q]['dials'][s]))['dials']; N.install(P.pool, P.ink, P.px, P.X15, dict(N.OFF, **{a: b for a, b in d.items() if a in N.OFF})); t = time.time(); f, o, L = score((P.pair(k, j) for k in range(k0, k0 + n) for j in (0, 1)), d.get('Ci')); print(f'PRESENT {s} {q}: ' + (f'{w(o)} [own four layers of the look: {', '.join(f'{int(x)}-{int(x) + 3} in {int((L == x).sum())} letters' for x in np.unique(L))}]; the filed formula beside: {w(f)}' if d.get('Ci') else w(f)) + f'; {time.time() - t:.0f} s', flush=True); m = o if d.get('Ci') else f; bad += not (m.mean() >= 2 and (m >= .5).mean() >= .9)
    print(s, 'DONE', 'ALL PASS' if not bad else 'MISS', '| peak', round(PK[0], 2), 'GB')
