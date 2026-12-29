"""present_r5.py SIDE K0 N [spent]: PAINT_PRESENT.md's number (7bf6a507) for every round 5 row, one build a side, on the first N draws from K0. the judge 02:13:57: it stands in where a row misses T0's brightness line; every row prints both numbers.
One letter = its own px K and layers s-1 to s+2 at its own depth s; mean of |view where it is ink minus view where it is the blank partner|, both views on the same host tile. PASS: mean over letters >= 2.0 grey and >= 90 % of the letters at .5 or more. Formula and bars are round 4's (loop_r4/bold/tests/check_bold.py line 11-15); on the page rows each letter of a page counts by itself, with its own depth. No reader, no real letter.
the test page: the two look rows paint fixed CT layers whatever depth was drawn, so they are measured in the four layers where their frozen table is brightest (OWN); the filed formula's number is printed beside.
Two extra checks (skeptic): r5pagefew's painted tiles are among its 400; the look rows differ from r5page inside every letter."""
import sys, os, json, hashlib, time; s, k0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); spent = sys.argv[4:] == ['spent']; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
(spent and 100000 <= k0 and k0 + n <= 100150) or (not spent and 900000 <= k0 and k0 + n <= 901200) or sys.exit('draws outside the filed ranges'); md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); N = DM.dv; R = ('r5parent', 'r5page', 'r5ink', 'r5blank', 'r5pagefew', 'r5ink139')
def own(v, s):          # the four neighbouring layers with the largest sum of the table's brightness curve d
    T = json.load(open(json.load(open(json.load(open(f'{H}/VERSION_{v}.json'))['dials'][s]))['dials']['Ci']['tab'])); i = int(np.argmax([sum(T['d'][q:q + 4]) for q in range(14)])); return list(range(i, i + 4))
def score(E, Z=None):
    r = []
    for e in E:
        L = [(e['ID'] == t[0], t[0] % 2 == 1, t[4]) for t in e['letters']] if 'letters' in e else [(np.asarray(e['Ka'], bool), True, e['s']), (np.asarray(e['Kb'], bool), False, e['sb'])]
        for K, first, d in L: u, o = (e['ua'], e['ub']) if first else (e['ub'], e['ua']); z = Z or [q for q in range(int(d) - 1, int(d) + 3) if 0 <= q < 17]; r.append(np.abs(np.asarray(u, float)[z][:, K] - np.asarray(o, float)[z][:, K]).mean() if d >= 0 else 0.)
    return np.array(r)
if __name__ == '__main__':
    for v in R:          # the dials the VERSION files pin, nothing else
        V = json.load(open(f'{H}/VERSION_{v}.json')); (V['dv_md5'] == md(N.__file__) and V['dials_md5'][s] == md(V['dials'][s])) or sys.exit(f'{v}: md5')
    P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r5parent.json'); print(f'{s} dv.py {md(N.__file__)}; draws {k0} to {k0 + n - 1}' + (' (SPENT: a preview, no T0 number)' if spent else ''), flush=True)
    for v in R:
        d = json.load(open(json.load(open(f'{H}/VERSION_{v}.json'))['dials'][s]))['dials']; N.install(P.pool, P.ink, P.px, P.X15, dict(N.OFF, **{q: w for q, w in d.items() if q in N.OFF})); t = time.time(); E = [P.pair(k, j) for k in range(k0, k0 + n) for j in (0, 1)]; Z = own(v, s) if d.get('Ci') else None
        w = lambda r: f'{r.mean():.2f} grey (bar 2.0), {100 * (r >= .5).mean():.0f} % of {len(r)} letters at .5 or more (bar 90): {"PASS" if r.mean() >= 2 and (r >= .5).mean() >= .9 else "MISS"}'
        print(f'PRESENT {s} {v}: {w(score(E, Z))}' + (f' [layers {Z[0]}-{Z[3]}, FILED_R5_PRESENT.md]; the filed formula beside: {w(score(E))}' if Z else '') + f'; {time.time() - t:.0f} s', flush=True)
        if v == 'r5page': G = [(e['ID'], e['ua'], e['ub']) for e in E]
        if d.get('Ci'): m = [bool(((e['ua'] if t[0] % 2 else e['ub'])[:, e['ID'] == t[0]] != (u if t[0] % 2 else b)[:, e['ID'] == t[0]]).any()) for e, (I, u, b) in zip(E, G) for t in e['letters']]; same = all(np.array_equal(e['ID'], I) for e, (I, _, _) in zip(E, G)); print(f'CHECK {s} {v}: the look differs from r5page in {sum(m)} of {len(m)} letters, same pages {same}:', 'PASS' if all(m) and same else 'FAIL', flush=True)
        if v == 'r5pagefew': T = {N.page_tile(np.random.default_rng([N.DSEED, 5, int(P.sm), j]), N.MODS['Pg'], d['Pg']).tobytes() for j in range(d['Pg']['reuse'])}; q = sum(e['ID0'].tobytes() in T for e in E); print(f'CHECK {s} r5pagefew: {q} of {len(E)} painted tiles are among the {len(T)} fixed ones:', 'PASS' if q == len(E) else 'FAIL', flush=True)
        del E
    print(f'{s} DONE present', flush=True)
