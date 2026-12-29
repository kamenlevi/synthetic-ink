"""empty_letters2.py SIDE: replaces part (b) of identity_v7.py, which called a painter BROKEN if any painted letter changed no pixel. ONE build, spent draws k 400000-400399 (painted and used in round 0; empty letters never counted on them), even places only, v4ro1 and v6apart (old) and the three v7 candidates in turn. Nothing graded or saved, no real letter opened.
Per painter PASS needs: (1) every strength is finite; (2) on every letter's own px the painted crop = the bare crop + the logged paint, rounded and clipped, so the paint asked for is the paint delivered; (3) a letter with no changed px has less than half a grey level of paint everywhere on it (or no surface);
(4) view a: the strength = the old law's draw of the SOURCE letter (ink.use, recorded) x the papyrus ratio, recomputed here without the outline: donor and weights have no part in it;
(5) THE BAR, set by the judge (BOARD 2026-12-21 14:52:36, through the lead) AFTER the first counts were seen (k 100000-100099: side B all versions, side A up to v7wt), and written here before this file first ran: per side, a v7 candidate's share of empty letters is not above the larger of v4ro1's and v6apart's by more than chance.
Test: one-sided Fisher exact, candidate against the old painter with the larger share, FAIL at p < .05. It is applied 6 times (3 candidates, 2 sides), so a chance FAIL somewhere is possible; a FAIL stands and goes to the judge, no second try."""
import sys, os, csv, json, hashlib; s = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np; from scipy.stats import fisher_exact
v7 = DM.dv; os.path.dirname(os.path.abspath(v7.__file__)) == H or sys.exit('wrong dv.py')
pl = {r['win']: r['place'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: w in pl and int(hashlib.md5((pl[w] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
P = DM.Painter(s, f'{H}/dials/DIALS_{s}_v4ro1.json'); D4 = dict(P.Don); ink, X = P.ink, P.X15; cg = lambda nm: json.load(open(f'{H}/dials/DIALS_{s}_{nm}.json'))['dials']; USE, use0 = [], ink.use; OLD = {}
def use(*q, **k): o = use0(*q, **k); USE.append((int(o[0]), X.F_FE3 * float(np.asarray(o[1], np.float64).sum(0).mean()) / X.KREF_H)); return o          # pass-through recorder: no draw added
ink.use = use
for nm, d in (('v4ro1', D4), ('v6apart', dict(D4, Ct=1, Nb=2)), ('v7new', cg('v7new')), ('v7wt', cg('v7wt')), ('v7turn', cg('v7turn'))):
    v7.install(P.pool, ink, P.px, X, dict(v7.OFF, **d)); n = empty = neg = faint = 0; bad = [0, 0, 0, 0]; nosurf = 0; who = []
    for k in range(400000, 400400):
        for i in (0, 1):
            USE.clear(); e = P.pair(k, i)
            if not even(str(e['w'])): continue
            q = e['dv']; B = np.asarray(e['B']).astype(np.float64); rat = ink.iqr[str(e['w'])] / ink.iqr[ink.w[e['i']]] if str(e['w']) != str(ink.w[e['i']]) else 1.; bad[3] += not any(j == e['i'] and abs(v * rat - q['ka']) <= 1e-6 * max(1, abs(v)) for j, v in USE)
            for vw, K, u, Da, sf, kk in (('a', e['Ka'], e['ua'], e['Ea'], e['s'], q['ka']), ('b', e['Kb'], e['ub'], e['Eb'], e['sb'], q['kb'])):
                K = np.asarray(K, bool); u = np.asarray(u).astype(np.float64); Da = np.asarray(Da); n += 1; nosurf += sf < 0; bad[0] += not np.isfinite(kk); bad[1] += not np.array_equal(u[:, K], np.clip(np.rint(B[:, K] + Da[:, K]), 0, 255)); em = not (u != B).any(); empty += em and sf >= 0
                bad[2] += em and sf >= 0 and np.abs(Da[:, K]).max() > .5; neg += kk < 0; faint += abs(kk) < .05
                if em and sf >= 0: who.append(f'{k}/{i}{vw} {kk:+.3f}')
    if nm in ('v4ro1', 'v6apart'): OLD[nm] = (empty, n); bar, txt = True, 'old painter, no bar'
    else: o = max(OLD, key=lambda q: OLD[q][0] / OLD[q][1]); x, m = OLD[o]; p = float(fisher_exact([[empty, n - empty], [x, m - x]], alternative='greater')[1]); bar = p >= .05; txt = f'bar: against {o} {x} of {m}, one-sided Fisher p {p:.3f}'
    print(f'{s} {nm}: {n} letters; strength not finite {bad[0]}, painted px not as asked {bad[1]}, empty with real paint {bad[2]}, view a strength not the old law\'s {bad[3]} | empty letters {empty} ({100 * empty / n:.1f} %), |strength| < .05: {faint}, strength below 0 (letter painted darker): {neg}, no surface {nosurf} |', txt, '|', 'PASS' if n > 0 and not any(bad) and bar else 'FAIL', '| empty:', ', '.join(who), flush=True)
print(f'{s} CHECK DONE', flush=True)
