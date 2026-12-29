"""lab diverse calib_pick.py: (281f) 2 + (281g) applied to calibration grades. For each candidate TAG: out/GRADE_<TAG>.json (dv_grade) + out/TABLE_<HALF>_<TAG>_U.json / _D.json (dv_table).
GRADED ROWS (D vs the training side's real band):
  - variety rows: clean / axial / share by word; noisy rows by R-N (ABOVE R-N = fail); zero-width rows by D SD <= 1.05 x U SD ((281g) 3), not counted as MATERIAL otherwise;
  - diversity near_copy / nn_median / distinct;
  - medians (area, box h, box w, stroke width) and area p5 / p50 / p95 for view a and view b, by the level rule;
  - every gradable TABLE v2.1 row (struct rows exact; 'checker cannot grade' and 'not graded' rows excluded).
ELIGIBLE: no graded row MATERIAL (or ABOVE R-N / ABOVE 1.05x U), and every row GREEN for U stays GREEN for D.
(281h) 1: a DOSE row (set by the kept strength law: depth o=, core dose, EDGE, grey at s+1, fall-off, dCV) on which U is MATERIAL or RED within 0.1 M of the MATERIAL line (U's excess beyond the band
  >= 0.9 M) does not count against eligibility if D's |D - real| / M <= U's + 0.5; such rows are listed (rule281h1).
(281h) 2: if no candidate has near_copy and nn_median both non-MATERIAL: eligible = near-copy GREEN, no other MATERIAL row (with 1), no lost GREEN, nn_median closer to real than U's;
  pick the smallest nn_median distance, ties by the smallest sum |d| / M.
(281i) 4: TOTAL EXCESS beyond the filed bars (nn_median excluded; it is ruled by (281h) 2): a lost GREEN -> M past the band edge; a MATERIAL row -> M past the MATERIAL line (the larger of the two
  if both); a zero-width row above its bar -> (D/U - 1.05) / 0.05; a (281h) 1 row that fails -> D's distance past U's + 0.5 M. Printed per candidate (excess); with --b-rule the pick is: near-copy GREEN,
  nn per (281h) 2, then the smallest total excess, ties within 0.25 by sum |d| / M.
ORDER (else): near-copy GREEN first; else (281g) 4: smallest near-copy, then among those within 0.01 of it the smallest sum |sim - real| / M over the graded rows with a band.
(281i) 5 (--v3): the DT candidates only; NN median non-MATERIAL and near-copy GREEN required, then the rules above (A: eligibility; B with --b-rule: total excess); none -> v3 unproven.
"""
import sys, json, hashlib, os
OUT = 'LABS/diverse_v3/v3b/out'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def edge(x, lo, hi, M): return max(lo - x, x - hi, 0.) / M if M else 0.
def excess(x):
    """(281i) 4: one row's excess beyond its filed bar, in the bar's unit"""
    if x['src'] == 'diversity' and x['row'] == 'nn_median': return 0.
    if x.get('ex'): return max(x['ex'], 0.)
    h = x.get('h1')
    if h: return max(h['D_dist'] - (h['U_dist'] + .5), 0.) + (max((x.get('edge') or 0.), 0.) if (x['u_green'] and not x['green']) else 0.)
    e = x.get('edge') or 0.; out = 0.
    if x['u_green'] and not x['green']: out = max(out, e)
    if x['bad']: out = max(out, e - 1.)
    return out
DOSE = ('depth o=', 'core dose', 'EDGE ', 'grey at s+1', 'fall-off', 'dCV')
def rows_of(tag, half):
    G = json.load(open(f'{OUT}/GRADE_{tag}.json')); TU = json.load(open(f'{OUT}/TABLE_{half}_{tag}_U.json')); TD = json.load(open(f'{OUT}/TABLE_{half}_{tag}_D.json')); R = []
    by = {}
    for r in G['rows']: by.setdefault(r['row'], {})[r['arm']] = r
    for nm, d in by.items():
        if 'D' not in d: continue
        r = d['D']; wu = d.get('U', {}).get('word', '')
        if r['kind'] == 'noisy':
            bad = r['word'].startswith('ABOVE') or 'ABOVE 1.05' in r['word']; ex = 0.
            if bad and 'ZERO-WIDTH' in r['word']: ex = (r['paint'] / d['U']['paint'] - 1.05) / .05
            elif bad and r.get('bound'): ex = (r['paint'] - r['bound']) / max(r['bound'], 1e-12)
            R.append(dict(src='variety', row=nm, word=r['word'], bad=bad, green=not bad, u_green=None, dist=None, ex=ex, ratio=(r['paint'] / d['U']['paint'] if 'ZERO-WIDTH' in r['word'] else None)))
        else:
            R.append(dict(src='variety', row=nm, word=r['word'], bad='MATERIAL' in r['word'] and 'cannot' not in r['word'], green=r['word'] == 'GREEN', u_green=wu == 'GREEN', dist=abs(r['paint'] - r['real']) / r['M'] if r['M'] else None, edge=edge(r['paint'], r['lo'], r['hi'], r['M'])))
    dv = {}
    for r in G['diversity']: dv.setdefault(r['stat'], {})[r['arm']] = r
    for st, d in dv.items():
        r = d['D']; M = .5 * (r['hi'] - r['lo']); R.append(dict(src='diversity', row=st, word=r['word'], bad='MATERIAL' in r['word'] and 'cannot' not in r['word'], green=r['word'] == 'GREEN', u_green=d['U']['word'] == 'GREEN', dist=abs(r['paint'] - r['real']) / M if M else None, paint=r['paint'], edge=edge(r['paint'], r['lo'], r['hi'], M)))
    md = {}
    for r in G['medians']: md.setdefault(r['row'], {})[r['arm']] = r
    for nm, d in md.items():
        r = d['D']; R.append(dict(src='median', row=nm, word=r['level_word'], bad=r['level_word'] == 'MATERIAL', green=r['level_word'] == 'GREEN', u_green=d['U']['level_word'] == 'GREEN', dist=abs(r['paint_p50'] - r['real_p50']) / r['M'] if r['M'] else None, edge=edge(r['paint_p50'], r['lo'], r['hi'], r['M'])))
    qd = {}
    for r in G.get('quantiles', []):
        if r['view'] in ('a', 'b'): qd.setdefault((r['row'], r['view']), {})[r['arm']] = r
    for (nm, vw), d in qd.items():
        r = d['D']; R.append(dict(src='quantile', row=f'{nm} view {vw}', word=r['word'], bad=r['word'] == 'MATERIAL', green=r['word'] == 'GREEN', u_green=d['U']['word'] == 'GREEN', dist=abs(r['paint'] - r['real']) / r['M'] if r['M'] else None, edge=edge(r['paint'], r['lo'], r['hi'], r['M'])))
    tu = {r['row']: r for r in TU['rows']}
    for r in TD['rows']:
        w = r['word']
        if w.startswith('not graded') or w.startswith('checker cannot') or w == 'n/a': continue
        u = tu.get(r['row'], {}); b = r.get('band'); dist = udist = uexc = None; bad = bool(r['material']); h1 = None
        if isinstance(b, list) and len(b) == 3 and r['paint'] is not None and b[2] != b[1]:
            M = .5 * (b[2] - b[1]); dist = abs(r['paint'] - b[0]) / M
            if u.get('paint') is not None: udist = abs(u['paint'] - b[0]) / M; uexc = max(b[1] - u['paint'], u['paint'] - b[2], 0) / M
            if r['row'].startswith(DOSE) and uexc is not None and (u.get('material') or uexc >= .9):
                h1 = dict(row=r['row'], U=u['paint'], D=r['paint'], real=b[0], lo=b[1], hi=b[2], M=M, U_dist=udist, D_dist=dist, U_material=bool(u.get('material')), D_material=bad, holds=dist <= udist + .5); bad = bad and not h1['holds']
        eg = edge(r['paint'], b[1], b[2], .5 * (b[2] - b[1])) if isinstance(b, list) and len(b) == 3 and r['paint'] is not None and b[2] != b[1] else None
        R.append(dict(src='table', row=r['row'], word=w + (' MATERIAL' if r['material'] else ''), bad=bad, green=w == 'GREEN', u_green=u.get('word') == 'GREEN', dist=dist, h1=h1, edge=eg))
    return R, G
def main():
    global BRULE, V3; a = sys.argv[1:]; BRULE = '--b-rule' in a; V3 = '--v3' in a; a = [x for x in a if x not in ('--b-rule', '--v3')]; half, tags = a[0], a[1:]; S = []
    for t in tags:
        R, G = rows_of(t, half); nc = [x for x in R if x['src'] == 'diversity' and x['row'] == 'near_copy'][0]; nn = [x for x in R if x['src'] == 'diversity' and x['row'] == 'nn_median'][0]
        nnU = [r for r in G['diversity'] if r['stat'] == 'nn_median' and r['arm'] == 'U'][0]; nnU_dist = abs(nnU['paint'] - nnU['real']) / (.5 * (nnU['hi'] - nnU['lo']))
        mat = [x['row'] for x in R if x['bad']]; lost = [x['row'] for x in R if x['u_green'] and not x['green']]; dist = sum(x['dist'] for x in R if x['dist'] is not None)
        S.append(dict(tag=t, dials=G['_meta']['dials_file'], eligible=not mat and not lost, material=mat, lost_green=lost, near_copy=nc['paint'], nc_green=nc['green'], nn=nn['paint'], nn_dist=nn['dist'], nn_bad=nn['bad'], nnU=nnU['paint'], nnU_dist=nnU_dist,
                      elig_h2=nc['green'] and not [m for m in mat if m != 'nn_median'] and not lost and nn['dist'] < nnU_dist, dist=dist, n_rows=len(R), red=[x['row'] for x in R if not x['green'] and not x['bad']], rule281h1=[x['h1'] for x in R if x.get('h1')], excess=sum(excess(x) for x in R), excess_rows={x['row']: round(excess(x), 3) for x in R if excess(x) > 0},
                      zero_width={x['row']: x['ratio'] for x in R if x.get('ratio') is not None}))
    for s in S: print(f"{s['tag']:14s} EXCESS {s['excess']:.2f} {s['excess_rows']} | elig {str(s['eligible']):5s} h2 {str(s['elig_h2']):5s} nc {s['near_copy']:.4f}{' GREEN' if s['nc_green'] else ''} nn {s['nn']:.4f} ({s['nn_dist']:.2f} M; U {s['nnU_dist']:.2f} M) dist {s['dist']:8.2f} rows {s['n_rows']} MATERIAL {s['material']} lost-GREEN {s['lost_green']}")
    E = [s for s in S if s['eligible']]; pick = None
    if V3:
        # (281i) 5 v3 pick: candidates are the DT settings only (tags with 'dt'); each must have NN median non-MATERIAL AND near-copy GREEN, then everything in (281f)-(281j):
        # side A: eligible (no MATERIAL row after (281h) 1, no lost GREEN), smallest sum |d| / M; side B (--b-rule): smallest total excess, ties within 0.25 by sum |d| / M
        C = [s for s in S if 'dt' in s['tag'] and s['nc_green'] and not s['nn_bad']]
        if BRULE: C = sorted(C, key=lambda s: s['excess']); m = C[0]['excess'] if C else 0; pick = min([s for s in C if s['excess'] <= m + .25], key=lambda s: s['dist']) if C else None; order = C
        else: C = sorted([s for s in C if s['eligible']], key=lambda s: s['dist']); pick = C[0] if C else None; order = C
        rule = '(281i) 5 v3: DT only; NN median non-MATERIAL and near-copy GREEN; then ' + ('(281i) 4 total excess' if BRULE else '(281f) 2 eligibility with (281h) 1, smallest sum |d| / M') + ('' if pick else ': NONE -> v3 unproven')
    elif BRULE and not E:
        E3 = [s for s in S if s['nc_green'] and not s['nn_bad'] or (s['nc_green'] and s['nn_dist'] < s['nnU_dist'])]; E3 = sorted(E3, key=lambda s: s['excess'])
        if E3: m = E3[0]['excess']; pick = min([s for s in E3 if s['excess'] <= m + .25], key=lambda s: s['dist']); order = E3; rule = '(281i) 4: near-copy GREEN, nn per (281h) 2, smallest total excess (ties within 0.25 by sum |d| / M)'
        else: rule = 'none eligible'; order = []
    elif E:
        G_ = [s for s in E if s['nc_green']]
        if G_: pick = min(G_, key=lambda s: s['dist']); rule = 'near-copy GREEN first, then smallest distance ((281f) 2)'
        else: m = min(s['near_copy'] for s in E); pick = min([s for s in E if s['near_copy'] <= m + .01], key=lambda s: s['dist']); rule = "no eligible near-copy GREEN: smallest near-copy, then smallest distance within 0.01 ((281g) 4)"
        order = sorted(E, key=lambda s: (not s['nc_green'], s['near_copy'] if not any(x['nc_green'] for x in E) else 0, s['dist']))
    elif not any(not s['nn_bad'] and 'near_copy' not in s['material'] for s in S) and any(s['elig_h2'] for s in S):
        E2 = sorted([s for s in S if s['elig_h2']], key=lambda s: (s['nn_dist'], s['dist'])); pick = E2[0]; order = E2
        rule = '(281h) 2: no candidate with near_copy and nn_median both non-MATERIAL; near-copy GREEN, no other MATERIAL, nn closer than U: smallest nn_median distance, ties by sum |d| / M'
    else: rule = 'none eligible'; order = []
    print('PICK', pick['tag'] if pick else None, '|', rule)
    f = f'{OUT}/CALIB_PICK_{tags[0]}.json'; json.dump(dict(half=half, candidates=S, pick=pick, rule=rule, order=[s['tag'] for s in order], code=md5f(os.path.abspath(__file__))), open(f, 'w'), indent=1); print(f, md5f(f))
BRULE = False; V3 = False
if __name__ == '__main__': main()
