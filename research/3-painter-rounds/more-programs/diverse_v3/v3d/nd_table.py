"""lab diverse nd_table.py: the v3-vs-v2 NON-DEGRADATION table (NIGHT_PLAN_1220 L1 b). Two candidates graded on the SAME draws from the SAME build (same U arm): V2 (the control, c2off) and V3.
Every D row of variety (clean / axial / share / noisy incl. zero-width), diversity, medians, area quantiles (views a / b) and TABLE v2.1 (graded rows with a band):
  v2 value, v3 value, real, band, word v2 -> v3, distance to real in M for each, toward / away.
FLAGS = (295) 2's three lines (the test rules 57842efd), v2 = A2 / B2 on the same draws:
  LOST_GREEN   : (1) the row is GREEN for v2 and not GREEN for v3;
  NEW_MATERIAL : (2) the row is RED (not GREEN, not MATERIAL) for v2 and MATERIAL for v3;
  MATERIAL_AWAY: (3) the row is MATERIAL for v2 and v3's distance to real exceeds v2's by more than 0.1 M.
  The TABLE dose rows set by the kept law (depth o=, core dose, EDGE, grey at s+1, fall-off, dCV) are listed apart (DOSE), as calib_pick does ((281h) 1); the VARIETY spread rows
  (R-N and (281g) 3 zero-width rows) are listed as SPREAD but COUNT (their status is ASK Q2). (skeptic SKEPTIC_V3_DIALS 3)
  A zero-width row already ABOVE 1.05x U for v2 is treated as MATERIAL with distance (D/U - 1.05) / 0.05 (as calib_pick), so line 3 applies to it (skeptic 4).
  A row present for v2 and missing for v3 is a flag (MISSING) (skeptic 8a).
VERDICT: NON-DEGRADED if no flag, else DEGRADED (rows listed; dose rows apart).
"""
import sys, json, hashlib, os
OUT = 'LABS/diverse_v3/v3d/out'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None
def rows(tag, half, out):
    G = json.load(open(f'{out}/GRADE_{tag}.json')); T = json.load(open(f'{out}/TABLE_{half}_{tag}_D.json')); TU = json.load(open(f'{out}/TABLE_{half}_{tag}_U.json')); R = {}
    U = {r['row']: r for r in G['rows'] if r['arm'] == 'U'}
    for r in G['rows']:
        if r['arm'] != 'D': continue
        zw = 'ZERO-WIDTH' in r['word'] or (r['kind'] == 'noisy' and r['M'] == 0)
        R[('variety', r['row'])] = dict(val=r['paint'], real=r['real'], lo=r['lo'], hi=r['hi'], M=r['M'], word=r['word'], kind=r['kind'], zw_ratio=(r['paint'] / U[r['row']]['paint'] if zw and U.get(r['row']) and U[r['row']]['paint'] else None))
        x = R[('variety', r['row'])]
        if x['zw_ratio'] is not None: x['val'], x['real'], x['M'], x['lo'], x['hi'] = (x['zw_ratio'] - 1.05) / .05, 0., 1., None, None      # zero-width: distance in (D/U - 1.05) / 0.05 units
    for r in G['diversity']:
        if r['arm'] == 'D': R[('diversity', r['stat'])] = dict(val=r['paint'], real=r['real'], lo=r['lo'], hi=r['hi'], M=.5 * (r['hi'] - r['lo']), word=r['word'])
    for r in G['medians']:
        if r['arm'] == 'D': R[('median', r['row'])] = dict(val=r['paint_p50'], real=r['real_p50'], lo=r['lo'], hi=r['hi'], M=r['M'], word=r['level_word'])
    for r in G.get('quantiles', []):
        if r['arm'] == 'D' and r['view'] in ('a', 'b'): R[('quantile', f"{r['row']} view {r['view']}")] = dict(val=r['paint'], real=r['real'], lo=r['lo'], hi=r['hi'], M=r['M'], word=r['word'])
    for r in T['rows']:
        w = r['word']; b = r.get('band')
        if w.startswith('not graded') or w.startswith('checker cannot') or w == 'n/a': continue
        if isinstance(b, list) and len(b) == 3 and num(r['paint']) is not None and b[2] != b[1]:
            R[('table', r['row'])] = dict(val=num(r['paint']), real=b[0], lo=b[1], hi=b[2], M=.5 * (b[2] - b[1]), word=w + (' MATERIAL' if str(r['material']) == 'True' else ''))
        else: R[('table', r['row'])] = dict(val=r['paint'], real=None, lo=None, hi=None, M=None, word=w + (' MATERIAL' if str(r['material']) == 'True' else ''))
    return R, dict(grade=md5f(f'{out}/GRADE_{tag}.json'), table_D=md5f(f'{out}/TABLE_{half}_{tag}_D.json'), dials=G['_meta'].get('dials_file'))
DOSE = ('depth o=', 'core dose', 'EDGE ', 'grey at s+1', 'fall-off', 'dCV')
def is_mat(w): return 'MATERIAL' in w and 'cannot' not in w and 'non-MATERIAL' not in w
def is_green(w): return w == 'GREEN' or ('WITHIN' in w and 'ABOVE' not in w) or w.startswith('within')        # incl. 'ZERO-WIDTH: WITHIN 1.05x U' and 'WITHIN R-N'
def main():
    a = sys.argv[1:]; half, t2, t3 = a[0], a[1], a[2]; out = os.environ.get('ND_OUT', OUT)
    R2, m2 = rows(t2, half, out); R3, m3 = rows(t3, half, out); L = []; flags = []
    for k in list(R2) + [k for k in R3 if k not in R2]:
        x, y = R2.get(k), R3.get(k)
        if not x or not y:
            L.append(dict(src=k[0], row=k[1], note='missing in ' + ('v3' if not y else 'v2')))
            if x and not y: flags.append(f'{k[1]}: MISSING')
            continue
        if x.get('zw_ratio') is not None:          # zero-width rows: signed excess over the bar (<= 0 = within)
            d2, d3 = max(x['val'], 0.), max(y['val'], 0.) if isinstance(y['val'], (int, float)) else None
        else:
          d2 = abs(x['val'] - x['real']) / x['M'] if x.get('M') and isinstance(x['val'], (int, float)) and x['real'] is not None else None
          d3 = abs(y['val'] - y['real']) / y['M'] if y.get('M') and isinstance(y['val'], (int, float)) and y['real'] is not None else None
        e = dict(src=k[0], row=k[1], v2=x['val'], v3=y['val'], real=x['real'], lo=x['lo'], hi=x['hi'], w2=x['word'], w3=y['word'], d2=d2, d3=d3,
                 toward=None if d2 is None or d3 is None else ('toward' if d3 < d2 - 1e-12 else 'same' if abs(d3 - d2) <= 1e-12 else 'away'), zw2=x.get('zw_ratio'), zw3=y.get('zw_ratio'), flags=[])
        if is_green(x['word']) and not is_green(y['word']): e['flags'].append('LOST_GREEN')
        mat2 = is_mat(x['word']) or (x.get('zw_ratio') is not None and 'ABOVE' in x['word'])
        if mat2 and (d2 is None or d3 is None or d3 > d2 + .1): e['flags'].append('MATERIAL_AWAY')
        if not is_green(x['word']) and not is_mat(x['word']) and is_mat(y['word']): e['flags'].append('NEW_MATERIAL')
        e['dose'] = k[0] == 'table' and e['row'].startswith(DOSE); e['spread'] = k[0] == 'variety' and (x.get('kind') == 'noisy')
        if e['flags']: flags.append(f"{'DOSE ' if e['dose'] else 'SPREAD ' if e['spread'] else ''}{k[1]}: {'+'.join(e['flags'])}")
        L.append(e)
    f = lambda v: '' if v is None else (f'{v:.4g}' if isinstance(v, (int, float)) else str(v)[:10])
    print(f'NON-DEGRADATION {half}: v2 = {t2} ({m2["dials"]}), v3 = {t3} ({m3["dials"]})')
    print(f"{'src':9s} {'row':44s} {'v2':>10s} {'v3':>10s} {'real':>10s} {'band':>22s} {'d2 M':>6s} {'d3 M':>6s} {'move':6s} {'word v2 -> v3':34s} flags")
    for e in L:
        if 'note' in e: print(f"{e['src']:9s} {e['row'][:44]:44s} {e['note']}"); continue
        print(f"{e['src']:9s} {e['row'][:44]:44s} {f(e['v2']):>10s} {f(e['v3']):>10s} {f(e['real']):>10s} {('[' + f(e['lo']) + ', ' + f(e['hi']) + ']') if e['lo'] is not None else '':>22s} {f(e['d2']):>6s} {f(e['d3']):>6s} {e['toward'] or '':6s} {(e['w2'] + ' -> ' + e['w3'])[:34]:34s} {' '.join(e['flags'])}"
              + (f"  zw D/U {e['zw2']:.3f} -> {e['zw3']:.3f}" if e['zw2'] is not None and e['zw3'] is not None else ''))
    verdict = 'NON-DEGRADED' if not flags else 'DEGRADED'; print('VERDICT', verdict, 'rows:', [x for x in flags if not x.startswith(('DOSE', 'SPREAD'))], '| SPREAD (variety R-N / zero-width, counted):', [x for x in flags if x.startswith('SPREAD')], '| DOSE (TABLE, listed apart):', [x for x in flags if x.startswith('DOSE')])
    fo = a[3] if len(a) > 3 else f'{out}/ND_{t3}_vs_{t2}.json'
    json.dump(dict(half=half, v2=dict(tag=t2, **m2), v3=dict(tag=t3, **m3), rows=L, flags=flags, verdict=verdict, code=md5f(os.path.abspath(__file__))), open(fo, 'w'), indent=1, default=str); print(fo, md5f(fo))
if __name__ == '__main__': main()
