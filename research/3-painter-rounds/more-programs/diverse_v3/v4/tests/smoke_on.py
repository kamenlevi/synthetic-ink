"""smoke_on.py SIDE: v4 painter ON (Ro 1.0) against OFF on SPENT draws k 100000-100039: does it run, same donors / turns / spots, are letters painted? Counts only; no outline or ink statistic, no crop saved. Views on odd (reserved) hosts are dropped first."""
import sys, os, csv, hashlib; s = sys.argv[1]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
pl = {r['win']: r['place'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: w in pl and int(hashlib.md5((pl[w] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
P = DM.Painter(s, f'{H}/dials/DIALS_{s}_v2off.json'); E = {}
for v in ('v2off', 'v4ro1'):
    P.Don, P.dmd5 = DM.DR.load_dials(f'{H}/dials/DIALS_{s}_{v}.json', False, DM.DR.CELLS[P.cell]['side']); P.set('D'); E[v] = [P.pair(k, i) for k in range(100000, 100040) for i in (0, 1)]
c = dict(pairs=0, odd_dropped=0, same_host=0, same_donors=0, same_turns=0, same_Ka=0, painted_ON=0, painted_OFF=0, letter_in_label=0, paint_outside_reach=0)
for o, n in zip(E['v2off'], E['v4ro1']):
    if not (even(str(o['w'])) and even(str(n['w']))): c['odd_dropped'] += 1; continue
    c['pairs'] += 1; d, e = o['dv'], n['dv']; c['same_host'] += str(o['w']) == str(n['w']); c['same_donors'] += (int(d['ia']), int(d['jb'])) == (int(e['ia']), int(e['jb'])); c['same_turns'] += (d['tra'], d['trb']) == (e['tra'], e['trb']); c['same_Ka'] += np.array_equal(o['Ka'], n['Ka'])
    for nm, x in (('OFF', o), ('ON', n)): c['painted_' + nm] += int((np.asarray(x['ua']).astype(int) != np.asarray(x['B']).astype(int)).any()) + int((np.asarray(x['ub']).astype(int) != np.asarray(x['B']).astype(int)).any())
    c['letter_in_label'] += int((np.asarray(n['Ka'], bool) & ~np.asarray(n['ea'], bool)).sum() == 0)
print(s, c, 'dv', DM.md5f(DM.dv.__file__), flush=True)
