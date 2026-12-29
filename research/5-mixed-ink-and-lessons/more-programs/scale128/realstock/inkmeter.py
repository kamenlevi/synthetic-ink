import json, sys, re; sys.path.insert(0, 'TMP'); from zmeta import *; from concurrent.futures import ThreadPoolExecutor; from collections import defaultdict
C = json.load(open('cover.json')); PER = {1: 16., 4: (1024 * 9.362 / (128 * 16 * 2.4)) ** 2}
def one(c):
    p, k, _ = ls(f'{c[0]}/segments/{c[1]}/ink-detection/'); return {('t24' if 'new_canon' in a else 't1' if 'mrg20736' in a else 'x'): b for a, b in k if a.endswith('.tif')}
with ThreadPoolExecutor(8) as ex: T = list(ex.map(one, C))
R = [dict(sc=c[0], seg=c[1], win=c[4] / PER[c[3]], t24=t.get('t24', 0) / 1e6, t1=t.get('t1', 0) / 1e6) for c, t in zip(C, T)]; json.dump(R, open('inkmeter.json', 'w'))
P8 = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE'}
kit = json.load(open('LABS/scale128/kit/STORES_0.json'))['stores']; used = {k.split('_')[2] for k in kit}
def show(name, rows):
    w = sum(r['win'] for r in rows); a = [r for r in rows if r['t24']]; b = [r for r in rows if r['t1']]; print(f'{name:58s} {len(rows):3d} pieces {w:7.0f} windows of papyrus | ink-map MB per window: 2.4 um map {sum(r["t24"] for r in a) / max(sum(r["win"] for r in a), 1):.2f}, 1.1 um map {sum(r["t1"] for r in b) / max(sum(r["win"] for r in b), 1):.2f} ({len(b)} pieces)'); return w
p = [r for r in R if r['sc'] == 'PHercParis4']; tall = {}
for r in p:
    m = re.search(r'w(\d+)-(\d+)', r['seg'])
    if m and (m.group(0) not in tall or r['win'] > tall[m.group(0)]['win']): tall[m.group(0)] = r
show('Paris 4: the 8 hand-labelled pieces we use', [r for r in p if r['seg'][:14] in P8 and len(r['seg']) == 14]); show('Paris 4: every wrap once (PLACE to w129)', list(tall.values())); show('Paris 4: all 80', p)
for sc in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'):
    q = [r for r in R if r['sc'] == sc]; show(f'{sc}: pieces in today\'s pack', [r for r in q if r['seg'][:14] in used]); show(f'{sc}: other pieces', [r for r in q if r['seg'][:14] not in used])
print('\nper wrap group: windows, MB per window'); print('  '.join(f'{k}:{r["win"]:.0f}/{r["t24"] / r["win"]:.2f}' for k, r in sorted(tall.items())))
