"""How many of our 240 generator windows / bank letters survive the test rules §5 for generators: own surface < 1 % within 4 vox of DEV windows, TEST windows, reserve (segments, and alternatively not at all). Geometry only; READERWORK8's lists, TUNERS's winleak.py. Forward direction, then both directions for DEV / TEST windows."""
import sys, json, numpy as np; sys.path.insert(0, 'LABS/TUNERS/code'); from winleak import Leak
S = 'LABS/first_painters/'; A = 'LABS/READERWORK'; W = json.load(open(f'{S}/data/cgen4/pack_v1/MANIFEST.json'))['windows']; SPL = {s['seg']: s['sample'] for s in json.load(open(f'{A}/ds/SPLIT.json'))['segments']}
FT = json.load(open('DISK/prizes_renders/READERWORK8/devdata/FETCH_DEV.json')); DEV = [(r['seg'], y, x) for r in FT for y, x in r['wins']]; TE = []
for f in 'AB':
    for l in open(f'{A}/ds/TEST_WINDOWS_{f}.txt'): n, y, x = l.split(); TE.append((n[3:].rsplit('_W', 1)[0].split('_')[-1][:14], int(y), int(x)))
RES = {s for v in json.load(open(f'{A}/ds/LIST_b0c.json'))['reserved'].values() for s in v}; L = {sc: Leak(sc) for sc in ('PHerc0139', 'PHerc0814', 'PHerc0500P2')}; I = json.load(open(json.load(open(f'{S}/code/proxy/cfg_tp_NULL.json'))['bank'] + '/INDEX.json'))['items']
def sh(a, T): sc = SPL[a[0]]; T = [t for t in T if SPL.get(t if isinstance(t, str) else t[0]) == sc]; return float(np.nan_to_num(L[sc].share(a, T))) if T else 0.
k = lambda w: (w['seg'], w['y0'], w['x0']); t = {}
for w in W: a = k(w); t[w['win']] = dict(DEV=max(sh(a, DEV), max([sh(e, [a]) for e in DEV if SPL[e[0]] == w['sample']] or [0])), TEST=max(sh(a, TE), max([sh(e, [a]) for e in TE if SPL.get(e[0]) == w['sample'] and e[0] in L[w['sample']].segs] or [0])), RES=sh(a, RES))
cnt = lambda T: {b: sum(q['strength'] == b and q['win'] in T for q in I) for b in ('faint', 'mid', 'strong')}; print('windows overlapping', {r: sum(v[r] >= .01 for v in t.values()) for r in ('DEV', 'TEST', 'RES')})
for nm, rs in (('DEV + TEST + reserve', ('DEV', 'TEST', 'RES')), ('DEV + TEST only', ('DEV', 'TEST'))): K = {w for w, v in t.items() if max(v[r] for r in rs) < .01}; print(f'kept, clean of {nm}: {len(K)} windows', cnt(K), 'by scroll', {s: sum(w['win'] in K for w in W if w['sample'] == s) for s in L})
json.dump(t, open(f'{S}/data/V5_SUPPLY.json', 'w'))
