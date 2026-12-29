"""Reverse-direction check (the checker 13:43). For every item window that is clean by its OWN share (< 1 %), the largest share of any single window of the other set whose surface lies within 4 voxels of it.
"""
import sys, json, hashlib; import numpy as np
S = 'LABS/first_painters/'; F = 'LABS/TUNERS'; sys.path[:0] = [f'{F}/code', f'{S}/code']; import winleak
P = f'{S}/data/WINCLEAN_1215.json'; assert hashlib.md5(open(P, 'rb').read()).hexdigest() == '92163d2e81c3f9f9e3df39e431e66d5a'; W = json.load(open(P)); L = {k: winleak.Leak(k) for k in ('0139', '0814', '00P2')}
M = {w['win']: w for w in json.load(open(f'{S}/data/cgen4/pack_v1/MANIFEST.json'))['windows']}; sc = lambda n: M[n]['sample'][-4:]; key = lambda n: (M[n]['seg'], M[n]['y0'], M[n]['x0']); cells = json.load(open(f'{S}/data/proxy/SPLIT_cgen4.json'))['cells']
def rev(n, other):
    """(largest share of one window of `other` lying on window n, that window)"""
    l = L[sc(n)]; j = l.id[key(n)]; best = (0., '')
    for m in other:
        if sc(m) != sc(n): continue
        i = l.id.get(key(m)); assert i is not None, m
        h = l.h[l.ptr[i]:l.ptr[i + 1]]; best = max(best, (len(np.unique(h[h[:, 2] == j, 1])) / max(int(l.npt[i]), 1), m))
    return best
out = {'own_share_file': '92163d2e81c3f9f9e3df39e431e66d5a', 'code': hashlib.md5(open(__file__, 'rb').read()).hexdigest(), 'cgen': {}, 'proxy': {}}
for g, k, own, oth in [('cgen', f'model{f}', W['cgen'][f'model{f}_win'], [n for n in M if M[n]['fold'] == f]) for f in (0, 1)] + [('proxy', c, W['proxy'][f'{c}_win']['test_vs_plant'], [n for n in M if M[n]['seg'] in q['plant_segs']]) for c, q in cells.items()]:
    cl = [n for n in own if own[n] < .01]; r = {n: rev(n, oth) for n in cl}; o = out[g][k] = {n: r[n][0] for n in cl}; bad = {n: (round(own[n], 4), round(r[n][0], 4), r[n][1]) for n in cl if r[n][0] >= .01}
    print(g, k, f'other set {len(oth)} windows | clean by own share {len(cl)} -> clean both ways {len(cl) - len(bad)} | dropped (own share, reverse share, by window):', bad)
json.dump(out, open(f'{S}/data/WINCLEAN_REV_1215.json', 'w'))
