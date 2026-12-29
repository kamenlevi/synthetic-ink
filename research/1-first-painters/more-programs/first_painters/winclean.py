"""Which of our 240 TRAIN windows share papyrus across our splits (the judge the test rulesa; geometry only). Input: TUNERS's WINHITS_<scroll>.npz (overlap_win.py ab70ff9e: up to 4000 seeded points
per 1024-px grid window, hits within 4 vox of every other segment, dense surfaces). A window is CLEAN against a set iff < 1 % of its points have a hit in a window of that set (union over the set).
"""
import sys, json, hashlib, numpy as np
S = 'LABS/first_painters/'; HD, OUT = sys.argv[1:3]; W = {w['win']: w for w in json.load(open(f'{S}/data/cgen4/pack_v1/MANIFEST.json'))['windows']}; H = {}; md = {}
for sid in ('0139', '0814', '0P2'):
    p = f"{HD}/WINHITS_{'00P2' if sid == '0P2' else sid}.npz"; md[p] = hashlib.md5(open(p, 'rb').read()).hexdigest(); z = np.load(p); segs = [str(s) for s in z['segs']]; C = z['cells']
    H[sid] = dict(id={(segs[a], int(y), int(x)): i for i, (a, y, x) in enumerate(C)}, seg=np.array([segs[a] for a in C[:, 0]]), npt=z['npt'], hits=z['hits'][np.argsort(z['hits'][:, 0], kind='stable')])
    H[sid]['st'] = np.searchsorted(H[sid]['hits'][:, 0], np.arange(len(C) + 1))
key = lambda w: next(k for k in H if W[w]['sample'].endswith(k)); cid = {w: H[key(w)]['id'].get((W[w]['seg'], W[w]['y0'], W[w]['x0'])) for w in W}; miss = [w for w in W if cid[w] is None]
def share(w, S_, how='win'):
    """share of window w's surface points within 4 vox of the union of the set"""
    h = H[key(w)]; i = cid[w]; q = h['hits'][h['st'][i]:h['st'][i + 1]]
    if not len(q): return 0.
    m = np.isin(q[:, 2], [cid[x] for x in S_ if key(x) == key(w) and cid[x] is not None]) if how == 'win' else np.isin(h['seg'][q[:, 2]], list({W[x]['seg'] for x in S_}))
    return len(np.unique(q[m, 1])) / max(int(h['npt'][i]), 1)
if __name__ == '__main__':
    print('windows', len(W), 'not on the grid', miss); F = {f: [w for w in W if W[w]['fold'] == f] for f in (0, 1)}; out = dict(hits_md5=md, missing=miss, cgen={}, proxy={})
    I = [q for q in json.load(open(f"{json.load(open(f'{S}/code/proxy/cfg_tp_NULL.json'))['bank'].replace('twin_pm', 'twin_pm')}/INDEX.json"))['items']]
    for how in ('win', 'seg'):
        for f in (0, 1):
            sh = {w: share(w, F[f], how) for w in F[1 - f] if w not in miss}; cl = {w for w, v in sh.items() if v < .01}; out['cgen'][f'model{f}_{how}'] = sh
            n = {b: [sum(q['strength'] == b and q['win'] in T for q in I) for T in (set(sh), cl)] for b in ('faint', 'mid', 'strong')}; print(f'cgen model {f} (paints fold {1 - f}), against training {how}: clean windows {len(cl)} / {len(sh)}; letters all -> clean', n)
        for c, q in json.load(open(f'{S}/data/proxy/SPLIT_cgen4.json'))['cells'].items():
            te, pl = [w for w in W if W[w]['seg'] in q['test_segs'] and w not in miss], [w for w in W if W[w]['seg'] in q['plant_segs']]; ge = [w for w in W if W[w]['seg'] in q['gen_segs']]
            a = {w: share(w, pl, how) for w in te}; g = {w: share(w, ge, how) for w in te}; out['proxy'][f'{c}_{how}'] = dict(test_vs_plant=a, test_vs_gen=g); print(f'  proxy {c} {how}: test windows {len(te)}, clean vs planting {sum(v < .01 for v in a.values())}, clean vs planting and generator {sum(a[w] < .01 and g[w] < .01 for w in te)}')
    json.dump(out, open(OUT, 'w'))
