"""Eligible bank components per bin for bank_rule any / strict, after the judge's own fold split (counts only). Per judge fold x cgen fold: the bank a window of that
"""
import sys, os, json, glob, random, collections; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, gen_cgen4 as g; from scipy import ndimage as ndi
S = g._S; FS = g.registry()['fold_of_segment']; B = ('faint', 'mid', 'strong'); EL = {}
def elig(d, n):
    if n not in EL:
        with np.load(f'{d}/{n}.npz') as z: m = np.pad(z['mask'], 2)
        e = ndi.distance_transform_edt(m); EL[n] = bool(m.sum() >= 150 and (m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20)
    return EL[n]
for tag, root, bk in [(t, r, b) for t in ('the painter lab-PC-dev3', 'the painter lab-R1-round5') for r, b in (('d1merged', 'c3all'), ('d1merged2', 'c3all_pm'))]:
    J = json.load(open(f'{S}/data/cbank/{bk}/INDEX.json')); d = J['npz_dir']; seg = {os.path.basename(os.path.dirname(w)): json.load(open(w))['seg'] for w in glob.glob(f'{S}/data/{root}/a8_*/win.json')}
    s = sorted(set(seg.values())); random.Random(f'READERWORK8-R1|{tag}').shuffle(s); F = {q: i % 2 for i, q in enumerate(s)}; it = [i for i in J['items'] if i['seg'] in F and elig(d, i['name'])]
    print(f'\n{tag}  {root} ({len(seg)} windows)  bank {bk}: eligible {len(it)}')
    for f in (0, 1):
        a = [i for i in it if F[i['seg']] == f]; c = lambda L: ' / '.join(str(sum(i['strength'] == b for i in L)) for b in B); ns = lambda L: len({i['seg'] for i in L if i['strength'] == 'strong'}); print(f'  judge fold {f}: any {c(a)} (strong from {ns(a)} segments)')
        for q in (0, 1):
            x = [i for i in a if FS[i['seg']] == q]; own = collections.Counter(i['win'] for i in x if i['strength'] == 'strong'); nw = sum(F[v] == f and FS[v] == q for v in seg.values())
            print(f'     strict, windows of cgen fold {q} ({nw} windows): {c(x)} (strong from {ns(x)} segments; fewest left after dropping own window {sum(own.values()) - max(own.values(), default=0)})')
