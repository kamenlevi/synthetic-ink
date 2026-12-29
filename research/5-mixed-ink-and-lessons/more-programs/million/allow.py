"""lab million allow.py: which windows may give ink, bare papyrus, ground or outlines for made letters. By name only; opens no scan and no label.
Rule: half P4A (PLACES_P4.tsv, names, both md5-pinned), EVEN place by lab argusft's rule md5(place + 'V4FIT'), listed, and not one of the checker's 38 windows of the kept band (the judge 22 Dec 13:32:31). WITH_ODD=1 is only for a day when the judge says so.
"""
import hashlib, os
LB = 'LABS/'; PL = f'{LB}/p4build/PLACES_P4.tsv'; BAND = 'LABS/checks/work/ext2/loop88_band.txt'; OUT = f'{LB}/million/out/ALLOWED_P4A.txt'
md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
odd = lambda c: int(hashlib.md5((c + 'V4FIT').encode()).hexdigest(), 16) % 2 == 1


def table():
    assert md(PL) == '0b05447fad2f04f44fe859b41484cbfc' and md(BAND) == '3b5433900b370606c2363fbafbc58b4b', 'a list has changed'
    L = [l.split('\t') for l in open(PL).read().splitlines()]; return L[0], [dict(zip(L[0], r)) for r in L[1:]], set(open(BAND).read().split())


def allowed():
    h, R, band = table(); assert len(band) == 38; k = [c for c in ('win', 'window') if c in h][0]; p = [c for c in ('place', 'comp') if c in h][0]; s = [c for c in ('half', 'side', 'cell') if c in h][0]
    return {r[k] for r in R if r[s] == 'P4A' and not odd(r[p]) and r[k] not in band}


if __name__ == '__main__':
    import numpy as np
    A = allowed(); h, R, band = table(); z = np.load(f'{LB}/million/out/BANK_P4A.npz', mmap_mode='r'); W = z['wins'].astype(str).tolist(); G = [w for w in W if w in A]; pl = dict(zip(W, z['place'].astype(str)))
    n = {}; [n.__setitem__(l.split('\t')[2], n.get(l.split('\t')[2], np.zeros(2, int)) + (1, int(l.split('\t')[6]))) for l in open(f'{LB}/million/out/BANK_P4A.tsv').read().splitlines()[1:]]
    f = lambda S: (len(S), *np.sum([n.get(w, (0, 0)) for w in S], 0).tolist()) if S else (0, 0, 0)
    print('columns', h, '| in P4A even without the band', len(A)); print('windows, marks, px: my bank', f(W), '| of these in the band', f([w for w in W if w in band]), '| allowed', f(G)); shared = {pl[w] for w in W if w in band} & {pl[w] for w in G}; print('places both in the band and among the allowed', len(shared), f([w for w in G if pl[w] in shared]))
    e = np.load(f'{LB}/endless/BANK_P4.npz', mmap_mode='r'); w = e['win'].astype(str); print("lab endless's cuts", len(w), 'from allowed windows', int(np.isin(w, G).sum()), 'in the band', int(np.isin(w, list(band)).sum()))
    open(OUT, 'w').write('\n'.join(sorted(G)) + '\n'); print(OUT, md(OUT))
