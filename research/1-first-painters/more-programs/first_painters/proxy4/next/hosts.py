""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, f'{H}/..']; import a3data as A, items3, main4so as M; pack, split, root, d = sys.argv[1:5]; cg5, px, a2, run = A.frozen(); J = json.load(open(f'{d}/LETTERS.json'))['letters']; O = {}
import numpy as np
for c in A.CELLS:
    D = A.Data(pack, int(c[0])); ink = M.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); P = items3.cg5.Pack(pack, int(c[0]), 'train'); r0 = np.random.default_rng([56, A.CELLS.index(c)]); first = {}
    for i in r0.permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
    for x in J:
        if x['f'].startswith(c + '_'): r = ink.I[first[int(x['f'][3:8])]]; assert D.seg[P.names[r[3]]] == x['place']; O[x['id']] = [D.seg[P.names[r[6]]], P.names[r[6]], int(r[7]), int(r[8])]
assert len(O) == len(J); json.dump(O, open(f'{d}/HOSTS.json', 'w')); print(len(O), 'letters; bare spot on the same place as the letter:', round(np.mean([O[x['id']][0] == x['place'] for x in J]), 3))
