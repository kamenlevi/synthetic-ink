"""lab tune: writes B's inputs for methodB.py wlmap/wltargets: per filed window (WINDOWS.json 8bd5PLACE_Ac) sv.npy = tune.read()'s V (17 x 448 x 448 uint8, blank px = 0, no flip: CHECKS C3 NORMAL),
"""
import os, sys, json, hashlib
sys.path.insert(0, 'LABS/tune0211'); import tune as T, numpy as np
H = 'LABS/tune0211'; D = f'{H}/stores_B'; os.makedirs(D); os.chmod(D, 0o700)
C = json.load(open(f'{H}/CHECKS.json')); R, bd = T.windows(f'{H}/WINDOWS.json'); C['windows_file'] == T.md5f(f'{H}/WINDOWS.json') and not C['flip'] or sys.exit('checks / windows mismatch'); L = []
for w in R['windows']:
    V, P = T.read(R, bd, w); n = w['name']; np.save(f'{D}/{n}_sv.npy', V); np.save(f'{D}/{n}_pap.npy', P)
    L.append('\t'.join([n, w['place3d'], f'{D}/{n}_sv.npy', f'{D}/{n}_pap.npy', f'{bd}/{n}.npy', '0']))
open(f'{H}/WINLIST_B.tsv', 'w').write('\n'.join(L) + '\n'); print(len(L), 'windows', T.md5f(f'{H}/WINLIST_B.tsv'))
