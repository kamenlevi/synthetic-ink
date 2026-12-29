"""copies the answers, labels and counts of the two closed counts to the T9 and compares every file's md5; deletes nothing"""
import os, shutil, hashlib, json
S = 'LABS/ownink'; D = 'DISK/Prizes/OWNINK/ANSWERS_24DEC'; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); L = {}
for a in ('nt', 'nt2'):
    F = [f'{a}/r/{f}' for f in sorted(os.listdir(f'{S}/{a}/r'))] + [f'{a}/{f}' for f in sorted(os.listdir(f'{S}/{a}')) if f.endswith(('_l.npy', '_k.npy', '.npz', '.json', '.txt'))]
    for f in F: shutil.copyfile(f'{S}/{f}', f'{D}/{f}'); L[f] = md(f'{S}/{f}'); assert md(f'{D}/{f}') == L[f], f
json.dump(L, open(f'{D}/MD5.json', 'w'), indent=0); json.dump(L, open(f'{S}/ANSWERS_MD5.json', 'w'), indent=0); print('COPIED AND EQUAL', len(L), 'files', round(sum(os.path.getsize(f'{D}/{f}') for f in L) / 1e9, 2), 'GB')
