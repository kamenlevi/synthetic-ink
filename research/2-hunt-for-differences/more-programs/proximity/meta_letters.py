"""lab proximity: per-letter metadata in the exact order of the painter lab's read_mix.letters (cd485b4b), read-only. Writes letters_meta.json."""
import sys, os, json, hashlib
N = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, N)
import numpy as np, read_mix as R
assert R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb'
S = 'LABS/first_painters/data'
P, L, C = R.letters(f'{S}/cgen5/pack', f'{S}/a3speed/kit_real_v3/SPLIT3.json', 'LABS/tiny/TINY_SHARES.json', False)
print('letters:', C, flush=True)
out = [dict(i=i, w=int(e['w']), n=e['n'], place=e['place'], scroll=str(e['scroll']), b=(None if not np.isfinite(e['b']) else float(e['b'])), own=list(e['own']), kshape=list(e['k'].shape), area=int(e['k'].sum())) for i, e in enumerate(L)]
json.dump(dict(counts=C, letters=out, read_mix=R.md5(R.__file__)), open(sys.argv[1], 'w'))
print('WROTE', sys.argv[1], len(out))
