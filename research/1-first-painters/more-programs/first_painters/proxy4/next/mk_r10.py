"""R10 for Round 2 ((260) 1; (264) 2 c9cf7295, the painter lab's rule accepted 22:22): R10 = the first 10 of C_PUBF_M's 40 sample letters (file order) permuted by
"""
import json, sys, hashlib, os
import numpy as np
src, out = sys.argv[1:3]; os.path.exists(out) and sys.exit('REFUSED: output exists'); md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(src) == '961b7e800153699b4f2927e23072c677' or sys.exit('REFUSED: not C_PUBF_M 961b7e80')
L = json.load(open(src))['sample']['letters']; len(L) == 40 or sys.exit('REFUSED: not 40 letters')
p = np.random.default_rng(int(hashlib.md5(b'PUBF-C-M|R10').hexdigest(), 16)).permutation(40); idx = [int(i) for i in p[:10]]
json.dump(dict(rule="(264) 2: first 10 of C_PUBF_M's 40 letters permuted by default_rng(int(md5('PUBF-C-M|R10'), 16))", source=dict(file=src, md5=md5f(src)), index_in_40=idx, letters=[L[i] for i in idx],
               places=sorted({str(L[i].get('place')) for i in idx}), code=md5f(os.path.abspath(__file__))), open(out, 'w'), indent=1)
print('R10', idx, 'places', sorted({str(L[i].get('place')) for i in idx}), out, md5f(out))
