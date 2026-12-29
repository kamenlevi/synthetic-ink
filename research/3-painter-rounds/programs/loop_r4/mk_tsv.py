"""mk_tsv.py: CANDIDATES_R4.tsv with the driver's exact columns (driver.py COLS); every file named must exist and the identity logs must be finished"""
import hashlib, os
H = 'LABS/loop_r4'; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); C = 'name round parent change version version_md5 identity paint k0 k1'.split()
R = [('r4sink', 'version 2 (DVA4)', 'BOLD B2: papyrus under the ink one layer deeper (Dz 1)', 'bold2', 'check'), ('r4fibre', 'version 2 (DVA4)', 'BOLD B1: ink collects in the papyrus gaps (Gf 1)', 'bold', 'check'), ('r4real', 'version 2 (DVA4)', 'ladder top, a bound only: real patch, level and contrast matched (Rp real)', '.', 'identity_r4'),
     ('r4sham', 'version 2 (DVA4)', 'ladder bottom, a bound only: our ink on real outlines and matched bare patches (Rp sham)', '.', 'identity_r4'), ('r4prof', 'version 2 (DVA4)', 'ladder middle, a bound only: our ink with each real letter\'s strength and depth, matched patches (Rp prof)', '.', 'identity_r4'), ('r4soak', 'version 2 (DVA4)', 'same ink over 8 layers instead of 4 (Ap)', '.', 'identity_r4')]
o = ['\t'.join(C)]
for n, p, c, d, l in R:
    v = os.path.normpath(f'{H}/{d}/VERSION_{n}.json'); L = [os.path.normpath(f'{H}/{d}/logs/{l}_{s}.log') for s in 'AB']
    for f in L: t = open(f).read(); assert f'{f[-5]} DONE' in t and 'PASS' in t and 'FAIL' not in t and 'CHECK' not in t and 'Error' not in t, f
    o.append('\t'.join([n, 'r4', p, c, v, md(v), ';'.join(L), '-', '840000', '841200']))
open(f'{H}/CANDIDATES_R4_NOLADDER.tsv', 'w').write('\n'.join(q for q in o if q.split('\t')[0] not in ('r4real', 'r4sham', 'r4prof')) + '\n'); print(md(f'{H}/CANDIDATES_R4_NOLADDER.tsv'), 'without the ladder')
open(f'{H}/CANDIDATES_R4.tsv', 'w').write('\n'.join(o) + '\n'); print(md(f'{H}/CANDIDATES_R4.tsv'), len(R), 'candidates')
