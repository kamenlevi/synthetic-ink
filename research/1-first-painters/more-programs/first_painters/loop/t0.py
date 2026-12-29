"""the painter lab loop/t0.py: T0 SANITY of one painter: broken or not. It ranks nothing and opens no real letter's score. Exit 0 = clean, 1 = broken; every check is printed.
(1) VERSION json, dv.py and both dials files are as pinned; (2) every identity log (OFF = the parent, byte for byte; the lab's own checks; ';' between files) has a PASS line and no FAIL; a line saying BROKEN is printed for people to read;
(3) both PAINT files load without pickles, hold >= 500 crops of uint8, every letter mask non-empty, only EVEN places, only the right half, none of the 108 donor-exposed windows, one crop a (k, pair, view);
(4) the paint is there: letter px minus bare px in the same crop, mean over crops, is more than 3 standard errors above 0.
"""
import csv, hashlib, json, os, re, sys
import numpy as np
F = 'LABS/first_painters/'; md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0; ok = []
def chk(name, x, more=''): ok.append(bool(x)); print('ok    ' if x else 'BROKEN', name, more, flush=True)
def main(ver, vm, ident, pa, pb):
    V = json.load(open(ver)); chk('version file', md5f(ver) == vm); chk('dv.py', md5f(V['dir'] + '/dv.py') == V['dv_md5']); [chk('dials ' + s, md5f(V['dials'][s]) == V['dials_md5'][s]) for s in 'AB']
    for f in ident.split(';'):
        t = open(f).read() if os.path.exists(f) else ''; p, x = len(re.findall(r'\bPASS\b', t)), len(re.findall(r'\bFAIL\b', t)); chk('identity log', p > 0 and x == 0, f'{f} PASS {p} FAIL {x}'); [print('   to read:', l[:200]) for l in t.split('\n') if 'BROKEN' in l]
    half = {r['win']: r['half'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}
    donors = {l.split()[1] for l in open(DONORS).read().splitlines()[1:]}
    for h, f in (('P4A', pa), ('P4B', pb)):
        z = np.load(f, allow_pickle=False); X, K, B, w, p = z['X'], z['K'], z['bare'], z['win'].astype(str), z['place'].astype(str); n = len(X); key = set(zip(z['k'].tolist(), z['pair'].tolist(), z['view'].tolist()))
        chk(f'{h} crops', n >= 500 and X.dtype == np.uint8 and len(K) == len(B) == len(w) == n, f'{n}'); chk(f'{h} no empty letter mask', K.reshape(n, -1).any(1).all()); chk(f'{h} even places only', all(map(even, set(p)))); chk(f'{h} right half', {half.get(x) for x in set(w)} == {h}); chk(f'{h} none of the 108', not set(w) & donors, f'{len(donors)} listed'); chk(f'{h} no crop twice', len(key) == n)
        d = np.array([X[i][:, K[i]].mean() - X[i][:, B[i]].mean() for i in range(n) if B[i].sum() > 50]); t = d.mean() / (d.std(ddof=1) / len(d) ** .5); chk(f'{h} paint is there', t > 3, f'mean {d.mean():+.2f} grey levels, {t:.1f} standard errors, {len(d)} crops')
    print('T0', 'CLEAN' if all(ok) else 'BROKEN', f'{sum(ok)} / {len(ok)}'); sys.exit(0 if all(ok) else 1)
DONORS = f'{F}/data/teach/paris4/r3/paint/DONOR108_IN_OLD_TESTS.tsv'
if __name__ == '__main__': main(*sys.argv[1:]) if len(sys.argv) == 6 else sys.exit(__doc__)
