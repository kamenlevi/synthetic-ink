"""lab proximity shared loaders: scores (read-only, md5-checked), letter metadata, read_mix.est re-implemented byte-for-byte in logic."""
import json, hashlib, numpy as np
T = 'LABS/first_painters/data/teach'
FILES = {'MB': (f'{T}/MR2CPU_scores.npz', '30f3bff40ca86d4fdcf75c5863535829'), 'RH': (f'{T}/RHCPU_scores.npz', '884737542f4100bbd9a96e27332cddd8'),
         'RQ': (f'{T}/case3/CASE3CPU_scores.npz', '906be021c7c264b572b552a0dbcb41b4')}
SEEDS, DEC, APART = (511, 512, 513, 514), ('PHerc0139', 'PHerc0500P2'), 'PHerc0814'
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def load_it(arm):
    f, h = FILES[arm]; assert md5(f) == h, f'{f} md5 changed'; S = json.loads(str(np.load(f)['S']))['SINGLE']
    fl = lambda x: np.nan if x is None else float(x)
    return np.array([[fl(q[0]) - fl(q[1]) for q in S[f'T3__{arm}__0B__s{s}']] for s in SEEDS])   # seeds x letters, INTACT = letter - mean NEAR
def load_meta(p='LABS/proximity/letters_meta.json'):
    J = json.load(open(p)); L = J['letters']; return J, np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]), np.array([e['n'] for e in L])
def est(val, place, nb=4000):
    """read_mix.est (cd485b4b): place mean of seed-mean letter values, places weigh sqrt(letters); 4000 redraws of seeds AND places, rng 59"""
    pl, g = np.unique(place, return_inverse=True); rng = np.random.default_rng(59); nl = np.bincount(g, minlength=len(pl))
    f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(pl)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    v = f(np.nanmean(val, 0), np.ones(len(pl))); B = [f(np.nanmean(val[rng.integers(0, len(val), len(val))], 0), np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl))) for _ in range(nb)]
    lo, hi = np.percentile(B, [2.5, 97.5]); return float(v), float(lo), float(hi), len(pl)
