"""made-up scores and properties only: plants a letter-only slope on FINE_H1 (+) and a texture-only slope on MID_H2 (same in letter and placebo),
and checks lines() words FINE_H1 untagged, MID_H2 tagged NOT SHOWN BEYOND BARE PAPYRUS. Real EF_PROPS / EF_GRAD are linked (already read); no real score is read."""
import os, sys, json, numpy as np, tempfile
H = 'LABS/halo'; sys.path.insert(0, H); sys.argv = ['x']; import halo
T = tempfile.mkdtemp(dir=f'{H}/test'); EF, OUT = f'{T}/ef', f'{T}/out'; os.makedirs(EF); os.makedirs(OUT)
for f in ['EF_PROPS.npz'] + [f'EF_GRAD__T3__RP__1B__s{s}.npz' for s in (131, 132, 133, 134)]: os.symlink(f'{halo.EF}/{f}', f'{EF}/{f}')
halo.EF, halo.OUT, halo.CHECKED = EF, OUT, __file__; halo.pins = lambda: None; z, K = halo.E.load_props(type('A', (), dict(out=EF))); n = len(K); r = np.random.default_rng(1)
X = r.normal(size=(n, 10)); XP = r.normal(size=(n, 10)); i1, i2 = halo.PN.index('FINE_H1'), halo.PN.index('MID_H2')
code = halo.E.md5f(halo.__file__)
np.savez(f'{OUT}/HALO_PROPS.npz', X=X, XP=XP, names=np.array(halo.PN), npx=np.zeros((n, 4, 5), int), nbink=np.zeros((n, 4), int), stroke=r.normal(size=(n, 2)), meta=json.dumps(dict(code=code)))
for c, names in ((0, [f'EF_SCORE__T3__RP__1B__s{s}' for s in (131, 132, 133, 134)]), (1, [f'H1_SCORE__{m}' for m in halo.C1])):
    for nm in names:
        S = r.normal(0, .05, size=(n, 4)); S[:, 0] += .03 + .03 * X[:, i1] + .03 * X[:, i2]; S[:, 1] += .03 * XP[:, i2]          # letter: +FINE_H1 +MID_H2; placebo (NEAR 1): +MID_H2 only
        np.savez(f'{EF if c == 0 else OUT}/{nm}.npz', X=S, meta=json.dumps(dict(code=halo.EFREE_MD5 + 'x' if c == 0 else code, props=halo.PROPS_MD5)))
halo.NB = 400; halo.lines(None)
