"""made.py (lab ownink, 24 Dec 2026): one stroke of made ink with the real mark, on bare papyrus scanned like PHerc 0139 (9.36 um, 113 keV). Code of INKPHYSICS pinned in made/code (ink.py, loosen.py, face2.py, kernel.py, recipe SPEC_R7.json).
  lay(V, outline, dose, rng, kind='both', side=1) -> V2, inked
V uint8 [layers, h, w], 0 = no data, the sheet's written face near layer 7.5 of the 17 (as the atra9 packs store it); outline bool [h, w], ONE stroke; dose 1 = as real ink of 0139 measures, 1/3 = a third of film and slide alike; rng numpy Generator.
kind  'both'  light film (mass 5 to 20 by lot) on a loosened surface   'film'  the film alone   'slide'  the loosened surface alone, no matter
      'moved' the same slide moved aside by 9 px, no matter: THE NOUGHT, as strong, follows nothing   'film+moved'  film on that
V2 differs from V only within REACH px of the outline. inked [h, w] uint8: 1 = to be called ink (2 px or more inside, face found, something was laid), 0 = untouched papyrus, 255 = unknown (the rim, and px of the outline where nothing could be laid).
MARGIN: 24 px of papyrus round the outline give the full answer (the fibres' forecast looks that far); less works, but the forecast at the rim is poorer."""
import os, sys, json; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/code'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2, ink, face2; cv2.setNumThreads(1)
_r = json.load(open(f'{HERE}/code/SPEC_R7.json'))['stranger']; REC = {k: tuple(x) if isinstance(x, list) else x for k, x in _r[0].items()}; SHIFT = _r[1]['shift']; NONE = dict(mass=0., massrange=(), plate=0., platep=1.); LIGHT = (5., 20.)
SHARE = .32          # of the forecast height under the light film at dose 1. lab mark2's the test page by the greys 4 and 5 px beneath: .32 [.10, .53]; taken because lab breakink's test H (458 strokes, 238 windows, 24 Dec) excludes .15, .30 and .45 alike: on lab mark's ruler .30 isn't excluded (.68 where real ink has .78 [.65, .92]), on faces brightness can't move no dose comes near enough (.96, real ink .87 [.82, .93])
ALONE = .62          # the same without film: near .60 [.48, .72], deep .64 [.44, .75]
REACH = 14
def edt(m): return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def lay(V, outline, dose, rng, kind='both', side=1, share=None):
    m = np.asarray(outline, bool); f, _ = face2.half(V, 78., side=side); found = np.isfinite(f); f = (f + side * SHIFT).astype(np.float32); q = {}; film = kind in ('both', 'film', 'film+moved'); s = share if share is not None else SHARE if film else ALONE
    q.update(dict(massrange=LIGHT, strength=float(dose)) if film else NONE); q.update(dict(loose=float(s * dose)) if kind != 'film' and s else {}); q.update(dict(looseroll=9) if 'moved' in kind else {})
    d, _, _ = ink.change(V, m.astype(np.float32), dict(REC, side=side, **q), int(rng.integers(2 ** 31)), f=f); V2 = np.where(V > 0, np.where(np.abs(d) < .02, V, np.clip(np.rint(V + d), 1, 255)), 0).astype(np.uint8)
    far = edt(~m) > REACH; V2[:, far] = V[:, far]; ch = (V2 != V).any(0); laid = ch & (cv2.blur(ch.astype(np.float32), (5, 5)) > .5); o = np.where(edt(~m) <= 3, 255, 0).astype(np.uint8); o[(V2 != V).any(0) & ~m] = 255; o[m] = np.where((edt(m) >= 2) & found & laid, 1, 255)[m]; return V2, o
def test():
    """known answers; run it where you use the function"""
    r = np.random.default_rng(0); n = 176; y, x = np.indices((n, n)); g = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s); h = 8.5 + g(r.standard_normal((n, n)), 2) * 4; z = np.arange(17)[:, None, None]; V = np.where((z > h - 6) & (z < h), 120., 45.) + np.stack([g(r.standard_normal((n, n)), 1.5) * 25 for _ in range(17)]); V = np.clip(np.stack([g(v, .7) for v in V]), 1, 255).astype(np.uint8); m = np.zeros((n, n), bool); m[60:110, 66:100] = True; bad = 0
    def say(t, ok): nonlocal bad; bad += not ok; print('PASS' if ok else 'FAIL', t)
    for k in ('both', 'film', 'slide', 'moved', 'film+moved'):
        W, o = lay(V, m, 1., np.random.default_rng(5), k); W2, _ = lay(V, m, 1., np.random.default_rng(5), k); w, _ = lay(V, m, 1 / 3, np.random.default_rng(5), k); c = lambda A: np.abs(A.astype(int) - V)[:, m].mean(); far = edt(~m) > REACH; say(f'{k}: same lot, same stroke; {c(W):.2f} grey a px at dose 1, {c(w):.2f} at a third; nothing over {REACH} px outside; {(o == 1).sum()} of {m.sum()} px called ink', (W == W2).all() and c(w) < .6 * c(W) and c(w) > 0 and (W[:, far] == V[:, far]).all() and (W[:, o == 0] == V[:, o == 0]).all() and (o == 1).sum() > .4 * m.sum())          # not all of it: a cracked film has lost a third of its plates, and a slide of a few hundredths of a layer changes no grey
    say('dose 0 changes nothing', (lay(V, m, 0., np.random.default_rng(5), 'slide')[0] == V).all()); H = V.copy(); H[:, 80:90] = 0; say('px without data stay so', (lay(H, m, 1., np.random.default_rng(5))[0][:, 80:90] == 0).all()); W, o = lay(V[::-1], m, 1., np.random.default_rng(5), 'film', side=-1); print('RED LINES', bad)
    return bad
if __name__ == '__main__': sys.exit(1 if test() else 0)
