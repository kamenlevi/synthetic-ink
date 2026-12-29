"""
SO painted as now | SL the same pieces drawn by size (inside a strength class the chance goes with (ink px)^2) | SD as SO with V2's soft edge | SLD both.
SOFT EDGE (the checker's catch, 17:42: dials V2 as a whole also changed strength and depth): the laws deliver the paint exactly as in SO; inside the outline nothing changes, voxel for voxel. Outside it, within the painted halo, the paint is replaced by the letter's own mean depth profile at its RIM (the last 3 px inside), falling in a straight line to 0 at L px (V2.json's h and L; L drawn per use). From the rim and not from the whole inside: real ink weakens towards its outline and goes on without a step (EDGE_FREE.txt: .19 deep inside, .15 at the rim, .15 at 0-4 px); starting at the inside's mean made a bright ring around the letter. V2's strength, depth and spread are not used.
Every arm makes the same random draws in the same order (which class, position in the class list, crop, flips), so a seed's arms differ only in the list (SL) or in the voxels (SD). A use the laws can't paint is redrawn in every arm alike. Labels, outlines, bare spots and blank crops are SO's.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, screen2d as S; A, M = S.A, S.M
ARMS = dict(SO=(0, 0), SL=(1, 0), SD=(0, 1), SLD=(1, 1)); SEEDS = {'0B': (51, 52, 53, 54), '1B': (61, 62, 63, 64)}; POWER = 2; V2 = '389b632c04c7b681a8009713cf0ca376'; _pool, _code = M.pool_of, S.code
class Ink(M.Ink):
    def __init__(s, d, c, data, D, *a):
        super().__init__(d, c, data, D, *a); import items3; P = items3.cg5.Pack(data, int(c[0]), 'train'); s.K = [np.packbits(items3.outline(P, r)[0]) for r in s.I]; e = os.environ['LE_DIALS']; assert A.md5f(f'{e}/V2.json') == V2, 'REFUSED: other dials'; s.V = json.load(open(f'{e}/V2.json'))
        s.plain = s.by; px_ = (s.lab == 1).sum((1, 2)).astype(float); s.sized = [np.sort(np.random.default_rng(77).permutation(b)) for b in s.by]; s.sized = [np.repeat(b, np.maximum(np.round(px_[b] ** POWER / (px_[b] ** POWER).sum() * 400000), 1).astype(int)) for b in s.sized]; s.dial = False
    def arm(s, a): z, e = ARMS[a]; s.by = s.sized if z else s.plain; s.dial = bool(e)
    def use(s, r, mix, cm):
        i, e, k, f = super().use(r, mix, cm)
        if s.dial: e = s.soft(i, e, np.random.default_rng([2716, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)]))   # a stream of its own: r itself is only looked at, never advanced
        return i, e, k, f
    def soft(s, i, e, r):
        g = s.V['G'][f'{s.m} {s.sc[i]}']; l = float(np.clip(g['L'] + g['Ls'] * r.standard_normal(), 4, 26)); m, k = (np.unpackbits(q[i]).reshape(160, 160).astype(bool) for q in (s.M, s.K)); d = cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5)[m]; o = d > 0; w = cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5)[m]; w = (w > 0) & (w <= 3); e = np.array(e, np.float32)
        e[:, o] = (1 - g['h']) * e[:, o] + g['h'] * e[:, w].mean(1)[:, None] * np.clip(1 - d[o] / l, 0, 1); return e
def pool_of(a2, px, D, TU, W, arm, seed, ink): ink.arm(arm); return _pool(a2, px, D, TU, W, 'SO', seed, ink)
def code(): return _code() | {f: A.md5f(f'{H}/{f}') for f in ('screen_le.py',)} | {'V2.json': V2}
def patch(): S.ARMS, S.SEEDS, S.code = {a: None for a in ARMS}, SEEDS, code; M.Ink, M.pool_of = Ink, pool_of; cv2.setNumThreads(1)
if __name__ == '__main__': patch(); S.main()
