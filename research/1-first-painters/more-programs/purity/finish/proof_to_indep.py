"""lab finish, report-only: run the independent check (indep59.py: independent, NOT blind; see its docstring) on proof3d's own PROOF__*.npz folders, for the letters
EVERY cell reads (proof3d's READS: set SEL is read by 0B, 1A and 1B). That is (90)'s LIST_ea1-only line ('33 windows only, ...').
The pooled line, where 1A / 1B also read the other half's letters, needs proof3d's extension to cells that read different letters; indep59 does NOT cover it.
Format only, from proof3d.py fddc56d9 (no formula is taken from it):
- VER = (own, target, ownfill, tgtfill, tgtink);
- INK AWAY FROM PLACE = tgtink - tgtfill;
- file name PROOF__T3__<arm>__<cell>__s<seed>.npz;
- fields X, letter, b, comp, set.
Written for the checker, who may open the real step-2 files. lab finish ran it only on its own dry copies.
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import indep59 as I
VER = ('own', 'target', 'ownfill', 'tgtfill', 'tgtink'); SET = 'SEL'
def load(d):
    """-> {cell:seed: {letter id: (paste, seam, place, class)}} for the SEL letters"""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, 'PROOF__T3__*.npz'))):
        m = re.fullmatch(r'PROOF__T3__(\w+?)__(\w+?)__s(\d+)\.npz', os.path.basename(f)); assert m, f'unexpected file name {f}'
        Q = np.load(f, allow_pickle=False); k = Q['set'].astype(str) == SET; X = Q['X']
        out[f'{m.group(2)}:{int(m.group(3))}'] = {str(l): (float(X[VER.index('tgtink'), i]), float(X[VER.index('tgtfill'), i]), str(c), int(b)) for i, (l, c, b) in enumerate(zip(Q['letter'], Q['comp'], Q['b'])) if k[i]}
    assert out, f'no PROOF__ files in {d}'; return out
def build(rp, xs):
    R, P = load(rp), load(xs); assert sorted(R) == sorted(P), f'P and R readers are not paired by cell:seed: R {sorted(R)} P {sorted(P)}'
    L = sorted(next(iter(R.values()))); assert all(sorted(v) == L for v in list(R.values()) + list(P.values())), 'not every reader scored every SEL letter'
    ref = next(iter(R.values())); keys = sorted(R)
    assert all(v[l][2:] == ref[l][2:] for v in list(R.values()) + list(P.values()) for l in L), 'place / class of a letter differs between readers'
    A = lambda G, j: np.array([[G[k][l][j] for l in L] for k in keys])
    return dict(letter=np.array(L), place=np.array([ref[l][2] for l in L]), cls=np.array([ref[l][3] for l in L]), scroll=np.array(['PHerc0814'] * len(L)),
                R_key=np.array(keys), P_key=np.array(keys), R_paste=A(R, 0), R_seam=A(R, 1), P_paste=A(P, 0), P_seam=A(P, 1))
if __name__ == '__main__':
    Z = build(sys.argv[1], sys.argv[2]); O = I.lines(Z); f = lambda r: f'{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]'
    print(f"independent check (indep59.py: independent, not blind; closed-form place part runs up to ~2 % narrow at ~6 effective places, so near a word boundary read proof3d) on {len(Z['letter'])} SEL letters, {len(set(Z['place'].tolist()))} places ({O['R']['me']:.2f} effective), readers {list(Z['R_key'])}")
    for nm, lab in (('R', 'R (real-ink readers)'), ('P', 'P (paint readers)'), ('T', 'P - .8 R'), ('D', 'P - R')): print(f"  {lab:22s} ADDC {f(O[nm]['ADDC'])} | ADD {f(O[nm]['ADD'])}")
    print(f"  power (same places hard / unrelated places), ADDC: {O['power']['ADDC'][0]:.3f} / {O['power']['ADDC'][1]:.3f}")
    if len(sys.argv) > 3:
        J = json.load(open(sys.argv[3])); s = [k for k in J['parity'] if k != 'pooled']
        print(f"  proof3d RESULT, SEL-only line {s}: " + '; '.join(f"{k} {v[0]:+.4f} +- {v[1]:.4f}" for k, v in J['parity'].items() if k != 'pooled'))
        print("  (proof3d's R, P and pooled lines also hold the other-half letters, so they are NOT comparable with this SEL-only check)")
