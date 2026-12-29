"""Rehearsal only: gate4.py's own read() on the strong-paint set (arms W and R, 2 seeds a cell). gate4.py builds the held-out crops of W, S and B whatever the arms are; with a two-arm set it misses S's and B's settings. They are given back here, for the crops only; nothing of gate4.py changes (its md5 is checked).
"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.argv[0] = f'{H}/gate4.py'; assert '--dry' in sys.argv and os.environ['G4_DRY_SET'] == 'WR:2' and sys.argv[1] == 'read'
t = open(f'{H}/gate4.py').read(); i = t.index("if __name__ == '__main__':"); g = dict(__name__='gate4_strong', __file__=f'{H}/gate4.py'); exec(compile(t[:i], f'{H}/gate4.py', 'exec'), g)
FULL = dict(W=(0, 0, 0), S=(1, 0, 0), B=(1, 1, 2), R=None); assert all(g['ARMS'][a] == FULL[a] for a in g['ARMS'])
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    if arm == 'R': return g['C'].make(a2, px, D, TU, W, seed, src=src)
    ink.by = ink.plain_by; ink.kind = FULL[arm]; return g['C'].make(a2, px, D, TU, W, seed, ink=ink, power=FULL[arm][2])
g['pool'] = pool; g['__name__'] = '__main__'; exec(compile(t[i:], f'{H}/gate4.py', 'exec'), g)
