"""lab fasteval score_v4.py: DRAFT, runs only under an the judge test rules on PROPOSAL_V4_BATCHLOG.md. score_v3.py cb4426dc and probe.py cbdbe6de are imported UNCHANGED; ONE condition in the read changes, the batch-log refusal:
an arm made by the DIVERSE painter (DVA1, DVA4, DVA8, DVB4) may have at most ALLOW = 4 of its 200 batches that differ from its training log. Every other logged arm must match on all 200, as before. Bars, orders, ties and the word are V3's.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score_v3 as V, inspect, glob
Q = V.Q; np = Q.np; Q.md5f(V.ME) == 'cb4426dcb25527559f3682d413ce47df' or Q.stop('score_v3.py is not the checked cb4426dc')
DIV, ALLOW = ('DVA1', 'DVA4', 'DVA8', 'DVB4'), 4; allowed = lambda n: ALLOW if n.split('@')[0] in DIV else 0
OLD = "bool(q['logged']) and (q['match'][2] or q['match'][:2].sum() != N)"; NEW = "bool(q['logged']) and (q['match'][2] > allowed_other(n) or q['match'].sum() != N)"
S = inspect.getsource(Q.cmd_score); S.count(OLD) == 1 or Q.stop('the refusal line is not where it was'); Q.allowed_other = allowed; exec(S.replace(OLD, NEW), Q.__dict__)
def batches():
    for f in sorted(glob.glob(f'{Q.BIG}/M_*.npz')):
        n = os.path.basename(f)[2:-8]; q = np.load(Q.pinned(f)); m = q['match']; ok = not bool(q['logged']) or m[2] <= allowed(n) and m.sum() == Q.N == int(q['n']); print(os.path.basename(f), 'equal, near, OTHER:', m.tolist() if bool(q['logged']) else 'no log', 'allowed OTHER', allowed(n), 'OK' if ok else 'REFUSED')
def score(go, out): t = open(go).read() if os.path.exists(go) else ''; Q.md5f(os.path.abspath(__file__)) in t or Q.stop("the GO file does not hold score_v4.py's md5"); V.score(go, out)
if __name__ == '__main__': c = (sys.argv + [''])[1]; batches() if c == 'batches' else score(*sys.argv[2:4]) if c == 'score' else Q.stop(__doc__)
