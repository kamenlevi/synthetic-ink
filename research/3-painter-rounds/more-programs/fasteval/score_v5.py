"""lab fasteval score_v5.py: score_v4.py b434afd7 (imported UNCHANGED, with score_v3.py and probe.py) with ONE change, the judge 2026-12-21 15:25:50 option A: DVA4's repeat in P1 is seed 513 instead of 512. FU5 and T1R0 keep 512.
It reads only if the seed-513 trace shows that every differing batch is a traced near tie (all_pass), or that none differs; otherwise it stops, because P1 would then have NO WORD for DVA4. Three repeats, the bar of .02 and all else are V4's.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score_v4 as W, inspect, json
V, Q = W.V, W.Q; Q.md5f(W.__file__) == 'b434afd71b66115274206d1a63f3edce' or Q.stop('score_v4.py is not the checked b434afd7')
rep_seed = lambda a: 513 if a == 'DVA4' else Q.REPSEED; Q.rep_seed = rep_seed
def sub(s, a, b): s.count(a) == 1 or Q.stop(f'not found once: {a}'); return s.replace(a, b)
exec(sub(sub(W.S, W.OLD, W.NEW), "(a + '@2', a, REPSEED)", "(a + '@2', a, rep_seed(a))"), Q.__dict__); exec(sub(inspect.getsource(V.logs), '[(a, Q.REPSEED) for a, _ in Q.REPS]', '[(a, Q.rep_seed(a)) for a, _ in Q.REPS]'), V.__dict__)
def trace():
    f = f'{Q.ME}/trace/DVA4_513.json'; J = json.load(open(f)); (J['stream'], J['seed']) == ('DVA4', 513) or Q.stop('another trace'); ok = not J['differing'] or J['all_pass']; print('TRACE of DVA4 seed 513:', f, Q.md5f(f), 'differing batches', J['differing'], 'all traced near ties' if ok else 'NOT all traced'); return ok
def check(): print('P1 repeats:', {a: (Q.SEEDC, rep_seed(a)) for a, _ in Q.REPS}); return trace()
def score(go, out): t = open(go).read() if os.path.exists(go) else ''; Q.md5f(os.path.abspath(__file__)) in t or Q.stop("the GO file does not hold score_v5.py's md5"); check() or Q.stop('P1 has NO WORD for DVA4 (the judge 15:25:50): ask the judge'); W.score(go, out)
if __name__ == '__main__': c = (sys.argv + [''])[1]; sys.exit(0 if check() else 1) if c == 'check' else score(*sys.argv[2:4]) if c == 'score' else Q.stop(__doc__)
