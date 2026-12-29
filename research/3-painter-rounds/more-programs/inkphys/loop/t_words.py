"""words_final.py on made-up words: every guard, every direction; and no combination ever adds a word"""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import words_final as W
R, N, C = 'REACHED', 'NOT REACHED', 'CANNOT TELL'; ins = {k: 'INSIDE' for k in W.CELLS if ' cnn ' in k}; g = lambda w, c, m, cm=ins, fm='CLOSED': W.guard(w, c, m, cm, fm)[0]; c1, c2, f = 'P4A cnn crop', 'P4B cnn window', 'P4A gbm crop'; ok = []
ok += [g(R, c1, .484) == C, g(R, c1, .485) == R, g(N, c1, .484) == N, g(N, c1, .516) == C, g(N, c1, .515) == N, g(R, c1, .516) == R, g(R, f, .484) == C, g(N, f, .516) == C]
ok += [g(R, c1, .5, ins | {c1: 'BELOW'}) == C, g(N, c1, .5, ins | {c1: 'BELOW'}) == N, g(R, c2, .5, ins | {c1: 'BELOW'}) == R, g(R, c2, .5, ins | {c1: 'ABOVE'}) == C, g(N, c2, .5, ins | {c1: 'ABOVE'}) == C, g(R, f, .5, ins | {c1: 'ABOVE'}) == R, g(N, f, .5, ins, 'MASK-CONFOUNDED') == C, g(R, c1, .5, ins, 'MASK-CONFOUNDED') == R]
a = {k: R for k in W.CELLS}; ok += [W.target(a) == R, W.target(a | {c1: C}) == C, W.target(a | {c1: N}) == N, W.target({k: x for k, x in a.items() if ' cnn ' not in k}) == C]
ok += [W.better('BETTER', {'x': 5.0}) == ('BETTER', []), W.better('BETTER', {'x': 5.1}) == ('NOT SHOWN', ['x']), W.better('NOT SHOWN', {'x': 0.})[0] == 'NOT SHOWN', W.better('WORSE SOMEWHERE', {'x': 9.})[0] == 'WORSE SOMEWHERE']
add = 0
for ws in itertools.product((R, N, C), repeat=3):
    for ms in itertools.product((.48, .5, .52), repeat=3):
        for cw in ('INSIDE', 'ABOVE', 'BELOW'):
            for fm in ('CLOSED', 'x'):
                b = a | dict(zip((c1, c2, f), ws)); q = {k: g(w, k, dict(zip((c1, c2, f), ms)).get(k, .5), ins | {c1: cw}, fm) for k, w in b.items()}; add += any(q[k] not in (b[k], C) for k in b) or W.target(q) not in (W.target(b), C)
print(len(ok), 'cases', sum(ok), 'right; words added over all combinations:', add); print('TEST', 'PASS' if all(ok) and not add else 'FAIL', [i for i, x in enumerate(ok) if not x])
