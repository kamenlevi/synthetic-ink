"""test_words3.py: kill3.py's words against kill2.py's on MADE-UP scores laid on half P4A's places (design half; labels only). Nothing of half P4B is opened. kill3 = kill2 + Amendment 3 in the reading half."""
import sys, re, inspect; sys.path.insert(0, 'LABS/scale128/code'); import kill2 as A, kill3 as K, numpy as np; ok = []
def say(t, c): ok.append(bool(c)); print('PASS' if c else 'FAIL', t, flush=True)
E = K.clear('B'); n = len(E['i']); al = (511, 512, 513)
def world(have, add, seed=8):
    r = np.random.default_rng(seed); Z = dict(place=E['place'], seg=E['seg'], win=E['win'], px=np.full(n, 900), pxf=np.full(n, 900)); b, c = r.normal(0, 1, n), r.normal(0, 1, n)
    for a in K.ARMS:
        for s in al:
            g = add.get(a, 0) + r.normal(0, .02); q = {'letter': b + 1 + g + r.normal(0, .3, n), 'near': c + r.normal(0, .3, n), 'paint': b + 1 + add.get(a, 0) * 3 + r.normal(0, .3, n), 'far': c + r.normal(0, .3, n)}
            if s in have.get(a, ()): Z |= {f'{a}|{s}|{k}': v for k, v in q.items()}
    return Z
def run(M, Z): L = []; o = M.words(Z, say=lambda *x: L.append(' '.join(map(str, x))), B=400); return o, L
up = dict(S132=.3, D1=.1, D8=.4, D132=.6, H132=.9); every = {a: al for a in K.ARMS}; four = {a: al for a in ('BASE', 'S132', 'D8', 'D132')}
a, b = run(A, world(every, up)), run(K, world(every, up)); say('all seven readers: every number and word is kill2.py\'s', a[0].keys() == b[0].keys() and all(a[0][k] == b[0][k] for k in a[0]))
a, b = run(A, world({**four, 'H132': al}, up)), run(K, world({**four, 'H132': al}, up)); say('without S1 and D1: words A and B are kill2.py\'s', all(a[0][k] == b[0][k] for k in 'AB')); q = ('H132', 'D132'); say('... and the rung is as wide as with five rungs, wider than before', b[0][q][0][0] == a[0][q][0][0] and b[0][q][0][1] > a[0][q][0][1]); say('... and the two lost rungs are named NOT TRAINED', sum('NOT TRAINED' in l for l in b[1]) == 2)
Z = world({**four, 'H132': (512, 513)}, up); a, b = run(A, Z), run(K, Z); say('H132 at 512 and 513 only: words A and B are kill2.py\'s', all(a[0][k] == b[0][k] for k in 'AB')); say('... its rung is printed with TWO STARTS', any('H132 - D132' in l and 'TWO STARTS (512 and 513)' in l for l in b[1])); say('... and the three starts are back afterwards', K.STARTS == al)
keep = A.STARTS; A.STARTS = (512, 513); arms = ['BASE', 'S132', 'D8', 'D132', 'H132']; V, R, U = A.table(Z, 'letter', 'near', 'px', '', arms, lambda *x: None, B=400); w = A.gap(V, R, 'H132', 'D132', A.pooled(V, arms), arms, U, 5); A.STARTS = keep; say('... equal to kill2.py\'s own functions run on those two starts, share of five', np.allclose(w, b[0][q][0], atol=1e-12))
b = run(K, world(four, up)); say('H132 nowhere: NOT TRAINED, three rungs named so', b[0][q] == (None, 'NOT TRAINED') and sum('NOT TRAINED' in l for l in b[1]) == 3); b = run(K, world({**four, 'H132': (512,)}, up)); say('H132 at one start: NOT TRAINED', b[0][q] == (None, 'NOT TRAINED'))
same = [f for f, v in vars(A).items() if inspect.isfunction(v) and v.__module__ == 'kill2' and f in vars(K) and inspect.getsource(v) != inspect.getsource(vars(K)[f])]; say(f'functions that differ from kill2.py: {same}', set(same) == {'cmd_score', 'words'}); cl = [f for f, v in vars(A).items() if inspect.isclass(v) and v.__module__ == 'kill2' and inspect.getsource(v) != inspect.getsource(vars(K)[f])]; say('no class differs', not cl)
print('\n'.join(l for l in run(K, Z)[1] if re.search('rung|WORD|control|NOT TR|TWO', l))); print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(not all(ok))
