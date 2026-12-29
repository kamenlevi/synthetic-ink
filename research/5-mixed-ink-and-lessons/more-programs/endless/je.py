"""je.py (lab endless, the test page): the judge of the teaching test. lab moveteach's jm.py 2ad9e30b does everything (imported, never edited): the same letters of half P4B, even places, the same score, table and intervals. Mine are the folder, the arms and the filed words.
"""
import os, sys, json; av = sys.argv[1:]; sys.path.insert(0, 'LABS/moveteach/code'); import numpy as np, jm as Q
MH = Q.H; H = 'LABS/endless'; Q.W.md5f(Q.__file__) == '2ad9e30b20f4701923d5e1d3b5c9a96d' or Q.stop('jm.py changed')
MINE, THEIRS = ('NONE', 'NEW551', 'NEWT551', 'MIX551'), ('OWN551', 'MNEW551'); CONTROL = dict(OWN551=1, NONE=-1); ASK = dict(teach=dict(NEW551=1, NONE=-1), paste=dict(NEW551=1, NEWT551=-1), moved=dict(NEW551=1, MNEW551=-1), adds=dict(MIX551=1, OWN551=-1)); STARTS = Q.STARTS; LEV = 1 - .05 / 3
code = lambda: '+'.join(Q.W.md5f(f'{H}/code/{f}.py') for f in ('je', 'teach'))


def go(what):
    """the judge's word and an the checker PASS, each with this file's md5"""
    f = f'{H}/GO_JUDGE.txt'; L = open(f).read().split('\n') if os.path.exists(f) else []; m = Q.W.md5f(f'{H}/code/je.py'); any('[the judge]' in l and what in l and m in l for l in L) and any('[the checker' in l and 'PASS' in l and 'HOLD' not in l and m in l for l in L) or Q.stop(f'GO_JUDGE.txt lacks a line for {what}')


def same(start):
    a, b = (json.load(open(f'{d}/NONE_p{start}.json')) for d in (f'{H}/big/E', f'{MH}/big/A')); return a['weights'] == b['weights'] and a['K'] == b['K']


def maps(start, arm, part, of):
    """my arms only; lab moveteach's maps of OWN551 and MNEW551 are taken as they are"""
    go('MAPS'); arm in MINE or Q.stop('not my arm'); os.path.exists(f'{MH}/out/READ.txt') or Q.stop("lab moveteach hasn't read yet"); Q.go = lambda w: None; Q.H = H; Q.BIG = f'{H}/big'; Q.mt = lambda: Q.W.md5f(f'{H}/code/teach.py'); Q.maps('E', start, arm, part, of)


def got(h, arm, n): Q.H = h; return np.stack([Q.got(arm, s, n) for s in STARTS])


def words(V, bs):
    c0 = Q.contrast(CONTROL, V, bs, .95); ok = c0[0] >= Q.STEP and c0[0] > c0[1]; c = {k: Q.contrast(v, V, bs, LEV) for k, v in ASK.items()}; up = lambda k: c[k][0] > c[k][1]
    w = dict(teach='LETTERS BUILT OUT OF REAL INK TEACH' if up('teach') and up('paste') else 'NOT SHOWN', paste='(needed for the word above)', moved='NEW OUTLINES BEAT MOVED LETTERS' if up('moved') else 'NEW OUTLINES ARE WORSE THAN MOVED LETTERS' if c['moved'][0] < -c['moved'][1] else 'NOT SHOWN', adds='THEY ADD TO REAL LETTERS' if up('adds') else 'THEY HARM BESIDE REAL LETTERS' if c['adds'][0] < -c['adds'][1] else 'NOT SHOWN')
    n = dict(teach='1  NEW551 - NONE', paste='1  NEW551 - NEWT551', moved='2  NEW551 - MNEW551', adds='3  MIX551 - OWN551'); return [('CONTROL OWN551 - NONE', *c0, 'THE TRAINER TEACHES' if ok else 'NO WORDS: TRAINER OR STEPS AT FAULT')] + [(n[k], *c[k], w[k] if ok else 'NO WORD') for k in ASK]


def read():
    go('READ'); f = f'{H}/out/READ_TEACH.txt'; os.path.exists(f) and Q.stop('read already'); all(same(s) for s in STARTS) or Q.stop("my NONE isn't lab moveteach's: their arms can't stand beside mine"); E = Q.judged(); n = len(E['i']); S = {a: got(H, a, n) for a in MINE} | {a: got(MH, a, n) for a in THEIRS}; V, bs = Q.table(S, E)
    t = [f'READ of the teaching test. {n} letters of half P4B, {len(set(E["place"]))} places: a THIRD look at used letters. Code {code()}'] + [f'  {a:8s} {V[a].mean():.3f}   starts {np.round(V[a], 3).tolist()}' for a in V] + [f'  {q[0]:24s} {q[1]:+.3f} [{q[1] - q[2]:+.3f}, {q[1] + q[2]:+.3f}]   {q[3]}' for q in words(V, bs)]; b = Q.contrast(dict(NEW551=1, OWN551=-1), V, bs, .95); t += [f'  beside, 95 %, no word: NEW551 - OWN551 {b[0]:+.3f} [{b[0] - b[1]:+.3f}, {b[0] + b[1]:+.3f}]']; open(f, 'x').write('\n'.join(t) + '\n'); print('\n'.join(t))


def test(part):
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); r = np.random.default_rng([3, len(part)]); A = MINE + THEIRS; one = lambda g: words(*Q.table(*Q.made_up(r, {a: .1 + g.get(a, 0) for a in A}, B_=150)))
    if part == 'null': R = [one({}) for _ in range(20)]; say('nothing taught: no word without its control', all(q[0][3].startswith('THE') or all(x[3] == 'NO WORD' for x in q[1:]) for q in R)); R = [one(dict(OWN551=.8, MNEW551=.8, NEW551=.8, NEWT551=.8, MIX551=.8)) for _ in range(15)]; say('a twin that teaches as much takes the word away', np.mean([q[1][3] == 'NOT SHOWN' for q in R]) >= .9)
    if part == 'words': R = [one(dict(OWN551=.8, MNEW551=.3, NEW551=.9, MIX551=1.4)) for _ in range(15)]; say('large true gains get their words', np.mean([[x[3] for x in q[:2] + q[3:]] == ['THE TRAINER TEACHES', 'LETTERS BUILT OUT OF REAL INK TEACH', 'NEW OUTLINES BEAT MOVED LETTERS', 'THEY ADD TO REAL LETTERS'] for q in R]) >= .8)
    if part == 'power':
        for g in (.15, .3, .45, .6): R = [one(dict(OWN551=.6, MNEW551=.4, NEW551=g, MIX551=.6 + g / 3)) for _ in range(12)]; print(f'     true gain {np.mean([q[1][1] for q in R]):+.3f}: word 1 in {np.mean([q[1][3].startswith("LET") for q in R]):.2f} of 12 tries, half width {np.mean([q[1][2] for q in R]):.3f}', flush=True)
        return
    def shut(f, *a):
        try: f(*a); return False
        except SystemExit as e: return 'lacks a line' in str(e.code)
    if part == 'words': say('without GO_JUDGE.txt no map and no read', os.path.exists(f'{H}/GO_JUDGE.txt') or (shut(maps, 511, 'NEW551', 0, 1) and shut(read)))
    print(part, sum(ok), 'of', len(ok), 'PASS', Q.W.clock()); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': test(av[1]) if av[0] == 'test' else print('SAME TRAINING' if same(av[1]) else 'DIFFERENT') if av[0] == 'same' else maps(*av[1:5]) if av[0] == 'maps' else read() if av[0] == 'read' else sys.exit('test null|words|power | same | maps | read')
