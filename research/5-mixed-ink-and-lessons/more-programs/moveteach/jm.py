"""jm.py (lab moveteach, the test page): the judge. Does a reader taught with moved ink rank UNTOUCHED letters of the other half above bare papyrus? Everything on the processor.
Judged: lab fine's clear letters of half P4B (FM_clearA, even places), at most 4 a place, own draw. No arm saw that half. Score as in the wall test (wallreal.py 8dd8ee53): the reader's own blurred chance inside the outline, middle 80 px, marked px out; how often a letter beats the bare spot beside another letter, under that letter's outline; places weigh the same; .50 = guessing.
  test null|words           made-up numbers only
  power LUCK [RUNS]         how often a true gain gets its word
  time                      seconds a crop, on made-up crops
  learn RUN START ARM PART OF   a learning check on half P4A, no judged letter: 240 new pairs of the training letters, at their own place and moved -> out/learn/. For a start alone only PUB, NONE and OWN551 are looked at
  halt                      the stop after start 511 (amendment 1): OWN551 against NONE on own-place pairs, once -> out/STOP_511.txt. Needs the checker's line in GO_READ.txt, as learn does
  maps RUN START ARM PART OF    one reader over a part of the judged letters -> out/maps/. Needs GO_READ.txt
  read                      the filed words, once. Needs GO_READ.txt"""
import os, sys, json; LB = 'LABS/'; H = f'{LB}/moveteach'; sys.path[:0] = [f'{LB}/scale128/code', f'{H}/code']
import numpy as np, wallreal as W
from scipy.stats import t as student
KIT = f'{W.FA}/data/teach/paris4/kits/kit_P4A'; LIST, CROPS = f'{LB}/fine/big/FM_clearA.npz', f'{LB}/fine/big/F_clearA.npy'; BIG, GO = f'{H}/big', f'{H}/GO_READ.txt'; STARTS = (511, 512, 513); stop = W.stop
A = ('NONE', 'OWN40', 'M1', 'MNEW', 'BOTH', 'TWIN', 'OWN551', 'MNEW551'); B = ('M4', 'M16', 'M64', 'OWN160'); RUN = {a: 'A' for a in A} | {a: 'B' for a in B}
# the filed contrasts: {arm: weight}. CONTROL has its own 95 %; the four planned ones share 95 % (98.75 % each)
CONTROL = dict(OWN551=1, NONE=-1); STEP, GAIN, NPAIR = .05, .10, 240; LADDER = {'M1': 0, 'M4': 2, 'M16': 4, 'M64': 6, 'MNEW': 7.6}          # doublings of the number of spots; every time new = about 200 spots a letter
_m = np.mean(list(LADDER.values())); _s = sum((v - _m) ** 2 for v in LADDER.values()); CLIMB = {a: 7.6 * (v - _m) / _s for a, v in LADDER.items()}          # fitted rise from 1 spot to a new one every time
PLAN = dict(teach=dict(MNEW551=1, NONE=-1), paste=dict(MNEW551=1, TWIN=-1), half=dict(MNEW551=1, OWN551=-.5, NONE=-.5), few=dict(MNEW=1, OWN40=-1)); SPOTS = {True: CLIMB, False: dict(MNEW=1, M1=-1)}
BESIDE = dict(OWN40_NONE=dict(OWN40=1, NONE=-1), MNEW_NONE=dict(MNEW=1, NONE=-1), M1_OWN40=dict(M1=1, OWN40=-1), BOTH_OWN40=dict(BOTH=1, OWN40=-1), BOTH_MNEW=dict(BOTH=1, MNEW=-1), MNEW551_OWN551=dict(MNEW551=1, OWN551=-1), TWIN_NONE=dict(TWIN=1, NONE=-1))
me = lambda: W.md5f(os.path.abspath(__file__)); mt = lambda: W.md5f(f'{H}/code/mt.py')


def go(what):
    L = open(GO).read().split('\n') if os.path.exists(GO) else []
    if what == 'LEARN': any('[the checker' in l and 'LEARNING CHECK YES' in l and me() in l for l in L) or stop('GO_READ.txt lacks a line for LEARN'); return
    any('[the judge]' in l and what in l and me() in l for l in L) and any('[the checker' in l and 'PASS' in l and me() in l for l in L) or stop(f'GO_READ.txt lacks a line for {what}')


def reader(build, run, arm, start):
    import torch; g = f'{BIG}/{run}/{arm}_p{start}'; J = json.load(open(g + '.json')); (W.md5f(g + '.pt') == J['weights'] and J['code'] == mt() and (J['K'], J['device']) == (1000, 'mps')) or stop('these weights are not the filed training'); m = build(); m.load_state_dict(torch.load(g + '.pt', map_location='cpu', weights_only=True)); return m.eval(), J['weights']


# ---------------------------------------------------------------- the judged letters
def judged():
    M = np.load(LIST); place = M['place'].astype(str); r = np.random.default_rng(896200); i = np.array(sorted(sum([r.permutation(np.flatnonzero(place == p))[:4].tolist() for p in np.unique(place)], []))); win = M['win'][i].astype(str)
    ink = [(s <= 0) & W.MID & ~b for s, b in zip(M['sd'][i], M['bad'][i])]; k = W.enough(ink); return dict(i=i[k], win=win[k], place=place[i][k], seg=np.array([w.split('_')[1] for w in win[k]]), ink=[a for a, g in zip(ink, k) if g])


def maps(run, start, arm, part, of):
    go('MAPS'); part, of = int(part), int(of); f = f'{H}/out/maps/{arm}_{start}_{part}of{of}.npz'; os.makedirs(os.path.dirname(f), exist_ok=True)
    if os.path.exists(f): print('done already'); return
    build = W.net_of(); m, wm = reader(build, run, arm, start); E = judged(); st = json.load(open(f'{KIT}/STORES.json'))['stores']; sv, pp = W.rows(f'{KIT}/sv_0.npy'), W.rows(f'{KIT}/pap_0.npy'); X = W.rows(CROPS); ks = np.arange(len(E['i']))[part::of]; S = np.zeros((len(ks), 2)); norm = {}
    for q, k in enumerate(ks):
        w = E['win'][k]
        if w not in norm: v, p = sv(st[w][1])[:, ::8, ::8], np.unpackbits(pp(st[w][1]), axis=-1).astype(bool)[::8, ::8]; a, b, c = np.percentile(v[:, p], [25, 50, 75]); norm[w] = (float(b), float(max(c - a, 1)))
        z = W.run(m, X(E['i'][k])[:2], [norm[w]] * 2); S[q] = [W.blur(W.sig(u))[E['ink'][k]].mean() for u in z]
    np.savez(f + '.tmp.npz', k=ks, s=S, weights=wm, code=me()); os.replace(f + '.tmp.npz', f); print(arm, start, part, len(ks), 'letters', W.clock(), flush=True)


def got(arm, start, n):
    import glob; S = np.full((n, 2), np.nan)
    for f in glob.glob(f'{H}/out/maps/{arm}_{start}_*of*.npz'): z = np.load(f); str(z['code']) == me() or stop('maps of another code'); S[z['k']] = z['s']
    np.isfinite(S).all() or stop(f'{arm} {start}: maps are missing'); return S


# ---------------------------------------------------------------- numbers
def table(S, E):
    """S {arm: (starts, letters, 2)} -> value of every arm and start; for each arm the redrawn values, places and segments (2, draws)"""
    w = W.even(E['place']); D = W.draws(E['place'], E['seg'], B=S.get('_B', 2000), seed=896201); arms = [a for a in S if a != '_B']
    return {a: np.array([W.auc(s[:, 0], s[:, 1], w, w, E['win']) for s in S[a]]) for a in arms}, {a: np.stack([np.mean([W.boot_auc(s[:, 0], s[:, 1], d, E['win']) for s in S[a]], 0) for d in D]) for a in arms}


def leftover(V):
    """chance between trainings: what is left of all arms' scores after each arm's and each start's own mean -> variance of one training, degrees of freedom"""
    Q = np.array(list(V.values())); Q = Q - Q.mean(1, keepdims=True) - Q.mean(0) + Q.mean(); df = (Q.shape[0] - 1) * (Q.shape[1] - 1); return float((Q ** 2).sum()) / df, df


def contrast(c, V, bs, level):
    """-> estimate, half width: the wider of places and segments, plus chance between trainings"""
    s2, df = leftover(V); n = len(next(iter(V.values()))); est = sum(w * V[a].mean() for a, w in c.items()); b = sum(w * bs[a] for a, w in c.items()); return float(est), float(student.ppf(1 - (1 - level) / 2, df) * np.sqrt(b.var(1).max() + sum(w * w for w in c.values()) * s2 / n))


def words(V, bs):
    """the filed words. -> list of (name, estimate, half width, word)"""
    e = contrast(CONTROL, V, bs, .95); ok = e[0] >= STEP and e[0] > e[1]; o = [('CONTROL OWN551 - NONE', *e, 'THE TRAINER TEACHES' if ok else 'NO WORDS: TRAINER OR STEPS AT FAULT')]; c = {k: contrast(v, V, bs, .9875) for k, v in PLAN.items()}; full = set(LADDER) <= set(V); c['spots'] = contrast(SPOTS[full], V, bs, .9875); up = lambda k: c[k][0] > c[k][1]
    w = dict(teach='MOVED INK TEACHES' if up('teach') and up('paste') else 'NOT SHOWN', paste='(needed for the word above)', half='AT LEAST HALF AS MUCH AS AT ITS OWN PLACE' if up('half') else 'LESS THAN HALF AS MUCH AS AT ITS OWN PLACE' if c['half'][0] < -c['half'][1] else 'NOT SETTLED', spots='NEW SPOTS GO ON TEACHING' if up('spots') else 'NOT SHOWN', few='40 MOVED LETTERS BEAT 40 AT THEIR OWN PLACE' if up('few') else '40 MOVED LETTERS ARE WORSE THAN 40 AT THEIR OWN PLACE' if c['few'][0] < -c['few'][1] else 'NOT SHOWN'); t = dict(teach='MNEW551 - NONE', paste='MNEW551 - TWIN', half='MNEW551 - halfway from NONE to OWN551', spots='rise from 1 spot to a new one every time' + (', all five rungs' if full else ', two rungs'), few='MNEW - OWN40')
    return o + [(t[k], *c[k], w[k] if ok else 'NO WORD') for k in ('teach', 'paste', 'half', 'spots', 'few')]


def worth(V, x):
    """how many letters at their own place give score x: straight lines between 0, 40, (160,) 551 letters on a log2(1 + n / 10) scale"""
    p = [(0, V['NONE'].mean()), (40, V['OWN40'].mean())] + ([(160, V['OWN160'].mean())] if 'OWN160' in V else []) + [(551, V['OWN551'].mean())]; g = lambda n: np.log2(1 + n / 10); y = np.maximum.accumulate([b for _, b in p])
    return 'under 0' if x < y[0] else 'over 551' if x > y[-1] else f'{10 * (2 ** np.interp(x, y + np.arange(len(y)) * 1e-9, [g(a) for a, _ in p]) - 1):.0f}'


def show(S, E, title, starts):
    V, bs = table(S, E); t = [title, f'FILED_MT.md {W.md5f(H + "/the test page")}, jm.py {me()}, mt.py {mt()}. {len(E["i"])} letters, {len(set(E["place"]))} places, {len(set(E["seg"]))} segments; starts {list(starts)}'] + [f'  {a:8s} {V[a].mean():.3f}   starts {np.round(V[a], 3).tolist()}   as many as {worth(V, V[a].mean())} letters at their own place' for a in V]
    s2, df = leftover(V); t += [f'chance between two trainings of one arm: {s2 ** .5:.3f} ({df} degrees of freedom)'] + [f'  {n:44s} {e:+.3f} [{e - h:+.3f}, {e + h:+.3f}]   {w}' for n, e, h, w in words(V, bs)] + ['beside, 95 %, no word:'] + [f'  {k:44s} {e:+.3f} [{e - h:+.3f}, {e + h:+.3f}]' for k, (e, h) in ((k, contrast(c, V, bs, .95)) for k, c in BESIDE.items())]
    return t


def report():
    go('READ'); f = f'{H}/out/READ.txt'; os.path.exists(f) and stop('read already'); E = judged(); there = lambda L: all(os.path.exists(f'{BIG}/{RUN[a]}/{a}_p{s}.json') for a in L for s in STARTS); there(A) or stop('trainings are missing'); arms = A + B if there(B) else A; f_ = [a for a in B if any(os.path.exists(f'{BIG}/B/{a}_p{s}.json') for s in STARTS)]
    t = show({a: np.stack([got(a, s, len(E['i'])) for s in STARTS]) for a in arms}, E, 'READ of the moved-ink test (Paris 4 only; ink = what the public ink model calls ink). A second look at used letters' + ('; RUN B IS INCOMPLETE AND LEFT OUT' if f_ and arms == A else ''), STARTS); open(f, 'x').write('\n'.join(t) + '\n'); print('\n'.join(t))


# ---------------------------------------------------------------- learning check, half P4A only
def learn(run, start, arm, part, of):
    """240 new pairs of the 551 letters (steps 5000 on): letter at its own place against an untouched bare spot, and the same letter moved against a pasted bare patch. Mean output inside the outline: higher with ink? .50 = chance"""
    go('LEARN'); import mt as T; part, of = int(part), int(of); start == 511 and arm not in ('PUB', 'NONE', 'OWN551') and not all(os.path.exists(f'{BIG}/A/{a}_p{s}.json') for a in A for s in STARTS) and stop('this arm stays unread until all three starts are trained'); f = f'{H}/out/learn/{arm}_{start}_{part}of{of}.json'; os.makedirs(os.path.dirname(f), exist_ok=True)
    if os.path.exists(f): print('done already'); return
    build = W.net_of(); m = W.load(build, 'PUB', int(start)) if arm == 'PUB' else reader(build, run, arm, start)[0]; X = T.Mix(int(start), T.O.Nothing(), T.O.bare_rule(), None, 'A'); mine = set(T.sets(start)[40].tolist()); R = []
    for g in range(part, NPAIR, of):
        k, j = 5000 + g // 8, g % 8; o, K, seen = X.views(551, k, j); K = K & seen.all(0); V = [np.where(seen, o[q][0], 0) for q in ('own', 'bare', 'MNEW', 'pasted')]; z = W.run(m, V, [o[q][1] for q in ('own', 'bare', 'MNEW', 'pasted')]); R.append([g, int(X.draw(551, k, j)[0] in mine)] + [float(u[K].mean()) for u in z])
    json.dump(R, open(f, 'w')); print(arm, start, part, len(R), 'pairs', W.clock(), flush=True)


def won(arm, start, at=2):
    """240 pairs in order: 1 = the ink view stands higher, 0 = the bare one, a tie half. at 2 = own place, 4 = moved"""
    import glob; r = sorted(sum([json.load(open(f)) for f in glob.glob(f'{H}/out/learn/{arm}_{start}_*of*.json')], [])); [q[0] for q in r] == list(range(NPAIR)) or stop(f'{arm} {start}: pairs are missing'); return np.array([(q[at] > q[at + 1]) + .5 * (q[at] == q[at + 1]) for q in r])


def halt_word(a, b): return 'GO ON WITH 512 AND 513' if a.mean() - b.mean() >= GAIN - 1e-9 else 'STOP: THE TRAINER DOES NOT TEACH IN THESE STEPS'


def halt():
    go('LEARN'); f = f'{H}/out/STOP_511.txt'; os.path.exists(f) and stop('read already'); R = {a: won(a, 511) for a in ('PUB', 'NONE', 'OWN551')}; d = R['OWN551'] - R['NONE']; b = d[np.random.default_rng(896203).integers(0, NPAIR, (4000, NPAIR))].mean(1); t = [f'STOP after start 511, FILED_MT_A1.md {W.md5f(H + "/the test page")}, jm.py {me()}. {NPAIR} new pairs of the 551 training letters at their own place; share in which the letter stands above the bare spot, .50 = chance'] + [f'  {a:7s} {v.mean():.3f}' for a, v in R.items()] + [f'  OWN551 minus NONE {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}], bar +{GAIN:.2f}', 'WORD: ' + halt_word(R['OWN551'], R['NONE'])]; open(f, 'x').write('\n'.join(t) + '\n'); print('\n'.join(t))


# ---------------------------------------------------------------- checks on made-up numbers
def made_up(r, gain, places=87, each=4, segs=8, luck=.10, B_=300):
    """letters with luck of the place, papyrus luck shared by all arms, luck of every training; gain {arm: rise of the letter's score}"""
    pl = np.repeat(np.arange(places), each); sg = np.repeat(r.integers(0, segs, places), each); n = len(pl); base, easy = r.normal(0, .5, places)[pl] + r.normal(0, .7, n), r.normal(0, .5, n); S = {'_B': B_}
    for a, g in gain.items(): lean = r.normal(0, .2, places)[pl]; S[a] = np.stack([np.stack([base + g + lean + r.normal(0, luck) + r.normal(0, .5, n), easy + r.normal(0, .5, n)], 1) for _ in STARTS])
    return S, dict(i=np.arange(n), place=pl, seg=sg, win=pl * 10 + np.tile(np.arange(each), places) // 2)


def test(part, runs=60):
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); r = np.random.default_rng([7, part == 'words']); one = lambda g, arms=A, **k: words(*table(*made_up(r, {a: .1 + g.get(a, 0) for a in arms}, **k)))
    if part == 'null':
        R = [one({}) for _ in range(runs)]; bad = np.array([[abs(x[1]) > x[2] for x in q] for q in R]).mean(0); half = np.mean([[x[2] for x in q] for q in R], 0); print('     nothing taught: share of intervals that miss zero (control 95 %, planned 98.75 %)', bad.round(3).tolist(), 'half widths', half.round(3).tolist()); say('control misses in at most 12 % of 60 tries, planned ones in at most 7 %, words without a control never', bad[0] <= .12 and (bad[1:] <= .07).all() and all(q[0][3].startswith('THE TRAINER') or all(x[3] == 'NO WORD' for x in q[1:]) for q in R))
    if part == 'words':
        g = dict(OWN551=.8, MNEW551=.8, OWN40=.3, M1=.3, MNEW=.9, BOTH=.5, TWIN=0); R = [one(g) for _ in range(20)]; say('large true gains get their words', np.mean([[x[3] for x in q[:1] + q[1:2] + q[4:]] == ['THE TRAINER TEACHES', 'MOVED INK TEACHES', 'NEW SPOTS GO ON TEACHING', '40 MOVED LETTERS BEAT 40 AT THEIR OWN PLACE'] for q in R]) >= .8); R = [one(dict(OWN551=1.2, OWN40=.5)) for _ in range(20)]; say('moved ink that teaches nothing beside a strong own place: LESS THAN HALF', np.mean([q[3][3].startswith('LESS') for q in R]) >= .9); R = [one(dict(OWN551=.8, MNEW551=.8, TWIN=.8)) for _ in range(20)]; say('if the paste alone does the same, moved ink gets no word', np.mean([q[1][3] == 'NOT SHOWN' for q in R]) >= .95)
        R = [one(dict(OWN551=.8, OWN160=.6, **{a: .06 * v for a, v in LADDER.items()}), A + B) for _ in range(20)]; say(f'a climb with the spots is found by five rungs (true rise about {np.mean([q[4][1] for q in R]):.3f}, found in {np.mean([q[4][3].startswith("NEW") for q in R]):.2f})', np.mean([q[4][3].startswith('NEW') for q in R]) >= .8); say('five rungs: the weights add to nothing and a straight climb of 1 a doubling gives 7.6', abs(sum(CLIMB.values())) < 1e-9 and abs(sum(CLIMB[a] * v for a, v in LADDER.items()) - 7.6) < 1e-9)
        V = dict(NONE=np.array([.5]), OWN40=np.array([.6]), OWN551=np.array([.8])); say('worth: .50, .60, .80 are 0, 40 and 551 letters, .90 is over 551', [worth(V, x) for x in (.5, .6, .8, .9)] == ['0', '40', '551', 'over 551'])
        q = np.random.default_rng(1); go_on = lambda x: np.mean([halt_word((q.random(NPAIR) < x).astype(float), (q.random(NPAIR) < .55).astype(float)).startswith('GO') for _ in range(400)]); z = [go_on(x) for x in (.55, .65, .75, .80)]; say(f'the stop: goes on when OWN551 stands at .55, .65, .75, .80 beside .55 in {np.round(z, 2).tolist()} of tries', z[0] < .03 and z[2] > .97); t = show(made_up(r, {a: .1 for a in A + B})[0], made_up(r, {a: .1 for a in A})[1], 'made up', STARTS); say('the whole page prints, twelve arms, five words, seven lines beside', len(t) == 2 + 12 + 1 + 6 + 1 + len(BESIDE))
        def shut(f, *a):
            try: f(*a); return False
            except SystemExit as e: return 'lacks a line' in str(e.code)
        say('without GO_READ.txt no map, no learning check, no stop, no read', os.path.exists(GO) or all((shut(maps, 'A', 511, 'M1', 0, 1), shut(report), shut(learn, 'A', 511, 'NONE', 0, 1), shut(halt))))
    print(f'{part}: {sum(ok)} of {len(ok)} PASS, {W.clock()}'); sys.exit(0 if all(ok) else 1)


def power(luck, runs=40):
    """how often a true gain gets its word, for a guessed luck of one training (in units of the letters' own spread)"""
    r = np.random.default_rng([11, int(float(luck) * 100)]); print(f'luck of one training {luck}:')
    for g in (0, .15, .3, .45, .6):
        R = [(lambda V, bs: (V['MNEW551'].mean() - V['NONE'].mean(), leftover(V)[0] ** .5, contrast(PLAN['teach'], V, bs, .9875), contrast(PLAN['paste'], V, bs, .9875), contrast(CLIMB, V, bs, .9875), contrast(SPOTS[False], V, bs, .9875), contrast(PLAN['few'], V, bs, .9875)))(*table(*made_up(r, {a: .1 + dict(OWN551=.6, OWN160=.4, OWN40=.2, MNEW551=g).get(a, .2 + g * LADDER.get(a, 0) / 7.6 if a in LADDER else 0) for a in A + B}, luck=float(luck), B_=100))) for _ in range(int(runs))]; f = lambda k: np.mean([q[k][0] > q[k][1] for q in R])
        print(f'  true gain {np.mean([q[0] for q in R]):+.3f}: teaches {np.mean([q[2][0] > q[2][1] and q[3][0] > q[3][1] for q in R]):.2f} | new spots, five rungs {f(4):.2f}, two rungs {f(5):.2f} | 40 moved beat 40 own {f(6):.2f} | chance between trainings {np.mean([q[1] for q in R]):.3f} | half width {np.mean([q[2][1] for q in R]):.3f}', flush=True)


def timing():
    m = W.load(W.net_of(), 'PUB', 511); X = np.random.default_rng(0).integers(60, 140, (6, 17, 128, 128)).astype(np.uint8); W.run(m, X[:1], [(100., 40.)]); t = W.time.time(); W.run(m, X, [(100., 40.)] * 6); print(f'{(W.time.time() - t) / 6:.2f} s a crop, {W.clock()}')


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'test': test(sys.argv[2])
    elif c == 'time': timing()
    elif c == 'power': power(*sys.argv[2:])
    elif c in ('learn', 'maps'): dict(learn=learn, maps=maps)[c](sys.argv[2], int(sys.argv[3]), *sys.argv[4:7])
    elif c == 'halt': halt()
    elif c == 'read': report()
    else: sys.exit(__doc__)
