"""lesson2.py (lab ink0211): food for the run that keeps growing (the lead 14:03): lab scale128's food, and 0211's own papyrus as soon as a passed folder of ink on it stands in the list. Goes into lab argusft's trainer unchanged as FOODLIB; filter, looks, loss and the draws from windows are lab scale128's scale128/atra/v9b.py, only called.
THE RULE IT KEEPS (rehearsal, 22 Dec 13:45; the judge 13:47:42): 0211's bare papyrus never comes without ink on 0211's papyrus in the SAME step, and never in more crops.
FOOD_JSON: {"windows": [..as v9b..], "ready": [..as v9b.., {"dir", "name", "role": "pairs0211", "weight"}, {"dir", "name", "role": "ground0211"}]}
  pairs0211 and ground0211 are folders of lab ink0211's form: x.npy (n, 17, 256, 256) uint8, y.npy, pair.npy, INFO.json with x_md5 and y_md5
WITHOUT such folders in the list every step is v9b.py's own, crop for crop. WITH pairs every EVERY-th step ("own_every" in the list, 2 if left out) is one of 0211's, the others stay v9b.py's.
A step of 0211's is 8 crops, two kinds in turn; letters first, bare after them, as in v9b.py: the trainer's SPLIT takes every second crop, so both halves hold ink and bare, and a letter and its twin lie in the same half:
  even  L real letter, L, M made letter of v9's packs, K ink on 0211's papyrus | B real bare, N not ink, T the twin of M, k the twin of K
  odd   L, L, K, K another one | B, N, k the twin of the first K, G plain ground of 0211 (its possible ink teaches nothing)
  Without a made pack M is L and T is B; without a 'not ink' pack N is B. A ground without pairs is refused: no bare 0211 papyrus alone.
  lesson2.py test        1.22 GB, so ask the memory gate for 1.5 first"""
import os, sys, json, hashlib; os.environ.setdefault('OMP_NUM_THREADS', '1'); import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get('V9DIR', 'LABS/scale128/atra')); import v9b as V; from v9b import *
CYCLE = ('LLMKBNTk', 'LLKKBNkG'); BARE = set('BNTkG'); T, Z = V.T, V.Z
def md5(f):
    h = hashlib.md5()
    with open(f, 'rb') as q:
        while b := q.read(1 << 22): h.update(b)
    return h.hexdigest()
if os.environ.get('DRESS'):          # the crops must be dressed exactly as in the first lesson and in reading: a file with dress(V, L, A, dev), e.g. lector/code/lector1.py; else v9b.py's own
    import importlib.util as _iu; _p = _iu.spec_from_file_location('thedress', os.environ['DRESS']); _m = _iu.module_from_spec(_p); sys.modules['thedress'] = _m; _p.loader.exec_module(_m); dress = _m.dress
class Own:
    """a folder on 0211's papyrus"""
    def __init__(s, d):
        i = json.load(open(f"{d['dir']}/INFO.json")); s.name, s.dir, s.role, s.weight = d['name'], d['dir'], d['role'], d.get('weight'); s.x, s.y = (np.load(f'{s.dir}/{k}.npy', mmap_mode='r') for k in 'xy'); s.pair = np.load(f'{s.dir}/pair.npy'); assert s.x.dtype == s.y.dtype == np.uint8 and s.x.shape[1:] == (Z, T, T) and s.y.shape == (len(s.x), T, T) and s.pair.shape == (len(s.x),), (s.dir, 'form')
        assert all(md5(f'{s.dir}/{k}.npy') == i[f'{k}_md5'] for k in 'xy'), (s.dir, 'not what INFO.json says'); drop = set(np.load(f'{s.dir}/DROP.npy').astype(int).tolist()) if os.path.exists(f'{s.dir}/DROP.npy') else set()
        ink = np.array([(np.asarray(y) == 1).sum() for y in s.y]); s.k = np.array([j for j in np.flatnonzero(ink >= 150) if s.pair[j] >= 0 and j not in drop and int(s.pair[j]) not in drop], int); s.g = np.array([j for j in np.flatnonzero(ink == 0) if j not in drop and (np.asarray(s.y[j]) == 0).mean() >= .15], int)
        if s.role == 'pairs0211': assert len(s.k) and not ink[s.pair[s.k]].any(), (s.dir, 'no letter with a bare twin, or a twin that is called ink')
        else: assert not ink.any() and len(s.g), (s.dir, 'the ground holds ink')
    def take(s, j): return np.array(s.x[j]), np.array(s.y[j])
def load(food):
    J = json.load(open(food)) if isinstance(food, str) else food; own = [d for d in J.get('ready', []) if 'role' in d]; rest = [d for d in J.get('ready', []) if 'role' not in d]; assert all(d['role'] in ('pairs0211', 'ground0211') for d in own), 'unknown role'; P = V.load(dict(windows=J['windows'], ready=rest, slots=J.get('slots', 'LLLLBBBB'))); P.K, P.G, P.every = [], [], int(J.get('own_every', 2)); assert P.every >= 1
    if not own: return P
    O = [Own(d) for d in own]; P.K, P.G = [o for o in O if o.role == 'pairs0211'], [o for o in O if o.role == 'ground0211']
    assert P.K, 'NO INK ON 0211: this lesson is not taught with its bare papyrus alone'; assert len(P.G) <= 1; P.wk = np.cumsum([o.weight if o.weight is not None else len(o.k) for o in P.K]); P.cycle = CYCLE if P.G else (CYCLE[0], CYCLE[1].replace('G', 'B')); return P
def batch(P, k, seed=511):
    if not P.K or k % P.every: return V.batch(P, k, seed)
    s = P.cycle[k // P.every % 2]; n = len(s); X, L, A = np.empty((n, Z, T, T), np.uint8), np.empty((n, T, T), np.uint8), np.empty((n, V.NA), np.float32); g = np.random.default_rng([seed, 9921, k]); last = first = made = None
    for j, t in enumerate(s):
        r = np.random.default_rng([seed, 9920, k, j]); soft = False
        if t == 'M' and P.made: made = P.made[V.pick(P.wm, g)]; im = int(g.integers(len(made.v))); (v, l), soft = made.take(im), made.soft
        elif t == 'T' and made is not None and made.pair is not None and made.pair[im] >= 0: q = P.bare_of[made.dir]; (v, l), soft = q.take(int(made.pair[im])), q.soft
        elif t == 'N' and P.none and P.wn[-1] > 0: q = P.none[V.pick(P.wn, r)]; (v, l), soft = q.take(int(r.integers(len(q.v)))), q.soft
        elif t == 'K':
            q = P.K[V.pick(P.wk, g)]; i = int(q.k[g.integers(len(q.k))])
            while last == (q, i) and sum(len(o.k) for o in P.K) > 1: q = P.K[V.pick(P.wk, g)]; i = int(q.k[g.integers(len(q.k))])
            last = q, i; first = first or last; v, l = q.take(i)
        elif t == 'k': v, l = first[0].take(int(first[0].pair[first[1]]))
        elif t == 'G': v, l = P.G[0].take(int(P.G[0].g[r.integers(len(P.G[0].g))]))
        elif t in 'LM': c = int(np.searchsorted(V.MIX, r.random(), 'right')); q = P.w[V.pick(P.ch[:, c], r)]; (v, l), soft = q.letter(c, r), q.soft
        else: q = P.w[V.pick(P.cb, r)]; (v, l), soft = q.bare(r), q.soft
        a, f = int(r.integers(4)), r.random() < .5; v, l = np.rot90(v, a, (1, 2)), np.rot90(l, a); X[j], L[j] = (v[..., ::-1], l[..., ::-1]) if f else (v, l); A[j] = V.numbers(r, soft)
    return X, L, A
def worth(P, steps):
    if not P.K: return V.worth(P, steps)
    n = {o.name: len(o.k) for o in P.K}; t = sum(n.values()); own = steps / P.every; return dict(V.worth(P, steps), slots_0211=list(P.cycle), every=P.every, pairs0211=n, a_pair_comes=round(1.5 * own / t, 1), ground=len(P.G[0].g) if P.G else 0, a_ground_crop_comes=round(.5 * own / len(P.G[0].g), 1) if P.G else 0)
def names(P): return V.names(P) if not P.K else dict(V.names(P), slots_0211=list(P.cycle), every=P.every, own=[dict(name=o.name, at=o.dir, role=o.role) for o in P.K + P.G])
def test():
    import tempfile; ok = []; tell = lambda m, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m, flush=True)); base = json.load(open(f'{os.path.dirname(V.__file__)}/FOOD_v9.json')); r = np.random.default_rng(1)
    def folder(d, n, pairs):
        os.makedirs(d); x = r.integers(60, 180, (n, Z, T, T)).astype(np.uint8); y = np.zeros((n, T, T), np.uint8); p = np.full(n, -1, np.int32); x[:, :, :, :30] = 0; y[:, :, :30] = 255
        if pairs: h = n // 2; x[h:] = x[:h]; x[:h, :, 100:140, 100:140] = 200; y[:h, 100:140, 100:140] = 1; p[:h] = np.arange(h) + h
        x[:, 0, 0, 40] = np.arange(n) + 1; np.save(f'{d}/x.npy', x); np.save(f'{d}/y.npy', y); np.save(f'{d}/pair.npy', p); json.dump(dict(x_md5=md5(f'{d}/x.npy'), y_md5=md5(f'{d}/y.npy')), open(f'{d}/INFO.json', 'w'))
    with tempfile.TemporaryDirectory() as t:
        folder(f'{t}/a', 12, True); folder(f'{t}/b', 8, True); folder(f'{t}/g', 9, False); own = [dict(dir=f'{t}/a', name='a', role='pairs0211'), dict(dir=f'{t}/b', name='b', role='pairs0211'), dict(dir=f'{t}/g', name='g', role='ground0211')]; J = dict(windows=base['windows'], ready=own, own_every=1); P = load(J); told = worth(P, 1000); tell(f'food read: {told["pairs0211"]}, ground {told["ground"]}, steps {told["slots_0211"]}', told['pairs0211'] == dict(a=6, b=4) and told['ground'] == 9)
        even = kinds = twin = halves = True; stray = 0; W = {o.name: o for o in P.K + P.G}
        def which(v):
            """the stored crop a batch crop was made from, over the eight ways it may lie"""
            for f in (1, -1):
                for a in range(4):
                    u = np.rot90(v[..., ::f], a, (1, 2))
                    for o in W.values():
                        for i in np.flatnonzero((o.x[:, 0, 0, 40] == u[0, 0, 40])):
                            if np.array_equal(o.x[i], u): return o.name, int(i)
        for k in range(16):
            X, L, A = batch(P, k); s = P.cycle[k % 2]; at = [which(X[j]) if c in 'KkG' else None for j, c in enumerate(s)]; ink = [bool((L[j] == 1).any()) for j in range(8)]; even &= sum(a is not None and ink[j] for j, a in enumerate(at)) >= sum(a is not None and not ink[j] for j, a in enumerate(at)) >= 1; kinds &= all(ink[j] for j, c in enumerate(s) if c in 'LMK') and not any(ink[j] for j, c in enumerate(s) if c in 'kG'); stray += sum(ink[j] for j, c in enumerate(s) if c in 'BNT')
            a, b = s.index('K'), s.index('k'); twin &= all(at[j] is not None for j, c in enumerate(s) if c in 'KkG') and at[b] == (at[a][0], int(W[at[a][0]].pair[at[a][1]])) and (s.count('K') < 2 or at[2] != at[3]) and ('G' not in s or at[7][0] == 'g')
            halves &= all(sum(c in 'LMK' for c in s[h::2]) == 2 for h in (0, 1)) and a % 2 == b % 2 and ('M' not in s or s.index('M') % 2 == s.index('T') % 2)
        tell('both halves of a split step hold two letters and two bare crops, a letter and its twin in the same half', halves)
        tell('every step: crops with ink on 0211 are at least as many as its bare ones', even); tell(f'ink in every letter place, none in twins or ground (bare crops from windows with a letter at their rim, as v9b draws them: {stray} of 48)', kinds); tell('the twin of the first letter is its own, two letters in a step differ, G is ground', twin)
        tell('a twin equals its letter outside the outline', all(not (np.asarray(o.x[i]) != np.asarray(o.x[o.pair[i]]))[1:][:, np.asarray(o.y[i]) != 1].any() for o in P.K for i in o.k)); a, b = batch(P, 7), batch(P, 7); tell('step 7 is always the same', all(np.array_equal(p, q) for p, q in zip(a, b)))
        x, y, keep = dress(*batch(P, 1)); tell(f'the looks take it ({os.path.basename(sys.modules[dress.__module__].__file__)}); blank px teach nothing', bool(np.isfinite(x.numpy()).all()) and keep is not None and bool((y[~keep] == 255).all()))
        Q, R = load(dict(windows=base['windows'])), V.load(dict(windows=base['windows'])); same = lambda a, b: all(np.array_equal(p, q) for p, q in zip(a, b)); tell('without folders of 0211 every step is v9b.py\'s own, its numbers too', all(same(batch(Q, k), V.batch(R, k)) for k in range(6)) and worth(Q, 1000) == V.worth(R, 1000))
        H = load(dict(J, own_every=2)); tell('every second step is one of 0211\'s, both kinds in turn, the others v9b.py\'s own', all(same(batch(H, k), V.batch(R, k)) for k in (1, 3, 5)) and [sum(which(x) is not None for x in batch(H, k)[0]) for k in (0, 2, 4, 6)] == [2, 4, 2, 4])
        for name, ready in (('ground without ink on 0211', [own[2]]), ('with a ground that holds ink', [own[0], dict(own[1], role='ground0211')])):
            try: load(dict(windows=base['windows'], ready=ready)); bad = False
            except AssertionError: bad = True
            tell(f'it refuses {name}', bad)
        i = json.load(open(f'{t}/a/INFO.json')); i['x_md5'] = '0'; json.dump(i, open(f'{t}/a/INFO.json', 'w'))
        try: load(J); bad = False
        except AssertionError: bad = True
        tell('it refuses a changed folder', bad)
    import resource; print(sum(ok), 'of', len(ok), f'PASS, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__' and sys.argv[1:] == ['test']: test()
