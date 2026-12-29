"""made-up maps with planted faults, everything on the processor; no reader, no papyrus"""
import os, sys, json, tempfile, io, contextlib, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import safe_twice as M
class Fake:
    def __init__(s, n, bad): s.keys = [f'w{i}' for i in range(n)]; s.bad = bad; s.p = None; s.own = [0, 0, 0]
    def x(s, i): s.i = i; return np.random.default_rng(i).normal(size=(64, 64)).astype(np.float32)
    def nets(s, dev): s.md5s = ['a', 'b', 'c']; return [N(k) for k in s.md5s]
    def fn(s, x, nets, dev, which=None):
        y = np.stack([np.tanh(x * (j + 1)) for j in range(3)]) + (0 if s.p else 1e-6)
        if s.p: y = y + 0; s.bad(s.p, s.i, y)
        return y if which is None else y[[which]]
class N(str): pass
M.netmd5 = str
def run(n, bad=lambda p, i, y: 0, spoil=None, samepid=False):
    d = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()):
        for p in 'AB':
            f = Fake(n, bad); f.p = p; M.gpu(f, d, p, spoil if p == 'B' else None, 'cpu')
            if p == 'A' and not samepid: q = json.load(open(d + '/A.json')); q['head']['pid'] = -1; json.dump(q, open(d + '/A.json', 'w'))
        try: r = M.settle(Fake(n, bad), d)
        except SystemExit: return None, d, None
    mp = M.Maps(d); f = Fake(n, bad); e = max(np.abs(mp(f.x(i), [(v, 0) for v in 'abc'], None, 64) - f.fn(f.x(i), None, 'cpu')).max() for i in range(n)); return r, d, e
T = []
def ok(t, c): T.append(bool(c)); print('ok  ' if c else 'FAIL', t, flush=True)
def patch(p0, W, v): return lambda p, i, y: y.__setitem__((slice(None), slice(8, 20), slice(30, 40)), y[:, 8:20, 30:40] + v) if p in p0 and i in W else 0
r, d, e = run(88); ok('no fault: 88 equal, 10 sampled, maps within 2e-6', r['unequal'] == 0 and r['sampled'] == 10 and e < 2e-6)
r, d, e = run(400); ok('400 windows: 20 sampled', r['sampled'] == 20)
r, d, e = run(88, patch('B', (3, 40), .3)); I = json.load(open(d + '/SETTLED.json'))['info']; ok('pass B wrong at 2 windows: processor for all readers, box and pass named, maps right', r['unequal'] == 2 == r['by_processor'] and e < 2e-6 and I['3']['box'] == [8, 30, 20, 40] and I['3']['wrong'] == 'B' and I['3']['readers_off'] == 3)
r, d, e = run(88, patch('A', (3, 40, 41), .3)); I = json.load(open(d + '/SETTLED.json'))['info']; ok('pass A wrong at 3 windows', r['by_processor'] == 3 and e < 2e-6 and I['3']['wrong'] != 'B')
r, d, e = run(88, patch('B', range(18), .3)); ok('18 of 88 unequal (over a fifth): the whole read on the processor', r['whole_read_on_processor'] and r['by_processor'] == 88 and e < 2e-6)
r, d, e = run(88, patch('B', range(17), .3)); ok('17 of 88 unequal: only those', not r['whole_read_on_processor'] and r['by_processor'] == 17)
r, d, e = run(88, patch('AB', range(88), .002)); ok('both passes wrong the same way everywhere: the sample finds it, whole read on the processor', r['sample_missed'] and r['by_processor'] == 88 and e < 2e-6)
r, d, e = run(88, lambda p, i, y: y.__setitem__((1, 0, 0), np.nextafter(y[1, 0, 0], 9)) if p == 'B' and i == 7 else 0); ok('one last digit in one reader is seen', r['unequal'] == 1)
r, d, e = run(88, lambda p, i, y: y.__setitem__((0, 0, 0), np.nan) if i == 7 else 0); ok('NaN in both passes: the processor settles it', r['by_processor'] == 1 and e < 2e-6)
r, d, e = run(88, spoil=5); ok('a map changed on purpose in pass B is found', r['unequal'] == 1 and r['by_processor'] == 1 and e < 2e-6)
r, d, e = run(20, samepid=True); ok('both passes by one process: refused', r is None)
r, d, e = run(20); f = f'{d}/B_4.npy'; m = np.load(f); m[0, 0, 0] += 1; np.save(f, m)
def refused(g):
    with contextlib.redirect_stdout(io.StringIO()):
        try: g(); return False
        except SystemExit: return True
F_ = Fake(20, 0); ok('a stored map changed after settling: refused', refused(lambda: M.Maps(d)(F_.x(4), [(v, 0) for v in 'abc'], None, 64)))
ok('readers in another order: refused', refused(lambda: M.Maps(d)(F_.x(3), [(v, 0) for v in 'bac'], None, 64))); ok('a window that was not settled: refused', refused(lambda: M.Maps(d)(F_.x(77), [(v, 0) for v in 'abc'], None, 64)))
u = M.others(); ok('GPU time of other programs readable', len(u) > 3); print(sum(T), 'of', len(T)); sys.exit(not all(T))
