"""check_pre.py (lab scale128): check_lean.py's step 'check' for BIG1's maps, with this processor's share made beforehand. check_lean.py bfe983f9's own step 'here' made the two filed windows of a reader (run_pre_big1.sh) while the card's maps were still on their way; this program runs score_big1.cmd_check itself, unchanged, and hands it those two windows in place of making them again, but only if they are of these very weights, of this size, of exactly the windows it asks for, and were made on a processor. If anything differs it makes them, as before. No label, no letter, no score.
  check OUT LOOK HOME PRE READER START WEIGHTS | test"""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['DEV'] = 'cpu'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, shutil, numpy as np, score_real1s as N, score_big1 as S, bigmap as M
SAID = []
def fits(pre, tag, weights, kind, pas, only):
    """the premade windows, if they are what the check would make now; else the reason"""
    j, f = f'{pre}/here/LOOK__{tag}__pass1.json', f'{pre}/here/LOOK__{tag}.npy'
    if not (os.path.exists(j) and os.path.exists(f)): return 'none there'
    J = json.load(open(j))
    if J['weights'] != S.md5(weights) or J['kind'] != kind or J['device'] != 'cpu' or pas != '1': return 'other weights, size or device'
    if set(J['windows']) != {f'{i:03d}' for i in only or ()}: return 'other windows'
    O = np.load(f, mmap_mode='r'); return None if all(np.isfinite(O[i]).any() for i in only) else 'an empty window'
def cmd_check(out, lk, home, pre, reader, start, weights):
    make = M.cmd_map
    def use(lk_, dst, tag, w, kind, pas, only=None):
        why = fits(pre, tag, w, kind, pas, only); SAID.append(why)
        if why: print(f'premade windows not used: {why}', flush=True); return make(lk_, dst, tag, w, kind, pas, only=only)
        [shutil.copyfile(f'{pre}/here/LOOK__{tag}{x}', f'{dst}/LOOK__{tag}{x}') for x in ('.npy', '__pass1.json')]; print('premade windows used', sorted(only), flush=True)
    M.cmd_map = use
    try: N.cmd_check(out, lk, home, reader, start, weights)
    finally: M.cmd_map = make
def cmd_test():
    import tempfile, hashlib; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); S.md5(S.__file__) == 'd994c042e64d3d1a8274a5ac5625ff4a' and S.md5(M.__file__) == 'c94ffe6c01896c7498ab19456aad4d5e' or sys.exit('REFUSED: other programs'); g = np.random.default_rng(2)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        lk, out, home, pre = (f'{d}/{x}' for x in ('lk', 'out', 'home', 'pre')); [os.makedirs(x) for x in (lk, out, home, f'{pre}/here')]; w = f'{d}/w.pt'; open(w, 'wb').write(b'weights'); K = {f'{i:03d}': ('P4_x' if i % 2 else 'a8_x') + str(i) for i in range(8)}; json.dump(K, open(f'{lk}/KEY.json', 'w')); two = S.pick(K); O = np.full((8, 1024, 1024), np.nan, np.float16); O[:, 100:300, 100:300] = g.normal(0, 2, (8, 200, 200)); np.save(f'{out}/LOOK__RALLP_H__s512.npy', O); h = {k: 'a' * 32 for k in K}
        for p in '12': json.dump(dict(windows=h, weights=S.md5(w), kind='H', device='cuda'), open(f'{out}/LOOK__RALLP_H__s512__pass{p}.json', 'w'))
        def put(shift=0., **k): Z = np.full_like(O, np.nan); Z[two] = O[two] + shift; np.save(f'{pre}/here/LOOK__RALLP_H__s512.npy', Z); json.dump(dict(dict(windows={f'{i:03d}': 'b' * 32 for i in two}, weights=S.md5(w), kind='H', device='cpu'), **k), open(f'{pre}/here/LOOK__RALLP_H__s512__pass1.json', 'w'))
        made = []; real = M.cmd_map; M.cmd_map = lambda lk_, dst, tag, w_, kind, pas, only=None: (made.append(sorted(only)), np.save(f'{dst}/LOOK__{tag}.npy', O), None)[-1]; go = lambda: (cmd_check(out, lk, home, pre, 'RALLP_H', '512', w), json.load(open(f'{home}/CHECK__RALLP_H__s512.json')))[1]
        put(); J = go(); say('fitting windows are used, nothing is made again, and the check passes', J['ok'] and SAID[-1] is None and not made); put(.2); J = go(); say('a premade map that differs from the card fails the check', not J['ok'] and SAID[-1] is None); put(weights='0' * 32); J = go(); say('other weights: not used, the windows are made as before', J['ok'] and SAID[-1] and made == [sorted(two)]); put(windows={'000': 'b' * 32}); go(); say('other windows: not used', SAID[-1] == 'other windows'); put(device='cuda'); go(); say('made on a card: not used', SAID[-1] == 'other weights, size or device'); os.remove(f'{pre}/here/LOOK__RALLP_H__s512.npy'); go(); say('none there: made as before', SAID[-1] == 'none there' and len(made) == 4); M.cmd_map = real
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(check=cmd_check, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
