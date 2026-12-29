"""kill_split.py (lab scale128): the kill test's ONE read on the processor, shared out over N processes so that it ends this morning (one process: about 8 hours of processor time). kill3.py 00b749f9 is imported unchanged and does everything; this file only decides which of the 14 finished readers a process scores and puts the parts together.
  part OUT GO I N      process I of N (from 0): its readers, chosen by a fixed order -> OUT_partIofN/SCORES.npz, through kill3.cmd_score itself (the judge's line, all pins, the list checks: all kill3's own)
  merge OUT N          only when all N parts are there: every reader exactly once, the shared columns equal -> OUT/SCORES.npz. Prints no score
  test                 self-checks on made-up parts
  whole                the real kill3.cmd_score on six made-up crops and four of the trained readers, once in one piece and once shared over two processes: every column equal. Opens no letter and no scan
THREADS (default 1) = processor threads of each process; kill3 itself would take 3. LEAN (default 1) = lab firstink's lean3d.py 36b05867: the same 3D steps, layer by layer (.8 GB instead of 4.5 for today's reader on noise); the answers agree to rounding, which `whole` measures. BS (default 2) = crops a pass instead of kill3's 16: no reader looks from one crop to another, so only the memory changes (`whole` measures that too)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
COST = dict(H=2.3, D=.87); SHARED = ('place', 'seg', 'win', 'px', 'pxf')          # seconds of processor time a crop, measured 04:38 (H: estimate); only used to share the work out evenly
def share(R, kind, n):
    """readers -> n lists of nearly equal cost, the dearest first; the same every time"""
    o = [[] for _ in range(n)]; c = [0.] * n
    for r in sorted(R, key=lambda r: (-COST.get(kind(r), .23), str(r))): i = c.index(min(c)); o[i].append(r); c[i] += COST.get(kind(r), .23)
    return o
def folder(outd, i, n): return f'{outd}_part{i}of{n}'
def cmd_part(outd, go, i, n):
    import kill3 as K; i, n = int(i), int(n); K.W.md5f(K.__file__) == '00b749f90bc8e9d06a9eaa257d7f309c' or sys.exit('REFUSED: kill3.py'); os.environ.get('DEV') == 'cpu' or sys.exit('REFUSED: processor only'); os.path.exists(f'{outd}/SCORES.npz') and sys.exit('REFUSED: scored already'); R = K.readers(outd); mine = share(list(R), lambda r: K.ARMS[r[0]][1] if r[0] in K.ARMS else None, n)[i]; d = folder(outd, i, n); os.makedirs(d, exist_ok=True); os.path.exists(f'{d}/SCORES.npz') and sys.exit('REFUSED: this part is scored already')
    for f in os.listdir(outd):
        if os.path.isfile(f'{outd}/{f}') and not os.path.exists(f'{d}/{f}'): os.link(f'{outd}/{f}', f'{d}/{f}')          # kill3 checks that all readers are home, so each part sees all files
    old, froz = K.readers, K.Q.frozen; K.readers = lambda o: {r: f for r, f in old(o).items() if r in mine}
    def frozen(): z = froz(); K.torch.set_num_threads(int(os.environ.get('THREADS', '1'))); return z
    K.Q.frozen = frozen
    if os.environ.get('LEAN', '1') == '1': import lean3d; K.W.md5f(lean3d.__file__) == '36b05867ad54726ea1ccb730df5aa625' or sys.exit('REFUSED: lean3d.py'); lean3d.on()
    K.measure.__defaults__[0] == 16 or sys.exit('REFUSED: measure'); K.measure.__defaults__ = (int(os.environ.get('BS', '2')),) + K.measure.__defaults__[1:]; print('part', i, 'of', n, 'readers', mine, flush=True); K.cmd_score(d, go)
def cmd_merge(outd, n):
    n = int(n); os.path.exists(f'{outd}/SCORES.npz') and sys.exit('REFUSED: merged already'); P = [f'{folder(outd, i, n)}/SCORES.npz' for i in range(n)]; miss = [p for p in P if not os.path.exists(p)]; miss and sys.exit(f'REFUSED: {len(miss)} parts are missing'); Z = [dict(np.load(p)) for p in P]; o = {k: Z[0][k] for k in SHARED}; [np.array_equal(z[k], o[k]) or sys.exit(f'REFUSED: {k} differs between parts') for z in Z for k in SHARED]
    for z in Z:
        for k in z:
            if k not in SHARED: k in o and sys.exit(f'REFUSED: {k} comes twice'); o[k] = z[k]
    r = sorted({tuple(k.split('|')[:2]) for k in o if '|' in k}); kinds = {}; [kinds.setdefault(tuple(k.split('|')[:2]), set()).add(k.split('|')[2]) for k in o if '|' in k]; len({frozenset(v) for v in kinds.values()}) == 1 or sys.exit('REFUSED: a reader lacks a column'); want = os.environ.get('WANT'); want is None or len(r) == int(want) or sys.exit(f'REFUSED: {len(r)} readers, not {want}'); np.savez(f'{outd}/SCORES.tmp.npz', **o); os.replace(f'{outd}/SCORES.tmp.npz', f'{outd}/SCORES.npz'); print('MERGED', len(r), 'readers from', n, 'parts:', ' '.join('|'.join(x) for x in r))
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); R = [(a, s) for a in ('BASE', 'S132', 'D8', 'D132') for s in (511, 512, 513)] + [('H132', 512), ('H132', 513)]; kind = lambda r: r[0][0] if r[0][0] in 'DH' else None
    for n in (1, 2, 3, 5): q = share(R, kind, n); c = [sum(COST.get(kind(r), .23) for r in x) for x in q]; say(f'{n} processes: every reader exactly once, the same each time, cost {np.round(c, 2).tolist()}', sorted(sum(q, []), key=str) == sorted(R, key=str) and q == share(R[::-1], kind, n))
    def refuses(*a):
        try: cmd_merge(*a)
        except SystemExit as e: return str(e)
        return ''
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        o = f'{d}/kill'; os.makedirs(o); g = np.random.default_rng(1); sh = dict(place=np.array(['a', 'b']), seg=np.array(['s', 's']), win=np.array(['w', 'v']), px=np.array([60, 70]), pxf=np.array([60, 70])); T = {}
        for i, x in enumerate(share(R, kind, 2)): z = {f'{a}|{s}|{c}': g.random(2) for a, s in x for c in ('letter', 'near')}; T |= z; os.makedirs(folder(o, i, 2)); i and refuses(o, 2) ; np.savez(f'{folder(o, i, 2)}/SCORES.npz', **z, **sh); i or say('one part missing: no file', 'missing' in refuses(o, 2))
        os.environ['WANT'] = '14'; cmd_merge(o, 2); Z = np.load(f'{o}/SCORES.npz'); say('merged = the parts, nothing lost, nothing changed', set(Z.files) == set(T) | set(sh) and all(np.array_equal(Z[k], T[k]) for k in T)); say('a second merge: stop', 'already' in refuses(o, 2)); os.remove(f'{o}/SCORES.npz'); z = dict(np.load(f'{folder(o, 1, 2)}/SCORES.npz')); z['px'] = z['px'] + 1; np.savez(f'{folder(o, 1, 2)}/SCORES.npz', **z); say('parts scored on other letters: stop', 'differs' in refuses(o, 2)); z['px'] = z['px'] - 1; z['BASE|511|letter'] = g.random(2); z['H132|512|letter'] = g.random(2); np.savez(f'{folder(o, 1, 2)}/SCORES.npz', **z); say('a reader in two parts: stop', 'twice' in refuses(o, 2))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
def world(d):
    """made-up side A in folder d: six crops of noise, round letters, made-up places; kill3's own names point there"""
    import json, kill3 as K; g = np.random.default_rng(3); n = 6; os.makedirs(f'{d}/fine/big', exist_ok=True); os.makedirs(f'{d}/B', exist_ok=True); yy, xx = np.mgrid[:128, :128]; pl = [p for p in (f'made{i}' for i in range(99)) if K.Q.even(p)][:n]
    if not os.path.exists(f'{d}/fine/big/F_clearA.npy'): np.save(f'{d}/fine/big/F_clearA.npy', g.integers(40, 220, (n, 3, 17, 128, 128)).astype(np.uint8)); np.savez(f'{d}/fine/big/FM_clearA.npz', sd=np.stack([np.hypot(yy - 64, xx - 60 - i) - 18 for i in range(n)]).astype(np.float32), bad=np.zeros((n, 128, 128), bool), win=np.array([f'M_{i % 3}_{i}' for i in range(n)]), place=np.array(pl)); np.savez(f'{d}/hosts.npz', host=np.array(['none'])); json.dump(dict(stores={}), open(f'{d}/B/STORES.json', 'w'))
    real = K.readers; K.LB, K.HOSTS, K.KIT = d, f'{d}/hosts.npz', dict(K.KIT, B=f'{d}/B'); K.stats = lambda side, win: np.array([[120., 60.]] * len(win), np.float32); K.readers = lambda o: {r: f for r, f in real(o).items() if r in (('BASE', 511), ('S132', 512), ('D8', 511), ('PUB', 511))}; return K
def cmd_whole(d=None, *a):
    import tempfile, subprocess, shutil
    if a: world(d); return cmd_part(*a)          # a part of the made-up read, in a process of its own
    me, src = os.path.abspath(__file__), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        for o in ('one', 'two'): os.makedirs(f'{d}/{o}'); [os.link(f'{src}/out/kill/{f}', f'{d}/{o}/{f}') for f in os.listdir(f'{src}/out/kill') if f.endswith(('.pt', '.json'))]
        os.chdir(src); K = world(d); K.Q.frozen(); K.cmd_score(f'{d}/one', f'{src}/GO_KILL.txt'); P = [subprocess.Popen([sys.executable, '-B', me, 'whole', d, f'{d}/two', f'{src}/GO_KILL.txt', str(i), '2'], env=dict(os.environ, DEV='cpu', THREADS='1')) for i in (0, 1)]; c = [p.wait() for p in P]; c == [0, 0] or sys.exit(f'FAIL a part stopped {c}'); os.environ['WANT'] = '4'; cmd_merge(f'{d}/two', 2); A, B = (np.load(f'{d}/{o}/SCORES.npz') for o in ('one', 'two')); k = set(A.files) == set(B.files); far = max(float(np.nanmax(np.abs(A[f].astype(float) - B[f]))) if A[f].dtype.kind in 'fi' else float((A[f] != B[f]).any()) for f in A.files); same = sum(np.array_equal(A[f], B[f], equal_nan=A[f].dtype.kind == 'f') for f in A.files)
    ch = max(float(np.nanmax(np.abs(A[f] - B[f]))) for f in A.files if f.split('|')[-1] in ('letter', 'near', 'paint', 'far')); print('PASS' if k and ch < 1e-5 else 'FAIL', f'one piece (3 threads) against two processes (1 thread each): {len(A.files)} columns, {same} of them equal bit for bit, largest difference of a chance of ink {ch:.1e}, of any column {far:.1e}'); sys.exit(0 if k and ch < 1e-5 else 1)
if __name__ == '__main__': dict(part=cmd_part, merge=cmd_merge, test=cmd_test, whole=cmd_whole)[sys.argv[1]](*sys.argv[2:])
