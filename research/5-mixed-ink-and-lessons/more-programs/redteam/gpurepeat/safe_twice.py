"""safe_twice.py: scoring on this Mac's GPU under the judge's the test rules, 1285e757. (lab redteam, 22 Dec 2026.) USE ONLY AFTER the checker's PASS AND the judge'S LINE.
Every map is made in two separate processes, the second in the other window order. Equal bit for bit: it counts. Not equal: the PROCESSOR makes that window for every reader. A sample of the equal windows, and everything if too much is off, goes to the processor too. Only then does the checked scorer run, unchanged, and is handed the finished maps; it computes none itself and needs no GPU.
  list JOB DIR           the names of the windows (this step alone opens the letter list; it writes names, no letter)
  gpu JOB DIR A | B      A: windows last to first, keeps md5s only. B: first to last, keeps the maps. Needs gpuq's turn
  settle JOB DIR         processor: compares, remakes, samples. Writes SETTLED.json, only if all is well
  score JOB DIR SCRIPT.py ARGS...    the checked scorer with the settled maps (score_ft.py, clear3.py, two.py, score5.py: all make their maps through score_ft.maps)
JOB = JSON: list ('P4A', 'P4B' or a clear-letter LIST.json), start, out (weights folder), tags (as given to the scorer, same order); for a proof only: spoil (window index changed on purpose in pass B).
Other codes: write a class with keys, x(i), nets(dev) and fn(x, nets, dev) like ScoreFt below, and call gpu, settle and Maps with it."""
import sys, os, json, time, math, hashlib, re, subprocess, numpy as np
F = 'LABS/first_painters/loop/ft'; ME = os.path.abspath(__file__); SEED, SHARE, LEAST, TOL, MANY = 20261222, .05, 10, 1e-3, .2; LEAN = 'LABS/firstink/code/lean3d.py'; PUB514 = ('mix-0b-b', 'bb50891c262543a7d1562a71f0362914')
def fmd5(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def md5(a): a = np.ascontiguousarray(a); return hashlib.md5(str((a.shape, str(a.dtype))).encode() + a.tobytes()).hexdigest()
def netmd5(n): return hashlib.md5(b''.join(k.encode() + v.detach().cpu().contiguous().numpy().tobytes() for k, v in n.state_dict().items())).hexdigest()
def stop(*w): print('STOP:', *w, flush=True); sys.exit(3)
def put(f, o): json.dump(o, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f)
def others():
    """GPU ns used so far by every other program, {pid: ns} (ioreg)"""
    try: t = subprocess.run(['/usr/sbin/ioreg', '-r', '-c', 'AGXDeviceUserClient', '-l'], capture_output=True, text=True, timeout=20).stdout
    except Exception: return {}
    o = {}
    for b in t.split('+-o ')[1:]:
        p = re.search(r'"IOUserClientCreator" = "pid (\d+)', b)
        if p and int(p[1]) != os.getpid(): o[p[1]] = o.get(p[1], 0) + sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', b)))
    return o
def names_of(lst, even=None):
    """windows of the letters in a list; even: the filter for places (None = all)"""
    if lst.endswith('.json'): return sorted({q['n'] for q in json.load(open(lst))['letters']})
    L = json.loads(str(np.load(sys.modules['read_p4m'].LB + '/PLACES_P4_letters.npz', allow_pickle=False)['letters']))[lst]; return sorted({e['n'] for e in L if even is None or even(e['place'])})
def lite(cg5, names):
    """cg5.Pack reads and prepares all 755 windows (4 GB, 3 minutes). From here on it is told only of the windows in names, by filtering the manifest it reads; its code is unchanged. read_p4m compares every letter it builds with the filed list, and Maps every input"""
    class J:
        def __getattr__(s, k): return getattr(json, k)
        @staticmethod
        def load(f): o = json.load(f); return dict(o, windows=[q for q in o['windows'] if q['win'] in names]) if isinstance(o, dict) and 'windows' in o else o
    names = set(names); cg5.json = J()
class ScoreFt:
    """score_ft.py a1b29f53: same input, same readers, its own maps(). On the processor the same function, same four 576 px tiles (the stem's InstanceNorm sees the whole tile, so they must not change), with the one word 'mps' changed and lean3d.py (the checker's PASS 04:53:37) under it: about 4 GB instead of 11"""
    def __init__(s, job, d, opening=False):
        sys.path.insert(0, F); os.chdir(F); import score_ft as S, inspect; s.S, s.Q, s.J = S, S.Q, job; s.Q.md5f(S.__file__) == 'a1b29f53230e987df4a3c3cccf6cc014' or stop('score_ft.py'); s.Q.PUB = {**s.Q.PUB, 514: PUB514}; s.m0 = S.maps; src = inspect.getsource(s.m0); src.count("'mps'") == 1 or stop('maps()'); g = dict(vars(S)); exec(src.replace("'mps'", "'cpu'"), g); s.m1 = g['maps']
        s.R2, s.px, s.a2, s.torch = s.Q.frozen(); s.torch.set_num_threads(4)
        if opening: s.Q.imp('read_p4m'); s.keys = names_of(job['list'], s.Q.even); return
        s.keys = json.load(open(f'{d}/WINDOWS.json'))['windows']; RM = s.Q.imp('read_p4m'); lite(RM.R.cg5, s.keys); s.P = RM.R.cg5.Pack(RM.PACK, 0, 'train'); s.at = {n: i for i, n in enumerate(s.P.names)}; set(s.at) == set(s.keys) or stop('windows missing in the pack')
    def x(s, i):
        w = s.at[s.keys[i]]; P = s.P; st = s.px.norm_stats(type('D', (), dict(V=staticmethod(lambda q: P.sv[w]), P=staticmethod(lambda q: P.pap[w]))), [s.keys[i]], {})[0]; return (np.asarray(P.sv[w], np.float32) - st[0]) / st[1]
    def nets(s, dev):
        if dev == 'cpu': fmd5(LEAN) == '36b05867ad54726ea1ccb730df5aa625' or stop('lean3d.py'); sys.path.insert(0, os.path.dirname(LEAN)); import lean3d; lean3d.on()
        if dev == 'mps': s.torch.mps.set_per_process_memory_fraction(.25)
        r = []; s.own = []; s.files = []
        for g in s.J['tags']:
            n = s.Q.reader(s.J['start'], s.px, s.a2, s.torch); own = 'start'
            if g != 'START':
                p = g[5:] if g.startswith('FULL:') else f"{s.J['out']}/{g}.pt"; n.load_state_dict(s.torch.load(p, map_location='cpu')); own = g if g.startswith('FULL:') else own; s.files.append(fmd5(p))
            else: s.files.append(s.Q.PUB[s.J['start']][1])
            r.append(n.eval()); s.own.append(own)
        s.md5s = [netmd5(n) for n in r]; return [n.to(dev) for n in r]
    def fn(s, x, nets, dev, which=None): z = [(n, o) for n, o in zip(nets, s.own)]; z = z if which is None else [z[which]]; return (s.m0 if dev == 'mps' else s.m1)(x, z, s.torch, s.px.HW)
def head(A, dev): return dict(code=fmd5(ME), pid=os.getpid(), device=dev, windows=len(A.keys), names=md5(np.array(A.keys)), weights=A.md5s, files=getattr(A, 'files', None), started=time.strftime('%F %T'))
def gpu(A, d, p, spoil=None, dev='mps'):
    os.path.exists(f'{d}/{p}.json') and stop(f'pass {p} exists'); N = A.nets(dev); H = head(A, dev); R = {}; n = len(A.keys); t = time.time()
    for c, i in enumerate(range(n - 1, -1, -1) if p == 'A' else range(n)):
        x = A.x(i); u = others() if dev == "mps" else {}; M = A.fn(x, N, dev); v = others() if dev == "mps" else {}; M = np.array(M)
        if p == 'B' and spoil == i: M[0, 5, 7] += .5; print('window', i, 'changed on purpose (proof)')
        R[i] = dict(x=md5(x), maps=[md5(m) for m in M], finite=bool(np.isfinite(M).all()), others_ms={k: round((q - u.get(k, 0)) / 1e6, 1) for k, q in v.items() if q > u.get(k, 0)})
        if p == 'B': np.save(f'{d}/B_{i}.npy', M)
        if c % 20 == 0: print(p, 'window', c + 1, 'of', n, f'{time.time() - t:.0f} s', flush=True)
    [netmd5(q) for q in N] == H['weights'] or stop('the weights on the GPU changed'); put(f'{d}/{p}.json', dict(head=H, spoil=spoil, ended=time.strftime('%F %T'), maps=R)); print('PASS', p, n, 'windows', f'{time.time() - t:.0f} s')
def settle(A, d, dev='cpu'):
    a, b = (json.load(open(f'{d}/{p}.json')) for p in 'AB'); ha, hb = a['head'], b['head']; N = A.nets(dev); n, m = len(A.keys), len(N); h = head(A, dev)
    for k in ('code', 'names', 'weights', 'windows'): ha[k] == hb[k] == h[k] or stop('the two passes and this one differ in', k)
    ha['pid'] != hb['pid'] or stop('one process made both passes'); A_, B_ = a['maps'], b['maps']; all(A_[str(i)]['x'] == B_[str(i)]['x'] for i in range(n)) or stop('the input differs between the passes')
    U = [i for i in range(n) if A_[str(i)]['maps'] != B_[str(i)]['maps'] or not (A_[str(i)]['finite'] and B_[str(i)]['finite'])]; E = [i for i in range(n) if i not in U]; whole = len(U) > MANY * n; k = min(len(E), max(LEAST, math.ceil(SHARE * len(E)))); pick = [E[j] for j in np.random.default_rng(SEED).permutation(len(E))[:k]]
    use = {i: ('B', B_[str(i)]['maps']) for i in E}; info = {}; largest = 0.; miss = []; checked = 0
    def make(i):
        x = A.x(i); md5(x) == A_[str(i)]['x'] or stop('input', i); f = f'{d}/P_{i}.npy'; M = A.fn(x, N, dev); np.isfinite(M).all() or stop('window', i, 'is not finite on the processor'); np.save(f, M); use[i] = ('P', [md5(q) for q in M]); g = np.abs(np.load(f'{d}/B_{i}.npy').astype(np.float64) - M); g = np.where(np.isfinite(g), g, 9.); o = g > TOL; q = np.argwhere(o.any(0)); info[i] = dict(window=A.keys[i], pass_B_gap=[float(v) for v in g.reshape(m, -1).max(1)], readers_off=int(o.reshape(m, -1).any(1).sum()), box=[int(v) for v in (*q.min(0), *(q.max(0) + 1))] if len(q) else None, share_off=float(o.any(0).mean()), wrong='B' if len(q) else 'A or a last digit'); print('window', i, 'by the processor;', info[i], flush=True)
    for i in U: make(i)
    if not whole:
        for t, i in enumerate(pick):
            x = A.x(i); md5(x) == A_[str(i)]['x'] or stop('input', i); r = t % m; g = float(np.abs(A.fn(x, N, dev, r)[0].astype(np.float64) - np.load(f'{d}/B_{i}.npy')[r]).max()); checked += 1; largest = max(largest, g); print('sample', t + 1, 'of', k, 'window', i, 'reader', r, f'{g:.1e}', flush=True)
            if not g <= TOL: miss.append(i); break
    whole = whole or bool(miss)
    if whole: [make(i) for i in range(n) if use.get(i, ('', 0))[0] != 'P']
    r = dict(windows=n, readers=m, unequal=len(U), by_processor=sum(v[0] == 'P' for v in use.values()), sampled=checked, sample_largest=largest, sample_missed=miss, whole_read_on_processor=whole, spoiled_on_purpose=b['spoil'])
    put(f'{d}/SETTLED.json', dict(counts=r, code=h['code'], weights=h['weights'], files=h['files'], names=h['names'], passes={p: fmd5(f'{d}/{p}.json') for p in 'AB'}, unequal=U, info=info, use={str(i): dict(src=v[0], maps=v[1], x=A_[str(i)]['x']) for i, v in use.items()}, ended=time.strftime('%F %T'))); print('SETTLED', json.dumps(r)); return r
class Maps:
    """stands in for score_ft.maps: finds the window by its input, the readers by their weights"""
    def __init__(s, d): s.d = d; s.J = json.load(open(f'{d}/SETTLED.json')); s.J['code'] == fmd5(ME) or stop('settled with another safe_twice.py'); s.by = {v['x']: (i, v) for i, v in s.J['use'].items()}; s.seen = set(); s.w = None
    def __call__(s, x, nets, torch, HW):
        if s.w is None: s.w = [netmd5(n) for n, _ in nets]; s.w == s.J['weights'] or stop('the scorer holds other readers, or another order')
        h = md5(x); h in s.by or stop('a window that was never settled'); i, v = s.by[h]; M = np.load(f"{s.d}/{v['src']}_{i}.npy"); [md5(q) for q in M] == v['maps'] or stop('a stored map changed'); s.seen.add(i); return M
def main(c, job, d, *a):
    d = os.path.abspath(d); os.makedirs(d, exist_ok=True); J = json.load(open(job))
    if c == 'list': A = ScoreFt(J, d, True); put(f'{d}/WINDOWS.json', dict(windows=A.keys)); print(len(A.keys), 'windows'); return
    if c == 'gpu': gpu(ScoreFt(J, d), d, a[0], J.get('spoil')); return
    if c == 'settle': settle(ScoreFt(J, d), d); return
    if c == 'score':
        import torch, runpy; sys.path.insert(0, F); import score_ft as S; M = Maps(d); M.J['counts']['spoiled_on_purpose'] is None or 'PROOF' in ' '.join(a) or stop('a proof run; its scores may only go to a file named PROOF'); S.maps = M; lite(S.Q.imp('read_p4m').R.cg5, names_of(J['list'])); t0 = torch.nn.Module.to; torch.nn.Module.to = lambda m, *b, **k: m if b and str(b[0]).startswith('mps') else t0(m, *b, **k); torch.mps.set_per_process_memory_fraction = lambda *_: None      # no GPU in this step
        sys.argv = list(a); sys.path.insert(0, os.path.dirname(os.path.abspath(a[0])))
        if os.path.basename(a[0]) == 'score_ft.py': a[1] == 'score' or stop('score only'); S.score(*a[2:])
        else: runpy.run_path(a[0], run_name='__main__')
        len(M.seen) == M.J['counts']['windows'] or stop('the scorer asked for', len(M.seen), 'of', M.J['counts']['windows'], 'windows: its scores are VOID'); print('SAFE:', json.dumps(M.J['counts']), '| SETTLED.json', fmd5(f'{d}/SETTLED.json'), '| code', fmd5(ME))
if __name__ == '__main__': main(*sys.argv[1:])
