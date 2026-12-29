"""bigmap.py (lab scale128), the test page and the judge's the test rules: whole windows mapped by one finished reader, as a program of its own, after the training.
  map LOOK OUT TAG WEIGHTS KIND PASS     KIND = H (107 M), D (10 M) or S (REAL1's small reader); PASS 1 writes OUT/LOOK__<TAG>.npy and the md5 of every window's 32-bit answers, PASS 2 runs the windows in reverse order in a new process and writes only the md5s
  same OUT TAG                            which windows came out bit for bit equal -> OUT/LOOK__<TAG>.json
  test                                    self-checks on made-up windows (no scan, no label)
LOOK holds scans and papyrus masks under numbers (PLACE.npy, p000.npy ..) and INDEX.json with each window's median and spread. No name, no label, no letter list.
Every reader sees the same crops: 128 px every 64 px, the middle 64 px kept, because no net saw more papyrus at once in training. 32 bit throughout: the bigger readers' half precision for training is switched off here."""
import sys, os, contextlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, hashlib, numpy as np
AT = [(y, x) for y in range(0, 897, 64) for x in range(0, 897, 64)]
def answers(n, v, st, pap, DEV, torch, KB, bs=45):
    """one window (17,1024,1024) -> raw answers, 32 bit; nan where no crop's middle lies or where the middle holds no papyrus"""
    o = np.full((1024, 1024), np.nan, np.float32); v = (torch.from_numpy(np.array(v)).to(DEV).float() - st[0]) / st[1]; at = [(y, x) for y, x in AT if pap[y + 32:y + 96, x + 32:x + 96].any()]
    for a in range(0, len(at), bs):
        with torch.no_grad(): u = KB.out(n, torch.stack([v[:, y:y + 128, x:x + 128] for y, x in at[a:a + bs]])).cpu().numpy()
        u.dtype == np.float32 or sys.exit('REFUSED: not 32 bit')
        for (y, x), q in zip(at[a:a + bs], u): o[y + 32:y + 96, x + 32:x + 96] = q[32:96, 32:96]
    return o
def exact(torch):
    """32 bit and repeatable: no automatic half precision, no 19-bit shortcuts, fixed algorithms"""
    torch.autocast = lambda *a, **k: contextlib.nullcontext(); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
def load(f, kind, DEV):
    import big1 as B; R2, px, a2, torch = B.Q.frozen(); exact(torch); n = B.reader(px, a2, 0, None if kind == 'S' else kind, torch); n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); n = n.to(DEV).float().eval()
    def full(m, x, y): (y.dtype if torch.is_tensor(y) else torch.float32) == torch.float32 or sys.exit(f'REFUSED: {type(m).__name__} answers in {y.dtype}, not in 32 bit')
    [m.register_forward_hook(full) for m in n.modules()]; return n, torch, B.KB          # every layer of the net is watched, not only its last answer
def cmd_map(lk, out, tag, w, kind, pas, only=None):
    t = time.time(); DEV = os.environ.get('DEV', 'cuda'); I = json.load(open(f'{lk}/INDEX.json')); n, torch, KB = load(w, kind, DEV); N = len(I['stats']); M = {}; O = None if pas == '2' else np.full((N, 1024, 1024), np.nan, np.float16); order = [i for i in range(N) if only is None or i in only]
    for i in order[::-1] if pas == '2' else order:
        v, p = (np.load(f'{lk}/{c}{i:03d}.npy', mmap_mode='r') for c in 'wp'); o = answers(n, v, I['stats'][i], np.unpackbits(p, axis=-1).astype(bool), DEV, torch, KB); M[f'{i:03d}'] = hashlib.md5(o.tobytes()).hexdigest()
        if O is not None: O[i] = o
    O is None or np.save(f'{out}/LOOK__{tag}.npy', O); json.dump(dict(windows=M, weights=hashlib.md5(open(w, 'rb').read()).hexdigest(), kind=kind, device=DEV, torch=torch.__version__, sec=round(time.time() - t, 1)), open(f'{out}/LOOK__{tag}__pass{pas}.json', 'w')); print('MAPPED', tag, 'pass', pas, len(M), 'windows', f'{time.time() - t:.0f} s', flush=True)
def cmd_same(out, tag):
    a, b = (json.load(open(f'{out}/LOOK__{tag}__pass{p}.json')) for p in '12'); a['weights'] == b['weights'] and set(a['windows']) == set(b['windows']) or sys.exit('REFUSED: the two passes do not belong together'); off = sorted(k for k in a['windows'] if a['windows'][k] != b['windows'][k]); json.dump(dict(tag=tag, windows=len(a['windows']), not_equal=off), open(f'{out}/LOOK__{tag}.json', 'w')); print('TWICE', tag, len(a['windows']) - len(off), 'of', len(a['windows']), 'windows equal bit for bit', ('NOT: ' + ' '.join(off)) if off else ''); return off
def cmd_test():
    import tempfile, subprocess; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); import big1 as B; R2, px, a2, torch = B.Q.frozen(); g = np.random.default_rng(7); env = dict(os.environ, DEV='cpu')
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        lk = f'{d}/look'; os.makedirs(lk); P = np.zeros((2, 1024, 1024), bool); P[0, 300:460, 200:420] = True; P[1, 700:, 900:] = True; V = g.integers(60, 200, (2, 17, 1024, 1024)).astype(np.uint8); [(np.save(f'{lk}/w{i:03d}.npy', V[i]), np.save(f'{lk}/p{i:03d}.npy', np.packbits(P[i], axis=-1))) for i in (0, 1)]; json.dump(dict(stats=[[120., 40.], [110., 30.]]), open(f'{lk}/INDEX.json', 'w')); n = B.reader(px, a2, 5, None, torch); torch.save(n.state_dict(), f'{d}/S.pt'); me = os.path.abspath(__file__)
        for p in '12': subprocess.run([sys.executable, '-B', me, 'map', lk, d, 'T', f'{d}/S.pt', 'S', p], env=env, check=True)
        O = np.load(f'{d}/LOOK__T.npy'); off = cmd_same(d, 'T'); say('two processes, one of them in reverse order: bit for bit equal', off == [])
        with torch.no_grad(): u = B.KB.out(n.eval(), (torch.from_numpy(V[0][:, 320:448, 256:384].copy()).float()[None] - 120) / 40)[0].numpy()
        s = lambda a: 1 / (1 + np.exp(-a.astype(np.float64))); say('each crop\'s middle sits in its place, within .001 after storing', np.abs(s(O[0, 352:416, 288:352]) - s(u[32:96, 32:96])).max() < 1e-3); k = np.isfinite(O[0]); say('only middles that hold papyrus are looked at, and none of them is missed', (k | ~P[0]).all() and k.mean() < .15 and not np.isfinite(O[1][:, 992:]).any())
        J = json.load(open(f'{d}/LOOK__T__pass2.json')); J['windows']['001'] = '0' * 32; json.dump(J, open(f'{d}/LOOK__T__pass2.json', 'w')); say('a window that differs is named', cmd_same(d, 'T') == ['001'])
        B.KB.NET['D'] = lambda: B.KB.Reader(48, 2); m = B.reader(px, a2, 5, 'D', torch).eval(); torch.nn.init.normal_(m.addon.o.weight, 0, .1); z = torch.randn(2, 17, 128, 128); old = torch.autocast
        with torch.no_grad(): a = B.KB.out(m, z); exact(torch); b = B.KB.out(m, z); torch.autocast = old
        say('without automatic half precision the bigger net gives the same 32-bit answers here', torch.equal(a, b) and b.dtype == torch.float32)
        torch.save(m.state_dict(), f'{d}/D.pt'); q, _, _ = load(f'{d}/D.pt', 'D', 'cpu'); B.KB.out(q, z); l = q.addon.o; keep = l.forward; l.forward = lambda x: keep(x).half()          # the untouched net passes, then one layer is made to answer in 16 bit
        try: B.KB.out(q, z); hit = ''
        except SystemExit as e: hit = str(e)
        torch.autocast = old; say('a layer that answers in half precision stops the mapping', '32 bit' in hit)
    print(f'{sum(ok)} of {len(ok)} PASS; {B.R.foot():.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(map=cmd_map, same=cmd_same, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
