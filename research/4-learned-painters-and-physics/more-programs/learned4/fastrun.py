"""lab learned4 fastrun.py PROGRAM ARGS..: runs one of my passed programs UNCHANGED with lab speed's fastcpu (6213c65a, the checker's PASS 09:45:57) switched on; no reader, no letter of its own. 'fastrun.py test' = the whole painter with its linear tables (crops of big/T_cardlin.pt, painter = the kept state of step 2,400; the first try used an untrained network whose output is 0 and so said nothing about it), one forward pass a switch, with and without: bar 1e-4 of the spread (the card's bar was 1e-3), and the time of both"""
import sys, os, hashlib, runpy
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
D = 'LABS/speed/check1'; L4 = 'LABS/learned4'; m = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); assert (m(f'{D}/fastcpu.py'), m(f'{D}/fastcpu.dylib')) == ('6213c65aa7f6f2dc736f7f442eea0729', 'c2bfad1ff8731e192f163eb4265431d6'); sys.path.insert(0, D); import fastcpu
OK = ('states4c.py', 'ratio4c.py', 'paint4c.py', 'copies4c.py', 'critic.py')
if sys.argv[1] == 'test':
    sys.argv = ['x', 'none']; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']; import time, torch, gen4c as G; torch.set_num_threads(1); z = torch.load(f'{L4}/big/T_cardlin.pt'); M = G.Net(); M.load_state_dict(torch.load(f'{L4}/big/G4C_B_0_0_s2400.pt', map_location='cpu', weights_only=False)['E']); M.eval(); x, R, K = (z[k][:8] for k in 'xRK'); bad = 0
    for lam in (4., .5, -4.):
        for w in (0., 1.):
            L = torch.full((8,), lam); a, s = (v[:, None, None, None] for v in G.al(L)); e = torch.randn(x.shape, generator=torch.Generator().manual_seed(7)); q = torch.where(R[:, None] > 0, a * x + s * e, x); o, t = [], []
            for f in (0, 1):
                fastcpu.on() if f else fastcpu.off(); t0 = time.process_time()
                with torch.no_grad(): o.append(M(q, R, K, torch.full((8,), w), L))
                t.append(time.process_time() - t0)
            d = float((o[0] - o[1]).abs().max() / o[0].std()); bad += d > 1e-4; print('PASS' if d <= 1e-4 else 'FAIL', f'noise level {lam:+.1f}, switch {w:.0f}: largest gap {d:.1e} of the spread; {t[0]:.2f} s without, {t[1]:.2f} s with', flush=True)
    q = torch.zeros(1, 17, 96, 96); L = torch.zeros(1); A = M(q + 1, q[:, 0] + 1, q[:, 0] + 1, L + 1, L); N = next(p for n, p in M.named_parameters() if p.ndim == 4 and p.shape[1] >= 48); o = N.detach().clone(); N.data.mul_(1.1); g = float((M(q + 1, q[:, 0] + 1, q[:, 0] + 1, L + 1, L) - A).abs().max()); N.data.copy_(o); bad += g == 0; print('PASS' if g else 'FAIL', f'the network does take part: 10 % more weight in one layer moves the output by {g:.1e}'); print(fastcpu.COUNT); sys.exit(bool(bad))
f = sys.argv[1]; assert os.path.basename(f) in OK and os.path.dirname(os.path.abspath(f)) == f'{L4}/code'; fastcpu.on(); sys.argv = sys.argv[1:]
try: runpy.run_path(f, run_name='__main__')
finally: print('fastcpu', fastcpu.COUNT, flush=True)
