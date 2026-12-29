"""lab learned4 mk4f.py: see4f.py = see4c.py 334532ed with lab speed's fastcpu (the checker's PASS 09:45:57) switched on, by these named replacements only. Letters, arms, scores, words, output files: unchanged. Lock: LOCK_SEE4F.txt"""
import hashlib; L4 = 'LABS/learned4'; b = open(f'{L4}/code/see4c.py', 'rb').read(); assert hashlib.md5(b).hexdigest() == '334532ed4d9955ad3374343075a7c24e'; s = b.decode()
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
r("LOCK_SEE4C.txt').read(); assert 'PASS' in t and MD(f'{L4}/code/see4c.py')", "LOCK_SEE4F.txt').read(); assert 'PASS' in t and MD(f'{L4}/code/see4f.py')")
r("def letters(S):", """def fast():
    \"\"\"lab speed's fastcpu.py 6213c65a: same numbers to rounding, about 2 times faster; after lean3d.on() (lab speed 09:52:53)\"\"\"
    d = 'LABS/speed/check1'; assert (MD(f'{d}/fastcpu.py'), MD(f'{d}/fastcpu.dylib')) == ('6213c65aa7f6f2dc736f7f442eea0729', 'c2bfad1ff8731e192f163eb4265431d6'); sys.path.insert(0, d); import fastcpu; fastcpu.on(); return fastcpu
def same():
    \"\"\"made-up noise only, no letter: scores with fastcpu off and on, readers 511 to 513 and argus3; bar 1e-4 on a probability\"\"\"
    import torch, time as T; torch.set_num_threads(1); import proof as P; S = side(); i = letters(S)[0]; k = S.sd[i] <= 0; V = np.random.default_rng(3).normal(100, 30, (3, 17, 128, 128)).astype(np.float32); bad = 0; M = {e: P.reader(e) for e in (511, 512, 513)}; go = lambda: {e: score(m, px.smooth, V, ['a', 'b', 'c'], [], (100., 30.), k, k)[0] for e, (m, px) in M.items()}; t = T.process_time(); a = go(); t1 = T.process_time(); FC = fast(); b = go(); t2 = T.process_time(); FC.off()
    for e in a: d = float(np.abs(np.array(a[e]) - np.array(b[e])).max()); bad += d > 1e-4; print('PASS' if d <= 1e-4 else 'FAIL', e, f'largest difference {d:.1e}')
    print(f'small readers {t1 - t:.1f} s without, {t2 - t1:.1f} s with', FC.COUNT); sys.path[:0] = ['LABS/first_painters/code', 'LABS/firstink/code']; import a3k0, lean3d; a3k0.load('cpu', 1); lean3d.on(); z = torch.from_numpy(a3k0.norm(np.random.default_rng(4).normal(100, 30, (28, 256, 256)).astype(np.float32)[:NZ()]))[None, None]
    def g():
        with torch.no_grad(): return torch.sigmoid(a3k0.fwd(z).float()).numpy()
    t = T.process_time(); p = g(); t1 = T.process_time(); FC.on(); q = g(); t2 = T.process_time(); d = float(np.abs(p - q).max()); bad += d > 1e-4; print('PASS' if d <= 1e-4 else 'FAIL', f'argus3 largest difference {d:.1e}; {t1 - t:.1f} s without, {t2 - t1:.1f} s with', FC.COUNT); sys.exit(bool(bad))
def NZ(): return 17          # layers in a stored crop
def letters(S):""")
r("import proof as P; m, px = P.reader(int(seed)); sm = px.smooth", "import proof as P; m, px = P.reader(int(seed)); sm = px.smooth; FC = fast()")
r("print(seed, len(J), 'letters', f'{time.time() - t0:.0f} s', flush=True)", "print(seed, len(J), 'letters', f'{time.time() - t0:.0f} s', FC.COUNT, flush=True)")
r("lean3d.on(); S = side();", "lean3d.on(); FC = fast(); S = side();")
r("/ 1e9:.1f} GB', flush=True)\n    if dry", "/ 1e9:.1f} GB', FC.COUNT, flush=True)\n    if dry")
r("argus=argus, read=read, test=test,", "argus=argus, read=read, test=test, same=same,"); r('"""lab learned4 see4c.py = see4.py', '"""lab learned4 see4f.py = see4c.py with fastcpu (code/mk4f.py). see4c.py = see4.py'); open(f'{L4}/code/see4f.py', 'w').write(s); print('see4f.py', hashlib.md5(s.encode()).hexdigest())
