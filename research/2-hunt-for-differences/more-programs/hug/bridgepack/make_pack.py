"""hugpaint bridge pack for the painter lab (made-up data only, no CT): 6 cases of (Xc, Kc, s, c, core, rho, D) from hugpaint.py 276eb3e2, mode 'sub', prof (.1867, .2104), offs (1, 2), w = Kc."""
import sys, hashlib, numpy as np, cv2, importlib.util as IU
P = 'LABS/surface/hugpaint.py'; md = hashlib.md5(open(P, 'rb').read()).hexdigest(); assert md == '276eb3e26bc4b199a5daeac5bbaa628c', md
sp = IU.spec_from_file_location('hugpaint', P); HP = IU.module_from_spec(sp); sp.loader.exec_module(HP)
rng = np.random.default_rng(20261218); out = {}
for i in range(6):
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32); surf = 6 + 1.5 * np.sin(xx / (12 + 3 * i)) + 1.2 * np.cos(yy / (17 + 2 * i)) + .4 * i / 5
    zz = np.arange(17, dtype=np.float32)[:, None, None]; Xc = (70 + 110 / (1 + np.exp(-(zz - surf[None]) * 1.5)) + rng.normal(0, 4, (17, 160, 160))).astype(np.float32)
    Xc = np.stack([cv2.GaussianBlur(x, (0, 0), 1.) for x in Xc]).astype(np.float32)
    Kc = np.zeros((160, 160), np.uint8)
    if i % 2 == 0: cv2.ellipse(Kc, (80, 80), (30 + 3 * i, 18 + i), 15 * i, 0, 360, 1, -1)
    else: cv2.line(Kc, (40, 50 + i), (120, 110 - i), 1, 9); cv2.line(Kc, (50, 120), (110, 40 + 2 * i), 1, 7)
    Kc = Kc.astype(bool); s = 5.6 + .35 * i; c = 1.3 - .1 * i
    core = HP.core_of(Kc); r = HP.relief(Xc, core); rho = r[0] if isinstance(r, tuple) else r
    D = HP.delta(Xc, Kc, Kc.astype(float), s, c, rho, (.1867, .2104), (1, 2), 'sub')
    out.update({f'X{i}': Xc, f'K{i}': Kc, f's{i}': np.float64(s), f'c{i}': np.float64(c), f'core{i}': core, f'rho{i}': np.asarray(rho, np.float32), f'D{i}': np.asarray(D, np.float32)})
np.savez('HUGPAINT_BRIDGE.npz', **out); open('HUGPAINT_MD5.txt', 'w').write(f'hugpaint.py {md}\nmake_pack.py {hashlib.md5(open(__file__, "rb").read()).hexdigest()}\n')
print('saved', hashlib.md5(open('HUGPAINT_BRIDGE.npz', 'rb').read()).hexdigest(), 'D sums', [round(float(out[f"D{i}"].sum()), 2) for i in range(6)])
