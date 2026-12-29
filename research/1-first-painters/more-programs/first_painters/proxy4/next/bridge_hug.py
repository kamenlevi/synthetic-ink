"""Bridge: hugsub.py (the painter lab) against hugpaint.py 276eb3e2's own outputs on made-up canvases (a pack its owner wrote). core equal exactly; rho and D within 1e-4 raw units, else STOP.
"""
import sys, os, re, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hugsub as HS, hashlib
Z = np.load(sys.argv[1], allow_pickle=False); ids = sorted({int(m.group(1)) for k in Z.files for m in [re.fullmatch(r'X(\d+)', k)] if m}); out = [f'pack {hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest()} hugsub {hashlib.md5(open(HS.__file__, "rb").read()).hexdigest()} cases {len(ids)}']; ok = len(ids) > 0
for i in ids:
    X, K, s, c = Z[f'X{i}'], Z[f'K{i}'].astype(bool), float(Z[f's{i}']), float(Z[f'c{i}']); core = HS.core_of(K); rho = HS.relief(X, Z[f'core{i}'].astype(bool)); D = HS.delta(X, K, K.astype(float), s, c, Z[f'rho{i}'])
    D2 = HS.delta(X, K, K.astype(float), s, c, rho); e1 = int((core != Z[f'core{i}'].astype(bool)).sum()); e2 = float(np.abs(rho - Z[f'rho{i}']).max()); e3 = float(np.abs(D - Z[f'D{i}']).max()); e4 = float(np.abs(D2 - Z[f'D{i}']).max())
    g = e1 == 0 and e2 <= 1e-4 and e3 <= 1e-4 and e4 <= 1e-4; ok &= g; out.append(f'case {i}: core px differing {e1}; rho max diff {e2:.3g}; D max diff (their rho) {e3:.3g}, (our rho) {e4:.3g}; D sum {float(Z[f"D{i}"].sum()):.3f} -> {"PASS" if g else "FAIL"}')
out.append('BRIDGE ' + ('PASSED' if ok else 'FAILED: STOP')); open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
