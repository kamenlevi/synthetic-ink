"""mk_dv6b.py SRC_MD5: dv6b.py = round 6's dv.py + ONE change, for looks made of real ink cut into blocks (lab match's painter by example). If the look module has a function bare(...), then every stroke painted in one view gets, in the OTHER view of the pair,
bare papyrus cut and joined in the same way: same stroke, same seed, same call. So a blank label that is the twin of an ink label differs from it by the ink alone, not by 'pasted or not'. A look module without bare() runs dv.py's lines unchanged."""
import hashlib, sys, os
H = os.path.dirname(os.path.abspath(__file__)); t = open(f'{H}/dv.py').read(); m = hashlib.md5(t.encode()).hexdigest(); m == sys.argv[1] or sys.exit(f'dv.py is {m}, not {sys.argv[1]}')
def put(old, new): global t; t.count(old) == 1 or sys.exit(f'{t.count(old)} x: {old[:90]}'); t = t.replace(old, new)
put('def fe3_dv(B, k, m, s_, K, p, X15):', '''def bare_dv(B, k, s_, K, p, X15):
    """round 6b: the look module's own bare twin of fe3_dv's Ci paint, for the other view; None if the look has none"""
    if 'ci' not in p or not hasattr(MODS['Ci'], 'bare') or s_ < 0: return None
    K = np.asarray(K, bool); w = w_dv(K, p['g'], X15); O = MODS['Ci'].bare(B, K, w, int(s_) + int(p['j']), k, p['ci'], **{q: MODS['Ci_args'][q] for q in ('tab', 'tab_md5')}, **(dict(crop=p.get('crop', p['ci'])) if getattr(MODS['Ci'], 'CROP', False) else {}))
    (O.shape == B.shape and np.isfinite(O).all() and not O[:, ~(w > 0)].any()) or (_ for _ in ()).throw(AssertionError('dv Ci: bare twin outside the reach')); return O
def fe3_dv(B, k, m, s_, K, p, X15):''')
put("O = fe3_dv(B, k, m, sg, K, p, X15); v = 0 if g % 2 else 1; D2[v] += O; LT.append(", "O = fe3_dv(B, k, m, sg, K, p, X15); v = 0 if g % 2 else 1; D2[v] += O; T_ = bare_dv(B, k, sg, K, p, X15); T_ is None or np.add(D2[1 - v], T_, out=D2[1 - v]); LT.append(")
put("D2[v] += fe3_dv(B, k, X15.supp(K), sg, K, p, X15); LT.append(", "D2[v] += fe3_dv(B, k, X15.supp(K), sg, K, p, X15); T_ = bare_dv(B, k, sg, K, p, X15); T_ is None or np.add(D2[1 - v], T_, out=D2[1 - v]); LT.append(")
put('"""ROUND 6 (lab round6, made by mk_dv6.py', f'"""ROUND 6b (made by mk_dv6b.py from {m}: + the bare twin of a pasted look).\nROUND 6 (lab round6, made by mk_dv6.py'); compile(t, 'dv6b', 'exec'); open(f'{H}/dv6b.py', 'w').write(t); print('dv6b.py', hashlib.md5(t.encode()).hexdigest())
