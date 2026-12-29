"""Builds code/obs_twin_v5d.py from obs_v5d.py e3731f33 with EXACTLY the replacements of code/make_obs_twin.py (8243ba15), which built obs_twin_v5b.py from obs_v5b.py.
That script is read and its rep(...) calls are re-run on the v5d text; every pattern must occur exactly once. Checks that the v5b twin is reproduced byte for byte too."""
import ast, hashlib
S = 'LABS/first_painters/code/'; m5 = lambda s: hashlib.md5(s.encode()).hexdigest(); src = open(S + 'make_obs_twin.py').read(); assert m5(src) == '8243ba154e652417d60f9694f4a390d9'
R = [tuple(ast.literal_eval(a) for a in n.value.args) for n in ast.parse(src).body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, 'id', '') == 'rep']; assert len(R) == 5
def build(t):
    for a, b in R: assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
    return t
b = open(S + 'obs_v5b.py').read(); assert m5(b) == 'c990676c21bb3f2c25c6c790abb372b9' and m5(build(b)) == 'a88352dae5c037b22912acef0692d994', 'v5b twin not reproduced'
d = open(S + 'obs_v5d.py').read(); assert m5(d) == 'e3731f335b96fb789e9128b325cf590d'; t = build(d); open(S + 'obs_twin_v5d.py', 'w').write(t); print('obs_twin_v5d.py', m5(t))
