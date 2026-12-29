"""One model at a time, the checked files' own text with named replacements, nothing else (the judge the test rules.
  dialwrap.py rule1 CALIB            dialrule.py 4175d3e1 for model 1 only, 22 components, seed 36 (model 0's 34 is used up)
  dialwrap.py shape M CALIB PROFILES T     dial.py e3a87175's shape mode for model M only; T = its own 22-component dial T, also for the cross-fitted screen (both sets have >= 17 components)"""
import sys, hashlib; H = 'LABS/first_painters/code/cgen4'
def take(n, md, R):
    t = open(f'{H}/{n}').read(); assert hashlib.md5(t.encode()).hexdigest().startswith(md), n
    for a, b in R: assert t.count(a) == 1, (a, t.count(a)); t = t.replace(a, b)
    return t
sys.path.insert(0, H); me = hashlib.md5(open(__file__, 'rb').read()).hexdigest(); print('dialwrap.py', me, sys.argv[1:]); g = {'__name__': '__main__'}
if sys.argv[1] == 'rule1': n = 'dialrule.py'; t = take(n, '4175d3e1', [('((0, 22), (1, 22), (1, 12))', '((1, 22),)'), ('default_rng(34)', 'default_rng(36)')]); a = [n, sys.argv[2]]
else: n = 'dial.py'; M, C, P, T = sys.argv[2:6]; t = take(n, 'e3a87175', [("np.load(f'{RUN}/PROFILES.npz'); sp", f"np.load({P!r}); sp"), ("rg = np.random.default_rng(3201)\n", "rg = np.random.default_rng(3201); ONLY = %d\n" % int(M)), ("for f in (1, 0):\n        C, u, _", "for f in (ONLY,):\n        C, u, _")]); a = [n, 'shape', C, T, T, T]
g['__file__'] = f'{H}/{n}'; sys.argv = a; exec(compile(t, g['__file__'], 'exec'), g)
