"""No ink at all: bare papyrus in place of the painted letter. The critic's missing control, never a candidate."""
NAME, ORDER, STRENGTH, TARGET, OFF, TRUTH = 'zero', 0, True, [], dict(k=1.), dict(k=0.)
def apply(E, K, M, B, st, w, p, r, x): return E * p['k']
def fit(c): return dict(k=0.)
