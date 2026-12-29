import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r5_sharp as S; from scipy import stats; S.RULES = ('today', 'satt')
C = {'filed worst, 4 rows six': ('six', 4, dict(q=.5, share=0., s=.0096)), 'filed worst, 3 rows six': ('six', 3, dict(q=.2, share=0.)), 'filed worst, 3 rows four': ('four', 3, dict(q=.5, share=.5, s=.0096)), 'NEW all luck shared, 4 rows six': ('six', 4, dict(q=1., share=0.)), 'NEW all shared, loud, 4 rows six': ('six', 4, dict(q=1., share=0., s=.0096)), 'NEW places .0045, half shared, 4 six': ('six', 4, dict(q=.5, share=0., s=.0096, P=.0045)), 'NEW half shared, 3 rows three': ('three', 3, dict(q=.5, share=0., s=.0096))}
for nm, (d, m, k) in C.items():
    a = {u: 0. for u in S.RULES}; N = 4
    for i in range(N):
        o = S.sim(d, m, true=0., W=4000, seed=50 + i, **k)
        for u in a: a[u] += o[u][1] / N
    print(f'{nm:38s}', ' '.join(f"{u} {v:.4f} [{stats.beta.ppf(.025, max(v * 16000, 1), 16001 - v * 16000):.4f}, {stats.beta.ppf(.975, v * 16000 + 1, max(16000 - v * 16000, 1)):.4f}]" for u, v in a.items()), flush=True)
