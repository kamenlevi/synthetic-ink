"""tiny made-up check of side(), lines() and beside(); opens no data"""
import sys; sys.path.insert(0, 'LABS/synth/linegap'); from linegap2 import *
cl = np.zeros((1024, 1024), bool); cl[100:300, ::3] = 1; cl[660:860, ::3] = 1
print('line, gap, near edge, top:', side(cl, 200, 500, 530), side(cl, 480, 500, 530), side(cl, 310, 500, 530), side(cl, 50, 500, 530)); c2 = cl.copy(); c2[450:500, ::8] = 1; print('damaged line in the gap, letter beside it (must be 2):', side(c2, 380, 500, 530)); c3 = cl.copy(); c3[450:500, ::20] = 1; print('thin marks, 5 % rows (must be 3):', side(c3, 380, 500, 530))
q = np.random.default_rng(1); g = np.repeat([0, 1], 100); pl = np.array([f'p{i % 40}' for i in range(200)]); N = {a: q.normal(.5, .1, (3, 200)) for a in ('PUB', 'DVA4', 'AR')}; L = {a: N[a] + q.normal(0, .02, (3, 200)) + v for a, v in (('PUB', 0), ('DVA4', .04), ('AR', .14))}
O = lines({a: L[a] - N[a] for a in L}, g, pl, nb=200); O.update(beside(L, N, g, pl)); show(O)
