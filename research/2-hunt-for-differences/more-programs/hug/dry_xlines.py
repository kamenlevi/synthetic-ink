"""dry: hug_meter.xlines and profiles on MADE-UP features only (no CT, no real number): REAL ~ N(0.3,1), N1/N23/RING ~ N(0,1), arms between; checks it runs and the gate/words logic fires sensibly."""
import sys, numpy as np; sys.argv = sys.argv[:1]
import hug_meter as HM
rng = np.random.default_rng(1); n = 300; d = 24; place = np.array([f'p{i % 30}' for i in range(n)]); half = np.where(np.arange(n) % 30 < 15, 'P1', 'P2')
F = {k: rng.normal(0, 1, (n, d)) for k in ('N1', 'N23', 'RING_N1')}; F['REAL'] = rng.normal(.4, 1, (n, d)); F['RING_OWN'] = rng.normal(.4, 1, (n, d))
for i, a in enumerate(HM.ARMS + ('MR',)): F[a] = rng.normal(.4 * i / 7, 1, (n, d))
F['HUG1s'] = rng.normal(.38, 1, (n, d)); CL = {a: np.zeros(n) for a in HM.ARMS + ('MR',)}
HM.xlines(F, place, half, CL); HM.profiles(F, place)
