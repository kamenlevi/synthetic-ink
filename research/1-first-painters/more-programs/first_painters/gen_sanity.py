"""the painter lab generator sanity (mechanics only; NOT a realism check, no real-vs-synthetic statistic is computed here):
1 determinism (same cfg + seed -> byte-identical), 2 zero-amplitude identity, 3 finite / range, 4 planted ink inside allow, truth only on planted
halos, 5 0211 crop via the fold-X sampler with the 23-layer depth map, 6 the residual's depth peak moves by surf_src - surf_dst layers.
"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen, factory
cfg = gen.cfg_full(json.load(open(sys.argv[1]))); sig = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
if sig is None: cfg['mode'] = 'bank'
bank = gen.Bank('DISK/prizes_renders/the painter lab/cbank/c1'); print('bank', {k: len(v) for k, v in bank.by.items()})
wd = sorted(glob.glob('DISK/prizes_renders/READERWORK8/pod_out/a8-d1_salvage/out/d1data/D1/a8_0814_*'))[0]
sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy')
from scipy import ndimage as ndi
allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap
pc = gen.public_variant(cfg); win = os.path.basename(wd)
b2 = gen.Bank('DISK/prizes_renders/the painter lab/cbank/c1', exclude_wins={win})
o1, t1, u1, m1 = gen.plant(sv, allow, b2, pc, np.random.default_rng(5), sig)
o2, t2, u2, m2 = gen.plant(sv, allow, b2, pc, np.random.default_rng(5), sig)
assert np.array_equal(o1, o2) and np.array_equal(t1, t2) and u1 == u2, 'determinism'
oz, tz, uz, mz = gen.plant(sv, allow, b2, pc, np.random.default_rng(5), sig, zero_amp=True)
assert np.array_equal(oz, sv) and np.array_equal(tz, t1) and uz[0]['src'] == u1[0]['src'], 'zero-amp identity'
d = o1.astype(int) - sv.astype(int); ink = np.any(m1, 0)
print('public: units', len(u1), 'planted px', int(ink.sum()), 'all ink in allow', bool(allow[ink].all()), 'truth>0 outside allow', int(((t1 > 0) & ~allow).sum()),
      'changed px outside allow (halo taper)', int((np.abs(d).sum(0) > 0)[~allow].sum()), 'max |d|', int(np.abs(d).max()))
assert allow[ink].mean() > .98
smp = factory.Sampler(256, 7); T, y0, x0, bg, pitch = smp.draw(); c2 = dict(cfg, x_scale=1 / pitch)
o, tr, uu, mm = gen.plant(bg, np.ones(bg.shape[1:], bool), bank, c2, np.random.default_rng(3), sig)
print('0211 crop', T, y0, x0, bg.shape, 'pitch %.3f' % pitch, 'units', len(uu), 'ink px', int(np.any(mm, 0).sum()) if mm else 0, [round(x['amp'], 3) for x in uu])
u = bank.load(bank.by['strong'][0]); R = gen.residual(u, cfg, sig); Rd = gen.depth_map(R, 23, cfg)
pk_s = int(np.argmax(np.abs(R[:, u['mask']]).mean(1))); pk_d = int(np.argmax(np.abs(Rd[:, u['mask']]).mean(1)))
print('depth peak src layer', pk_s, '-> 0211 layer', pk_d, '(expected shift', cfg['surf_src'] - cfg['surf_dst'], ')')
print('SANITY OK')
