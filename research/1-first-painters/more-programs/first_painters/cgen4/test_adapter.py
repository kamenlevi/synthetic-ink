""""""
import sys, os, json, time, glob, shutil, copy; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch, cv2, gen_cgen4 as g; from scipy import ndimage as ndi
torch.set_num_threads(6); torch.use_deterministic_algorithms(True); cv2.setNumThreads(1); S = g._S; Z = g._fz; D = f'{S}/data/cgen4/adapter_dry'; C = {k: json.load(open(f'{D}/DRY_{k}.json')) for k in ('any_ink', 'any_blank', 'strict_ink')}
cd = f'{D}/cache_test'; shutil.rmtree(cd, ignore_errors=True)
for c in C.values(): c['cache_dir'] = cd
V6 = json.load(open(f'{S}/configs/v06_rep_fixop.json')); sig = json.load(open(V6['sig'])); bank = g.Bank(V6['bank']); R = g.registry(); W = sorted(R['by_sv_md5'].values(), key=lambda r: r['win']); W = [W[i] for i in (3, 60, 110, 170, 215)]
def load(w): d = f"{S}/data/d1merged2/{w['win']}"; t = np.load(f'{d}/truth.npy'); p = np.load(f'{d}/pap.npy').astype(bool); return np.load(f'{d}/sv.npy'), (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & p, t
U = ('y0', 'x0', 'h', 'w', 'strength', 'tmed', 'src', 'seg', 'rot_deg', 'sx', 'sy'); n_u = 0
for w in W:
    sv, allow, t = load(w); r = lambda: np.random.default_rng(77); a = Z.plant(sv, allow, bank, Z.public_variant(V6), r(), sig, n=4); b = g.plant(sv, allow, bank, g.public_variant(C['any_ink']), r(), sig, n=4); c0 = dict(g.STATS); b2 = g.plant(sv, allow, bank, g.public_variant(C['any_ink']), r(), sig, n=4)
    k = g.plant(sv, allow, bank, g.public_variant(C['any_blank']), r(), sig, n=4); s = g.plant(sv, allow, bank, g.public_variant(C['strict_ink']), r(), sig, n=4)
    assert [[u[q] for q in U] for u in a[2]] == [[u[q] for q in U] for u in b[2]] == [[u[q] for q in U] for u in k[2]], 'shapes / spots differ from gen.plant'; assert all(np.array_equal(x[1], a[1]) and all(np.array_equal(p, q) for p, q in zip(x[3], a[3])) for x in (b, k))
    assert [u['gen_seed'] for u in b[2]] == [u['gen_seed'] for u in k[2]] and np.array_equal(b[0], b2[0]) and g.STATS['painted'] - c0['painted'] == len(k[2]) + len(s[2])
    ch = b[0] != sv; far = ~(ndi.distance_transform_edt(~np.any(b[3], 0)) <= 25); assert not ch[:6].any() and not ch[23:].any() and not ch[:, far].any() and not ch[:, t >= 64].any(), 'changed outside M / on real ink'
    f = R['fold_of_segment'][w['seg']]; assert all(u['model'] == 1 - f for u in b[2]) and all(R['fold_of_segment'][u['seg']] == f for u in s[2]); n_u += len(b[2]); assert not np.array_equal(b[0], k[0])
    print(w['win'], 'fold', f, 'units', len(b[2]), 'strict units', len(s[2]), 'M px', [u['M_px'] for u in b[2]], 'cut', [u['M_cut_px'] for u in b[2]], 'off allow', [u['M_off_allow_px'] for u in b[2]], flush=True)
print('OK shapes, spots, truth, masks == frozen gen.plant; ink == blank shapes and seeds; cache hit == fresh; only layers 6..22 inside the halo change;', n_u, 'units')
z = g.plant(sv, allow, bank, g.public_variant(C['any_ink']), r(), sig, zero_amp=True, n=2); assert np.array_equal(z[0], sv); bad = sv.copy(); bad[0, 0, 0] ^= 1
def fails(fn):
    try: fn()
    except (RuntimeError, AssertionError) as e: return type(e).__name__ + ': ' + str(e)[:90]
    raise SystemExit('should have failed')
print('unknown background ->', fails(lambda: g.plant(bad, allow, bank, g.public_variant(C['any_ink']), r(), sig, n=1))); print('no bank_rule ->', fails(lambda: g.plant(sv, allow, bank, dict(g.public_variant(C['any_ink']), bank_rule=None), r(), sig, n=1)))
print('paste keys ->', fails(lambda: g.plant(sv, allow, bank, dict(g.public_variant(C['any_ink']), compose='replace'), r(), sig, n=1))); q = dict(C['any_ink'], dry_ckpt=False); g._NET.clear(); print('smoke checkpoint without dry_ckpt ->', fails(lambda: g.plant(sv, allow, bank, g.public_variant(q), r(), sig, n=1)))
b23 = sv[3:26, :384, :384].copy(); o = [g.plant(b23, np.ones((384, 384), bool), bank, dict(C['any_ink'], x_scale=1 / .9), np.random.default_rng(7), sig) for _ in range(2)]; assert np.array_equal(o[0][0], o[1][0]) and o[0][2]; ch = o[0][0] != b23; assert not ch[:3].any() and not ch[20:].any(); print('23-layer (shape test on public voxels): units', len(o[0][2]), 'model', o[0][2][0]['model'], 'stretched', o[0][2][0]['sx'])
# time with the FULL-SIZE net (4-step weights: speed only)
fp = f'{S}/data/cgen4/smoke_full/full/final.pt'; c = dict(g.public_variant(C['any_ink']), ckpts=[fp, fp], ckpt_md5s=[g.file_md5(fp)] * 2, cache_dir=None); T = []
for r_ in [r_ for r_ in sorted(R['by_sv_md5'].values(), key=lambda r: r['win']) if R['fold_of_segment'][r_['seg']] == 0][::30]:
    sv, allow, _ = load(r_); g.STATS.update(painted=0, seconds=0.0); g.plant(sv, allow, bank, c, np.random.default_rng(1), sig, n=4); T += [(g.STATS['seconds'], g.STATS['painted'])]
print('full-size net, CPU 6 threads: s per planted unit', round(sum(a for a, _ in T) / sum(b for _, b in T), 1), 'over', sum(b for _, b in T), 'units, shipping mix'); shutil.rmtree(cd); print('ADAPTER_TEST_OK')
