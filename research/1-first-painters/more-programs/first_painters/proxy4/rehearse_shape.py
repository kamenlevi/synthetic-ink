""""""
import sys, os, json, shutil; O = os.path.abspath(sys.argv[1]); S = 'LABS/first_painters/'; sys.path[:0] = [f'{S}/code/proxy4', f'{S}/code/cgen4']; import numpy as np, a3data as A, items3, dial; cg5 = items3.cg5; V = 'DISK/prizes_renders/the painter lab/cgen51_pack'; R = f'{S}/data/night/rehearsal1'; PK = f'{O}/pack'; os.makedirs(PK)
for n in ('ITEMS_V2.npz', 't_v.npy', 'pap_v.npy', 'MANIFEST_V5.json', 'STORES.json'): shutil.copyfile(f'{V}/{n}', f'{PK}/{n}')
s = np.load(f'{R}/pack/sv_v.npy', mmap_mode='r'); N = len(np.load(f'{PK}/t_v.npy', mmap_mode='r')); o = np.lib.format.open_memmap(f'{PK}/sv_v.npy', 'w+', s.dtype, (N, *s.shape[1:]))
for i in range(N): o[i] = s[i % len(s)]
o.flush(); del o; z = np.load(f'{PK}/ITEMS_V2.npz'); I = z['items']; P = cg5.Pack(PK, 0, 'train'); ref = dial.ref().REF; B = json.load(open(f'{R}/INPUTS.json')); PN, F = {}, {}; j = lambda p: json.load(open(p)); MK = [items3.outline(P, r)[:2] for r in I]
for m in (0, 1):
    d = f'{O}/V2_m{m}'; os.makedirs(d); rg = np.random.default_rng([8, m]); fl = {}
    for a in range(0, len(I), 128):
        x = [np.rint((ref[:, None] * K[M][None] * rg.lognormal(-.5, .3) + rg.normal(0, .3, (17, M.sum()))) * 128).astype(np.int16) for K, M in MK[a:a + 128]]; n = f'D_V2_m{m}_{a:05d}.npz'; np.savez(f'{d}/{n}', d=np.concatenate(x, 1), off=np.cumsum([0] + [q.shape[1] for q in x]), first=a, tag=f'V2_m{m}'); fl[n] = A.md5f(f'{d}/{n}')
    q = dict(B['painter'][str(m)]); p = j(q['paint']); p.update(items_md5=A.md5f(f'{PK}/ITEMS_V2.npz'), files=fl); json.dump(p, open(f'{d}/PAINT.json', 'w')); q.update(dir=d, paint=f'{d}/PAINT.json'); PN[m] = q; F |= {f'{d}/{k}': v for k, v in fl.items()} | {q[k]: A.md5f(q[k]) for k in ('paint', 'venue', 'dpaint', 'dfile')}
F |= {f'{PK}/{n}': A.md5f(f'{PK}/{n}') for n in ('ITEMS_V2.npz', 'sv_v.npy', 't_v.npy', 'pap_v.npy', 'MANIFEST_V5.json')} | {B['items_d']: A.md5f(B['items_d'])}; json.dump(dict(rehearsal=True, pack=PK, once=f'{O}/ONCE', items_d=B['items_d'], paintlib=B['paintlib'], painter=PN, files=F), open(f'{O}/INPUTS.json', 'w'), indent=1); print(len(I), 'letters,', N, 'windows, INPUTS', A.md5f(f'{O}/INPUTS.json'))
