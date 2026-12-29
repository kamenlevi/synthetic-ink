""""""
import os, sys, json, glob, shutil; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, a3data as A, uselaw as U
CK = {'0': '8321921d450ff9275407e2dca16fb3a2', '1': '4f52a6c3cd9e84e19363570fa2869e83'}
def unit(p):
    """the gate's strength unit: pooled B's real ink (REF51), as gate_v2r.load()"""
    f = f'{A.S}/data/cgen51/power/REF51.npz'; assert A.md5f(f).startswith('3a93c780'); R = np.load(f); r = R['kind'] == 'real'; q = R['prof'][r].astype(float).mean(0); np.savez(p, real=q, ink=q - R['prof'][~r].astype(float).mean(0))
def build(out, items, painted, c, laws, split, tags, dry=False):
    os.makedirs(f'{out}/A3_{c}'); shutil.copyfile(items, f'{out}/ITEMS3_{c}.npz'); shutil.copyfile(laws, f'{out}/LAWS.json'); unit(f'{out}/UNIT.npz'); PJ = json.load(open(f'{painted}/PAINT_A3_{c}.json')); assert PJ['complete'] and PJ['items_md5'] == A.md5f(items) and set(os.path.basename(p) for p in glob.glob(f'{painted}/D_*.npz')) == set(PJ['files'])
    for n in (f'PAINT_A3_{c}.json', *PJ['files']): shutil.copyfile(f'{painted}/{n}', f'{out}/A3_{c}/{n}')
    assert all(A.md5f(f'{out}/A3_{c}/{n}') == h for n, h in PJ['files'].items()); F = {os.path.relpath(p, out): A.md5f(p) for p in sorted(glob.glob(f'{out}/**/*', recursive=True)) if os.path.isfile(p)}; json.dump(dict(cell=c, dry=dry, split_md5=A.md5f(split), ckpt=CK, laws_uselaw=A.md5f(U.__file__), tags=tags, files=F), open(f'{out}/INK.json', 'w'), indent=1); return A.md5f(f'{out}/INK.json')
if __name__ == '__main__': a = [x for x in sys.argv[1:] if x != '--dry']; print('INK', build(a[0], a[1], a[2], a[3], a[4], a[5], json.load(open(a[6])), '--dry' in sys.argv))
