"""
From lab p4build's pack (MANIFEST_V5 / STORES / sv_0 / pap_0 / t_0 / miss_0, all fold 0, comp = place; miss_0 = the missing-CT bits, packed like pap_0, carried so no paint or host lands on missing CT) and its SPLIT_P4.json (cells P4A / P4B), write ONE kit per cell


P4_INDEX.json (lab p4build's pinned index): windows flagged 'dropped' (proximity, (239) 3: dropped from BOTH halves with all their letters) never enter a kit, and every kit window must
belong to the half OPPOSITE the cell (cell X trains on half X-bar). So the kit for cell P4B holds half P4A's kept windows (= (250)'s PUBF hosts).
"""
import sys, os, json, hashlib, numpy as np
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
pack, split, index, cell, out = sys.argv[1:6]; assert cell in ('P4A', 'P4B') and not os.path.exists(out), 'REFUSED: cell, or output exists'
SP = json.load(open(split)); c = SP['cells'][cell]; tr, te = list(c['train']), set(c['test']); assert tr and not set(tr) & te, 'REFUSED: empty train or train / test overlap'
P4_INDEX_PIN = 'a06690308c52b2755722f2bf3a5814db'; assert md5f(index) == P4_INDEX_PIN, 'REFUSED: P4_INDEX is not the filed a0669030'
IX = json.load(open(index)); h = {w['win']: w for w in IX['windows']}; assert all(w in h for w in tr) and all(h[w]['half'] != cell for w in tr), 'REFUSED: a train window missing from P4_INDEX or in the cell\'s own half'
dropped = sorted(w for w in tr if h[w]['dropped']); tr = [w for w in tr if not h[w]['dropped']]; assert tr, 'REFUSED: no kept train window'
J = json.load(open(f'{pack}/MANIFEST_V5.json')); S = json.load(open(f'{pack}/STORES.json')); q = {w['win']: w for w in J['windows']}
assert all(w in q and S['stores'][w][0] == '0' and q[w]['fold'] == 0 for w in tr), 'REFUSED: a train window missing from the pack or not in store 0'
KS = ('sv', 't', 'pap', 'miss'); assert set(S['files']) == {f'{k}_0.npy' for k in KS}, 'REFUSED: the pack does not hold exactly sv / t / pap / miss'
for k in (f'{k}_0.npy' for k in KS): assert md5f(f'{pack}/{k}') == S['files'][k]['md5'], f'REFUSED: {k} differs from STORES'
src = {k: np.load(f'{pack}/{k}_0.npy', mmap_mode='r', allow_pickle=False) for k in KS}; ix = [int(S['stores'][w][1]) for w in tr]
os.makedirs(out + '.tmp'); files = {}
for k, a in src.items():
    o = np.lib.format.open_memmap(f'{out}.tmp/{k}_0.npy', 'w+', a.dtype, (len(ix),) + a.shape[1:])
    for j, i in enumerate(ix): o[j] = a[i]
    o.flush(); del o; files[f'{k}_0.npy'] = dict(md5=md5f(f'{out}.tmp/{k}_0.npy'), bytes=os.path.getsize(f'{out}.tmp/{k}_0.npy'))
for j, (w, i) in enumerate(zip(tr, ix)):      # every copied window equals its source window, byte for byte
    for k, a in src.items(): assert np.array_equal(np.load(f'{out}.tmp/{k}_0.npy', mmap_mode='r')[j], a[i]), f'REFUSED: copy of {w} {k} differs'
json.dump(dict(J, what=f"Paris4 kit for cell {cell}: TRAIN windows only, copied from lab p4build's pack; " + J.get('what', ''), windows=[q[w] for w in tr]), open(f'{out}.tmp/MANIFEST_V5.json', 'w'), indent=1)
json.dump(dict(stores={w: ['0', j] for j, w in enumerate(tr)}, files=files), open(f'{out}.tmp/STORES.json', 'w'), indent=1)
json.dump(dict(SP, cells={cell: dict(c, test=sorted(te))}), open(f'{out}.tmp/SPLIT_P4.json', 'w'), indent=1)
K = dict(cell=cell, n_train=len(tr), dropped_by_index=dropped, test_windows_in_kit=0, source=dict(pack_manifest=md5f(f'{pack}/MANIFEST_V5.json'), pack_stores=md5f(f'{pack}/STORES.json'), split=md5f(split), p4_index=md5f(index)),
         code=md5f(os.path.abspath(__file__)), files={f: md5f(f'{out}.tmp/{f}') for f in sorted(os.listdir(out + '.tmp'))})
json.dump(K, open(f'{out}.tmp/KIT_P4.json', 'w'), indent=1); os.replace(out + '.tmp', out); print(json.dumps(dict(cell=cell, n_train=len(tr), kit=md5f(f'{out}/KIT_P4.json'))))
