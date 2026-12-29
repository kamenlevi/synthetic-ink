"""
A thin wrapper around items3.py 53cd9196, imported UNCHANGED (md5 asserted), so every rule line is byte-equal by construction. What differs is I/O only:
  (a) pack = one Paris4 cell kit (pack_p4.py 0e2d5109): fold 0, part 'train', the cell's KEPT train windows (the kit's STORES; asserted = the SPLIT train minus KIT_P4's dropped_by_index);
  (b) the train list comes from the kit's STORES, never from the kit's SPLIT_P4.json (that copy still names the proximity-dropped windows, whose voxels are not in the kit);
  (c) ci: A.CELLS is extended to ('0A', '0B', '1A', '1B', 'P4A', 'P4B') inside this process only, so items3's own A.CELLS.index(c) gives ci = 4 / 5 and no seed stream is shared with route B's 0-3;
  (d) family plain (v5-plain, the teacher's own outlines, bank None), as route B's plain items3 output (grounds/full255/v5-plain); Paris4 has no V2 spot-rule step, so no scroll filter exists to drop.
"""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); P3 = os.path.dirname(H); sys.path.insert(0, P3)
ITEMS3_MD5 = '53cd9196eb852d96f18d04e61c8e5048'; PACK_P4_MD5 = '0e2d510961797a19ff27d6b3929829f4'
import a3data as A
assert A.md5f(f'{P3}/items3.py') == ITEMS3_MD5, 'REFUSED: items3.py is not 53cd9196'
import items3 as I3                                                                    # its import runs A.frozen() (the pinned cg5 / px / a2 / run md5s)
kit, cell, out = sys.argv[1:4]; assert cell in ('P4A', 'P4B') and not os.path.exists(f'{out}/ITEMS3_{cell}.npz'), 'REFUSED: cell, or output exists'
K = json.load(open(f'{kit}/KIT_P4.json')); assert K['cell'] == cell and K['code'] == PACK_P4_MD5 and K['test_windows_in_kit'] == 0, 'REFUSED: not a pack_p4 0e2d5109 kit of this cell'
assert all(A.md5f(f'{kit}/{f}') == m for f, m in K['files'].items() if not f.endswith('sv_0.npy')), 'REFUSED: a kit file differs from KIT_P4'   # sv (3 GB) is checked by pack_p4's in-run byte assert
ST = json.load(open(f'{kit}/STORES.json'))['stores']; train = sorted(ST, key=lambda w: ST[w][1])
SPk = json.load(open(f'{kit}/SPLIT_P4.json'))['cells'][cell]; assert set(train) == set(SPk['train']) - set(K['dropped_by_index']) and not set(train) & set(SPk['test']), 'REFUSED: kit windows != SPLIT train minus dropped'
A.CELLS = A.CELLS + ('P4A', 'P4B'); assert A.CELLS.index(cell) == {'P4A': 4, 'P4B': 5}[cell]
P = I3.cg5.Pack(kit, 0, 'train'); assert P.names == train, 'REFUSED: the Pack does not read exactly the kit windows'
os.makedirs(out, exist_ok=True)
st = I3.cell(cell, P, {'cells': {cell: {'train': train}}}, out, None, 'v5-plain')
json.dump(dict(cell=cell, ci=A.CELLS.index(cell), family='v5-plain', items3_md5=ITEMS3_MD5, code_md5=A.md5f(os.path.abspath(__file__)), kit=A.md5f(f'{kit}/KIT_P4.json'), n_train=len(train),
               seed=I3.SEED, quota=I3.QUOTA, stats=st, file=A.md5f(f'{out}/ITEMS3_{cell}.npz')), open(f'{out}/ITEMS3P4_{cell}.json', 'w'), indent=1)
