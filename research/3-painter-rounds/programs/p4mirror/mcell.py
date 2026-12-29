"""lab p4mirror mcell.py: the ONLY cell-dependent constants of the mirror trainers ((257) 3). CELL = the TEST half (as pack_p4 / items3p4 name kits): the kit of cell X holds half X-bar's training windows.
  'P4B' = tonight (trains on half P4A: kit_P4B / ITEMS3_P4B / HOSTS_P4v3 / C_PUBF), used ONLY for the identity controls;
  'P4A' = the mirror (trains on half P4B: kit_P4A / ITEMS3_P4A / HOSTS_P4M / C_PUBF_M).
world_p4m = train3p4.world_p4 (f77560fd) with the cell's pins in place of its kit_P4B / ITEMS3_P4B constants (same lines otherwise), plus a leak assert: no kit window is in the cell's test list or half."""
import json
CELLS = {
    'P4B': dict(train_half='P4A', n=180, kit='e908172dcc9f0d29e28d5c5d28eb18e3', items='a0627ff32eea662d6c787e30a16570d8', hosts='8c6590558f6121b47f84a9b612273991', c_file='1461f2367f955a92e44586c5cebb0869', a_file=None),
    'P4A': dict(train_half='P4B', n=178, kit='122a3561171468dec1fb0619f2159a2b', items='dPLACE_G8dc34d92a42c978951ea58aaff93', hosts='44d5a369fed4ccd6b6ce1483e554a3f4', c_file='961b7e800153699b4f2927e23072c677', a_file=None),
}   # c_file 'P4A' = C_PUBF_M's md5, filled in when it is frozen (before any trainer reads it); a_file = PUBF-A's brightness file, not built in this kit (None refuses).
def world_p4m(A, a2, S, kit, items, px, s, cell):
    """the cell's training-half windows (its kit, fold 0, kept train windows only) and its ITEMS3 source windows, as train3p4.world_p4 does"""
    Z = CELLS[cell]; K = json.load(open(f'{kit}/KIT_P4.json')); assert A.md5f(f'{kit}/KIT_P4.json') == Z['kit'] and K['cell'] == cell and K['test_windows_in_kit'] == 0, f'REFUSED: not the {cell} kit {Z["kit"][:8]}'
    assert A.md5f(f'{items}/ITEMS3_{cell}.npz') == Z['items'], f'REFUSED: not ITEMS3_{cell} {Z["items"][:8]}'
    D = A.Data(kit, 0); TU = A.units(px, D, D.names); W = a2.order(D, TU, {D.seg[n] for n in D.names}, s); assert set(W) == set(D.names) and len(W) == K['n_train'] == Z['n']
    SP = json.load(open(f'{kit}/SPLIT_P4.json'))['cells'][cell]; assert not set(D.names) & set(SP['test']) and set(D.names) <= set(SP['train']), 'REFUSED: a test-half window in the kit'      # the kit's SPLIT copy is md5-listed in KIT_P4.json
    return D, TU, W, S.sources(D, items, cell, D.names)
