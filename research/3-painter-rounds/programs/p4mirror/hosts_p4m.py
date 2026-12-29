"""lab p4mirror hosts_p4m.py = the painter lab hosts_p4.py 91cdb49b PARAMETERISED BY THE HOST HALF ((257) 3 mirror). Only the cell-dependent lines change (kit pin L26, window count/half L30, host half check L41);
HOSTHALF P4A + kit_P4B e908172d (180) = tonight's table; HOSTHALF P4B + kit_P4A 122a3561 (178) = the mirror HOSTS_P4M. rng([4949, i]), TRIES, the (255f) strict rule and every label line are unchanged.

ORIGINAL DOCSTRING: PARIS4 GROUP 2: THE HOST TABLE (the painter lab; (255) 04ecce9e 1(a) / Q1 (a) public outlines; (255e) fb750415; PF0_P4_CROSSSCROLL section 3 'The paint').
Route B's ink_0B items (ITEMS3_0B 5120 rows; public 0139 / 0814 outlines; painted A3 deltas NOT read here) keep every OUTLINE-side field. Only the HOST side is redrawn, on P4A's bare papyrus:
  HOST, per item i: cg5.Pack.blank_for (frozen cg5, unchanged) on the Paris4 pack, rng([4949, i]), 4000 tries: a 160 px crop where dilate(M_i, 8) is entirely teacher-blank papyrus ((t >= 64) | ~pap is 'bad';
    Paris4's pap excludes missing CT), the window drawn by cg5's own weight (1 - bad share)^2, restricted to kit_P4B's windows (half P4A's 180 kept train windows). A P4B window is never a host (asserted per item
    by P4_INDEX_v2 fd7f84ec). As items3.py's spot(), except that no own-window exclusion is needed (the outlines come from another scroll).
  LABELS, per item: main4so.Ink's own lines on the new host: 255, then 0 where px.allow_of(host t, host pap)[tile] AND edt(T < 64) >= 8, then 1 where T >= 128 (T = the item's outline teacher field, items3.outline).
  (255f) 91c74aa2 STRICT RULE (v3): BD_w = cg5.dil((kit T >= 64) | ~kit P, 8) on the WHOLE host window (exactly CROP_AUDIT_PUBF's bad). A drawn crop is kept only if no ink label (T >= 128) lies on BD_w[crop];
    otherwise blank_for is called again with the same rng (items whose first draw passes keep their v2 host). Blank labels also need ~BD_w. This closes cg5.blank_for's tile-edge gap and the exactly-8 boundary.
  IQR, per host window: float(px.norm_stats(D_P4, [w])[0][1]) (gate4.Ink's line) on kit_P4B.
Writes HOSTS_P4.npz: host (names), ty, tx, lab (5120 x 160 x 160), iqr (json), tries, the pins and this code's md5. Refuses to overwrite.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, hashlib; H = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, H)
import numpy as np
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
P4 = 'DISK/paris4_places/build/pack'; LB = 'LABS/p4build'
PINS = {f'{H}/train3p4.py': 'f77560fdd905f404080d240f1d96c3fa', f'{LB}/P4_INDEX_v2.json': 'fd7f84ecaa9ac93ce8a3ded547a7fb09', f'{P4}/MANIFEST_V5.json': '97c52ad476c7b1f4915ec60a7f83a9b4'}
ITEMS_MD5, SEED, TRIES = '20ef670e92f6610e1d28415e17d125c2', 4949, 4000
CELLS = {'P4A': dict(kit='e908172dcc9f0d29e28d5c5d28eb18e3', n=180, name='kit_P4B'), 'P4B': dict(kit='122a3561171468dec1fb0619f2159a2b', n=178, name='kit_P4A')}   # key = HOST half
def main(pack0, ink0, kit, hh, out, test=None):
    hh in CELLS or sys.exit('REFUSED: host half'); KIT_MD5, NW = CELLS[hh]['kit'], CELLS[hh]['n']
    os.path.exists(out) and sys.exit('REFUSED: output exists'); [md5f(f) == h or sys.exit(f'REFUSED: {f} is not {h[:8]}') for f, h in PINS.items()]
    md5f(f'{kit}/KIT_P4.json') == KIT_MD5 or sys.exit(f'REFUSED: not {CELLS[hh]["name"]} {KIT_MD5[:8]}'); md5f(f'{ink0}/ITEMS3_0B.npz') == ITEMS_MD5 or sys.exit('REFUSED: not route B\'s ITEMS3_0B')
    import train3p4 as P; A = P.A; import items3; from scipy import ndimage as ndi; cg5 = items3.cg5; cgx, px, a2, run = A.frozen()
    half = {w['win']: w['half'] for w in json.load(open(f'{LB}/P4_INDEX_v2.json'))['windows']}
    I = np.load(f'{ink0}/ITEMS3_0B.npz', allow_pickle=False)['items']; n = len(I) if test is None else int(test); P0 = cg5.Pack(pack0, 0, 'train')
    DP = A.Data(kit, 0); KW = set(DP.names); all(half[w] == hh for w in KW) and len(KW) == NW or sys.exit(f'REFUSED: kit windows are not {NW} {hh} windows')
    Q = cg5.Pack(P4, 0, 'train'); set(KW) <= set(Q.names) or sys.exit('REFUSED: kit window missing from the Paris4 pack')
    fr = np.array([(1 - b[::4, ::4].mean()) ** 2 if nm in KW else 0. for nm, b in zip(Q.names, Q.bad)]); Q.pw = fr / fr.sum()
    host, ty, tx, tries = [], np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32); lab = np.full((n, 160, 160), 255, np.uint8); al = {}; t0 = time.time(); redraws = np.zeros(n, np.int32); BD = {}
    def bd(w):
        if w not in BD: BD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8)
        return BD[w]
    for i in range(n):
        r = I[i]; K, M, T = items3.outline(P0, r); g = np.random.default_rng([SEED, i]); b = Q.blank_for(M, g, TRIES); redraw = 0
        while b is not None and (bd(Q.names[b[0]])[b[1]:b[1] + 160, b[2]:b[2] + 160] & (T >= 128)).any() and redraw < 50: b = Q.blank_for(M, g, TRIES); redraw += 1
        redraws[i] = redraw
        (b is None or redraw >= 50) and sys.exit(f'REFUSED: item {i} found no {hh} host in {TRIES} tries'); w = Q.names[b[0]]; half[w] == hh and w in KW or sys.exit(f'REFUSED: item {i} host {w} is not a {hh} kit window')
        host.append(w); ty[i], tx[i] = b[1], b[2]
        if w not in al: al[w] = px.allow_of(DP.T(w), DP.P(w))
        h = (slice(b[1], b[1] + 160), slice(b[2], b[2] + 160)); l = lab[i]; l[al[w][h] & (ndi.distance_transform_edt(T < 64) >= 8) & ~bd(w)[h]] = 0; l[T >= 128] = 1
        (l == 1).any() or sys.exit(f'REFUSED: item {i} has no ink label'); bad_ = Q.bad[b[0]][h]; (bad_ & cg5.dil(M, 8)).any() and sys.exit(f'REFUSED: item {i} halo touches bad px'); (bd(w)[h] & (l != 255)).any() and sys.exit(f'REFUSED: item {i} label on BD')
        if i % 512 == 0: print(f'item {i}: host {w} ({b[1]}, {b[2]}) {time.time() - t0:.0f} s', flush=True)
    iqr = {w: float(px.norm_stats(DP, [w])[0][1]) for w in sorted(set(host))}
    rec = dict(code=md5f(os.path.abspath(__file__)), pins=PINS, kit=KIT_MD5, items=md5f(f'{ink0}/ITEMS3_0B.npz'), pack0_manifest=md5f(f'{pack0}/MANIFEST_V5.json'), seed=SEED, tries=TRIES, n=n, test=test is not None,
               host_half=hh, host_windows=len(set(host)), items_redrawn=int((redraws > 0).sum()), redraws_total=int(redraws.sum()), filed='(255f) 91c74aa2', when=time.strftime('%F %T'), rule=f'cg5.Pack.blank_for on the Paris4 pack, windows = {CELLS[hh]["name"]} ({hh}), redrawn until no ink label on BD = dil((T >= 64) | ~P, 8) over the whole window; blank labels also off BD; labels = main4so.Ink lines; iqr = gate4.Ink line')
    np.savez(out + '.tmp.npz', host=np.array(host), ty=ty, tx=tx, redraws=redraws, lab=lab, iqr=json.dumps(iqr), rec=json.dumps(rec)); os.replace(out + '.tmp.npz', out)
    print('HOSTS', n, 'items on', len(set(host)), hh, 'windows;', f'{time.time() - t0:.0f} s;', out, md5f(out), flush=True)
if __name__ == '__main__': len(sys.argv) in (6, 7) or sys.exit(__doc__); main(*sys.argv[1:])      #
