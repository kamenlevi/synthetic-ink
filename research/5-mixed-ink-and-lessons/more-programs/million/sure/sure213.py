"""sure213.py PACK [first N windows] (lab million, 22 Dec, for the lead 19:08:22 'sure labels'; form of lab scale128's food3k.py; conditions of the checker 19:10:29): for the packs new213 and new139up
  y0.npy (n, 1024, 1024) uint8 = the organisers' ink map's own value (a net's map with its own certainty, not a person's label), moved like the pack's label; 0 where shut
  shut.npy (n, 1024, 128) uint8, packed bits, 1 = never a value
to DISK/Prizes/atra9/sure/PACK/. Label maps only, no scan.
LIST_aaf, all of these:
  a  no papyrus in the map's own mask, and the rim the move left empty
  b  ink in the raw map (128 or more) that the pack does NOT call ink (somebody took it out), and what the pack should call bare by its own rule (value 64 or less, 8 px or more from any value of 64 or more) but doesn't (a hole or a cut)
  c  joined ink over 60,000 px (lab scale128's patch files, and counted again here), papyrus nobody read (LABELSCAN_0139, two cells of 16 px more off at its rim, as the trainer does)
  d  weak px (65 to 127) whose nearest strong px within 64 px is closed by b or c: the rim of something closed stays closed
So a value reaches only today's ink and bare, the ring round open ink, and weak marks on papyrus that was read.
CHECK in the same run, stops at the first fault: today's label out of value and mask, px for px (ink = 128 or more, bare = 64 or less and 8 px off), no ink of the pack under 128, no bare px over 64, shut takes nothing from today's label but c."""
import os, sys, json, hashlib, resource; os.environ['OMP_NUM_THREADS'] = '1'; import numpy as np, cv2; cv2.setNumThreads(1); W = 1024
pack = sys.argv[1]; A = f'DISK/Prizes/atra9/{pack}'; LB = 'LABS/'; J = json.load(open(f'{A}/names.json')); b = np.load(f'{A}/b0.npy', mmap_mode='r'); N = int(sys.argv[2]) if len(sys.argv) > 2 else len(b); md = lambda f: hashlib.file_digest(open(f, 'rb'), 'md5').hexdigest(); bits = lambda a: np.unpackbits(a, axis=-1).astype(bool)
def move(a, k): o = np.zeros_like(a); o[:W - k, :W - k] = a[k:, k:]; return o
def raw(w):
    """-> value, papyrus, both as the pack's label lies"""
    k = f"{w['seg']}_{w['y0']}_{w['x0']}.npz"
    if pack == 'new213': z = np.load('DISK/prizes_renders/FOOD/part213/' + k); assert w['move'] == 9; return move(z['t'], 9), z['p'], 9
    z = np.load('DISK/prizes_renders/REAL3B/lab/' + k); return z['raw'], z['p'], 0          # moved 8 px by get24.py already
S = np.load(f'{LB}/real3b/LABELSCAN_0139.npz'); f = f'{LB}/scale128/atra/patches/{pack}.npz'; P = np.load(f) if os.path.exists(f) else None; patch = {int(w): bits(q) for w, q in zip(P['win'], P['bits'])} if P is not None else {}
def shrink(m, e): p = np.pad(m, e, mode='edge'); return cv2.erode(p.astype(np.uint8), np.ones((2 * e + 1,) * 2, np.uint8))[e:-e, e:-e].astype(bool)
def window(i):
    x = np.array(b[i]); v, p, k = raw(J[i]); p = bits(p); rim = np.zeros((W, W), bool)
    if k: rim[-k:] = rim[:, -k:] = True
    ink, bare = x == 1, x == 0; strong = v >= 128; d64 = cv2.distanceTransform((v < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); should0 = (v <= 64) & (d64 >= 8) & p & ~rim; c = patch.get(i, np.zeros((W, W), bool)).copy()
    n, L = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8); big = np.bincount(L.ravel()); big[0] = 0; bigs = (big > 60000)[L]; c |= bigs; key = f'{pack}_{i}'; un = ~np.repeat(np.repeat(shrink(bits(S[key]), 2), 16, 0), 16, 1) if key in S.files else np.zeros((W, W), bool)
    gone = (strong & ~ink) | (should0 & ~bare & ~ink); closed = strong & (~ink | c | un); shut = ~p & ~ink & ~bare | rim & ~ink & ~bare | gone | c | un; weak = (v > 64) & ~strong & ~ink & ~bare
    if closed.any() and weak.any(): d, near = cv2.distanceTransformWithLabels((~strong).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); t = np.zeros(near.max() + 1, bool); t[near[strong]] = closed[strong]; drop = weak & (d <= 64) & t[near]; shut |= drop
    else: drop = np.zeros((W, W), bool)
    f = dict(ink_under_128=int((ink & (v < 128)).sum()), bare_over_64=int((bare & (v > 64)).sum()), taken_from_today=int((shut & (ink | bare) & ~c & ~un).sum()), label_back=int((((strong & ~shut) != (ink & ~shut)) | ((should0 & ~shut) != (bare & ~shut))).sum())); open_ = ~shut & ~ink & ~bare & (v > 64)
    return np.where(shut, 0, v).astype(np.uint8), shut, f, dict(ink=int((ink & ~shut).sum()), bare=int((bare & ~shut).sum()), new_values=int(open_.sum()), patches=int(c.sum()), unread=int(un.sum()), taken_out=int(gone.sum()), closed_rims=int(drop.sum()), shut=int(shut.sum()), big_not_in_file=int((bigs & ~patch.get(i, np.zeros((W, W), bool))).sum()), no_read_mask=int(key not in S.files), bare_sum=int(v[bare & ~shut].sum(dtype='i8')))
if __name__ == '__main__':
    write = N == len(b); out = f'DISK/Prizes/atra9/sure/{pack}'; F, C = {}, {}
    if write: os.makedirs(out, exist_ok=True); assert not os.path.exists(out + '/y0.npy'), 'there already'; Y = np.lib.format.open_memmap(out + '/y0.npy', 'w+', np.uint8, (N, W, W)); Sh = np.lib.format.open_memmap(out + '/shut.npy', 'w+', np.uint8, (N, W, W // 8))
    for i in range(N):
        y, s, f, c = window(i); [F.__setitem__(k, F.get(k, 0) + v) for k, v in f.items()]; [C.__setitem__(k, C.get(k, 0) + v) for k, v in c.items()]
        if any(f.values()): print('window', i, f, flush=True)
        if write: Y[i], Sh[i] = y, np.packbits(s, axis=-1)
    print(pack, N, 'windows; FAULTS', F); print('px', C, '| mean value on bare', round(C['bare_sum'] / max(C['bare'], 1), 1), '| peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 2), 'GB')
    if write: Y.flush(); Sh.flush(); json.dump(dict(what="an organisers' net's ink map with its own certainty, not a person's label", pack=pack, faults=F, px=C, b0=md(f'{A}/b0.npy'), program=md(os.path.abspath(__file__)), patches=md(f"{LB}/scale128/atra/patches/{pack}.npz") if patch else None, scan=md(f'{LB}/real3b/LABELSCAN_0139.npz')), open(out + '/INFO.json', 'w'), indent=1); print({q: md(f'{out}/{q}') for q in ('y0.npy', 'shut.npy', 'INFO.json')})
