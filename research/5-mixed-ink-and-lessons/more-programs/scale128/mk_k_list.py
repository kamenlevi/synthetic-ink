"""mk_k_list.py (lab scale128): lab realp4's 64x list and its masks, cut so that they can leave this Mac without telling where a closed place lies.
The old masks have two maps a piece, 'open' (0 = within 2 mm of a judge's window) and 'free' (papyrus, not shown by an earlier piece, and not within those 2 mm). None of the 2,600 listed windows touches a cell that isn't open, so inside the windows 'free' only says 'papyrus, and not a repeat'. The new file keeps 'free' inside the windows, writes 1 everywhere else, and 'open' is 1 everywhere: the unchanged fetcher (p4pack.py c2898bbe) reads the same thing from it for every window, and nothing outside the windows is left.
  python mk_k_list.py OUT    geometry only: no scan, no label, no letter, no score is opened"""
import sys, os, json, hashlib, numpy as np
KIT = 'LABS/realp4/out/kit_64'; PIN = {'LIST_REAL2.json': '0ca606db', 'MASKS_REAL2.npz': 'a0e76200'}; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); no = lambda t: sys.exit('REFUSED: ' + t)
WIN, BLOCK = 1024, 1024; R = 9.362 / 9.6; OFF = (BLOCK - WIN * R) / 2          # p4pack.py's own numbers and its cells(): which cells of a piece's map a window reads
rc = lambda o, z, n: np.clip(((o + (np.arange(WIN) + .5) * R) * 4 / z).astype(int), 0, n - 1)
def at(m, w): return np.ix_(np.unique(rc(w['by'] * BLOCK + OFF, 320, m.shape[0])), np.unique(rc(w['bx'] * BLOCK + OFF, 80, m.shape[1])))
def main(out):
    all(md5(f'{KIT}/{f}').startswith(m) for f, m in PIN.items()) or no('not the list or the masks of REAL64'); os.path.exists(f'{out}/LIST_K.json') and no('there already'); os.makedirs(out, exist_ok=True); L = json.load(open(f'{KIT}/LIST_REAL2.json')); z = np.load(f'{KIT}/MASKS_REAL2.npz'); old = {k: np.unpackbits(z[k], axis=-1).astype(bool) for k in z.files}; new = {k: np.ones_like(v) for k, v in old.items()}; used = {k: np.zeros_like(v) for k, v in old.items()}
    for w in L['windows']:
        s = L['pieces'][w['p']]['seg']; a = at(old[f'{s}|open'], w); old[f'{s}|open'][a].all() or no(f"{w['win']} touches a cell that isn't open"); new[f'{s}|free'][a] = old[f'{s}|free'][a]; used[f'{s}|free'][a] = True
    seg = {L['pieces'][w['p']]['seg'] for w in L['windows']}; keep = {k: v for k, v in new.items() if k.split('|')[0] in seg}; np.savez_compressed(f'{out}/MASKS_K.npz', **{k: np.packbits(v, axis=-1) for k, v in keep.items()}); L['masks'] = dict(file='MASKS_K.npz', md5=md5(f'{out}/MASKS_K.npz')); json.dump(L, open(f'{out}/LIST_K.json', 'w'))
    # proof, from the files just written
    z = np.load(f'{out}/MASKS_K.npz'); M = {k: np.unpackbits(z[k], axis=-1).astype(bool) for k in z.files}; J = json.load(open(f'{out}/LIST_K.json')); J['windows'] == json.load(open(f'{KIT}/LIST_REAL2.json'))['windows'] or no('another list'); same = 0
    for w in J['windows']: s = J['pieces'][w['p']]['seg']; a = at(M[f'{s}|open'], w); same += all(np.array_equal(M[f'{s}|{k}'][a], old[f'{s}|{k}'][a]) for k in ('open', 'free'))
    outside = sum(int((~M[k][~used[k][:M[k].shape[0], :M[k].shape[1]]]).sum()) for k in M if k.endswith('|free')); shut = sum(int((~M[k]).sum()) for k in M if k.endswith('|open')); print(f"{same} of {len(J['windows'])} windows read the same maps as before | cells that say anything outside the windows: {outside} | cells not open: {shut} | pieces {len(seg)} of {len(L['pieces'])}, the others' maps are left out"); same == len(J['windows']) and not outside and not shut or no('the proof failed')
    for f in ('LIST_K.json', 'MASKS_K.npz'): print(f, md5(f'{out}/{f}'), os.path.getsize(f'{out}/{f}'), 'bytes')
if __name__ == '__main__': main(sys.argv[1])
