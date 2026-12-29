"""lab inkphys loop/common.py: paths, the LOOP / FINAL split by place (the judge 08:28:15), the version-free window frame."""
import os, sys, csv, json, hashlib
import numpy as np
LB = 'LABS/'; HERE = f'{LB}/inkphys/loop5'; P4 = 'DISK/paris4_places/build/pack'; PLACES = f'{LB}/p4build/PLACES_P4.tsv'; C = 48
SIDE = {'P4A': 'B', 'P4B': 'A'}          # half read -> painter side whose hosts and training letters are that half
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): sys.exit('STOP: ' + x)
def even(p): return int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0          # = diverse_v3/v4/fit_ro.py c9fc2213 fit_place; the judge 08:28:15
def table():
    """window -> (half, place, set). LOOP = even places (every round), FINAL = odd places (closed until the loop's final word)"""
    return {r['win']: (r['half'], r['place'], 'LOOP' if even(r['place']) else 'FINAL') for r in csv.DictReader(open(PLACES), delimiter='\t')}
def allow_final(which):
    """FINAL letters are opened once, only with the flag file that names the judge's test rules"""
    if which == 'FINAL' and not os.path.exists(f'{HERE}/FINAL_ALLOWED.txt'): stop('FINAL letters are closed (no FINAL_ALLOWED.txt)')
def donors(f, i):
    """the donor letter whose outline each painted letter carries (-1 for real letters). Donors repeat, so training, folds' guards and intervals all use it"""
    z = np.load(f); return z['comp'][i].astype(int) if 'comp' in z.files else np.full(len(i), -1)
def apart(fo, k, don):
    """training letters of fold k: not in its places, and no painted letter whose donor outline is also being scored"""
    te = fo == k; return ~te & ~((don >= 0) & np.isin(don, don[te & (don >= 0)]))
class Pack:
    def __init__(s):
        s.st = json.load(open(f'{P4}/STORES.json'))['stores']; s.sv, s.T, s.PP = (np.load(f'{P4}/{k}_0.npy', mmap_mode='r') for k in ('sv', 't', 'pap'))
    def win(s, w):
        i = s.st[w][1]; t = np.asarray(s.T[i]); return np.asarray(s.sv[i]), t, np.unpackbits(np.asarray(s.PP[i]), axis=-1).astype(bool)[:, :t.shape[1]]
