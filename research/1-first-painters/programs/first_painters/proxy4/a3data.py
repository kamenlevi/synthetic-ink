"""
Labels: cg5 and the frozen px / unitscore code use the teacher field only through t < 64 / t >= 64 / its values >= 64 (asserted in test3.py), so the kit carries t with values < 64 set to 0.
Papyrus = pack papyrus minus the 128 px strips listed in 'mask' (exactly cg5.Pack.pap). No Mac path is needed except the two roots below."""
import os, sys, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(os.path.dirname(HERE)); KIT = os.environ.get('A3_KIT')                       #
CODE = f'{KIT}/code' if KIT else f'{S}/code'; CG = f'{CODE}/cgen4'
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
PIN = {'cgen4/cg5.py': 'a749a0a0a68289356a1e8add2cdbb106', 'proxy/px.py': '67bb90da11c0e5d52b5a8e9c57cb98b3', 'proxy/readers.py': 'dba16a6c5a4fd05a99eb4e6a24397843', 'proxy/run.py': '22f4e0f5bebe3b3cc0d75affe666d894', 'proxy/analyze.py': 'efe72f1f4416944f12092bbb2c3c4503', 'proxy2/a2.py': '6f3058f495949a4b02887a44109d4b4f', 'proxy_clean.py': 'a07e8b4a34d72684ef82cb8dfb110a6f'}
CFG5_MD5 = '50cc445d0c46eddce65f3b2c89339f11'
US = f'{KIT}/code/unitscore' if KIT else 'LABS/READERWORK/ds'
GROUND = f'{S}/data/proxy4/grounds'                                                        # one folder per ground: SPLIT3.json, OVERLAP3.json, pack/ (manifest of the windows in use), <family>/ITEMS3_*
CELLS = ('0A', '0B', '1A', '1B'); DOSES = (320, 1280, 5120); MIX = (.45, .35, .20); BINS = ('faint', 'mid', 'strong')
def frozen():
    """imports the frozen files after checking their md5s -> cg5, px, a2, run"""
    for f, m in PIN.items(): assert m is None or md5f(f'{CODE}/{f}') == m, f'{f}: md5 changed'
    assert md5f(f'{US}/unitscore.py') == US_MD5, 'unitscore.py: md5 changed'; assert md5f(f'{CG}/CFG5.json') == CFG5_MD5, 'CFG5.json: md5 changed'
    for d in ('proxy2', 'proxy', 'cgen4'):
        if f'{CODE}/{d}' not in sys.path: sys.path.insert(0, f'{CODE}/{d}')
    import cg5, px, a2, run
    px.A8 = US                                                                                  # only unitscore.py is taken from there
    if sys.platform != 'darwin':                                                                # px.footprint_gb reads a macOS library; on Linux the same limit is checked on resident memory
        px.footprint_gb = lambda: int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e9
    return cg5, px, a2, run
US_MD5 = '085227e135d9928ef00c5e9ed63de2e9'
clean = lambda t: np.where(t >= 64, t, 0).astype(np.uint8)
def strips(q):
    m = np.zeros((1024, 1024), bool)
    for s in q['mask']: m[slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
    return m
class Data:
    """view of one fold's windows with the interface the frozen code expects (names, seg, V, T, P). seg = SURFACE COMPONENT (the group of the test rules / (14)), not the segment."""
    def __init__(s, d, fold, names=None):
        J = json.load(open(f'{d}/MANIFEST_V5.json')); st = json.load(open(f'{d}/STORES.json'))['stores']; W = [q for q in J['windows'] if q['fold'] == fold and q['part'] == 'train' and (names is None or q['win'] in names)]; s.d = d; s.q = {q['win']: q for q in W}; s.names = [q['win'] for q in W]; s.seg = {q['win']: q['comp'] for q in W}; s.at = {n: st[n] for n in s.names}; tg = {v[0] for v in s.at.values()}
        s.t = {g: np.load(f'{d}/t_{g}.npy', mmap_mode='r') for g in tg}; s.pb = {g: np.load(f'{d}/pap_{g}.npy', mmap_mode='r') for g in tg}; s.one = os.path.isdir(f'{d}/win'); s.sv = {} if s.one else {g: np.load(f'{d}/sv_{g}.npy', mmap_mode='r') for g in tg}; s.c = {}
    def V(s, n):
        if not s.one: g, i = s.at[n]; return s.sv[g][i]
        if n not in s.c: s.c[n] = np.load(f'{s.d}/win/{n}.npy', mmap_mode='r')
        return s.c[n]
    def T(s, n): g, i = s.at[n]; return np.asarray(s.t[g][i])
    def P(s, n): g, i = s.at[n]; return np.unpackbits(s.pb[g][i], axis=-1).astype(bool) & ~strips(s.q[n])
def units(px, D, names, cache=None):
    """the frozen scorer's letters (truth_units), with the masked strips counted as not papyrus"""
    import pickle
    if cache and os.path.exists(cache):
        o = pickle.load(open(cache, 'rb')); assert set(o) == set(names), f'{cache}: letters of another window list'; return o
    U = px.us(); o = {n: px.truth_units(U, px.make_win(U, D.T(n), D.P(n))) for n in names}
    if cache: pickle.dump(o, open(cache + '.tmp', 'wb')); os.replace(cache + '.tmp', cache)
    return o
