"""look6.py (lab round6, dial Ci): ONE CROP, ONE SCAN'S LOOK, drawn between two measured looks. The change = (1 - m) x look a + m x look b, both painted on the same host with their own modules and tables.
m is drawn once a crop (all its letters share it, as in a real scan): share p0 of crops m = 0 (Paris 4's look), share p1 m = 1 (0139's), the rest uniform in between. Each letter keeps its own seed inside both looks.
Table: {"side", "train_half", "a": {path, md5, tab, tab_md5}, "b": {...}, "p0", "p1"}; every file is md5-checked. A look adds nothing outside the stroke's reach, so a mix of two doesn't either."""
import numpy as np, json, hashlib, importlib.util as iu
_T, _M = {}, {}; CROP = True
def stop(m): raise AssertionError('look6: ' + m)
def mod(q):
    k = (q['path'], q['md5'])
    if k not in _M:
        hashlib.md5(open(q['path'], 'rb').read()).hexdigest() == q['md5'] or stop('module md5'); s = iu.spec_from_file_location('look6_' + q['md5'][:8], q['path']); m = iu.module_from_spec(s); s.loader.exec_module(m); _M[k] = m
    _M[k].table(q['tab'], q['tab_md5']); return _M[k]
def table(path, md5):
    if (path, md5) not in _T:
        b = open(path, 'rb').read(); hashlib.md5(b).hexdigest() == md5 or stop('table md5'); t = json.loads(b); (t['train_half'] == dict(A='P4B', B='P4A')[t['side']] and min(t['p0'], t['p1']) >= 0 and t['p0'] + t['p1'] <= 1) or stop('bad table')
        for q in (t['a'], t['b']): mod(q); s = json.load(open(q['tab'])).get('side'); s in (t['side'], 'both') or stop('a look of the wrong side')
        _T[path, md5] = t
    return _T[path, md5]
def mix(t, crop):
    """the crop's own m, from the crop's seed alone"""
    u, v = np.random.default_rng([620, int(crop)]).random(2); return 0. if u < t['p0'] else 1. if u < t['p0'] + t['p1'] else float(v)
def paint(B, K, w, s, k, seed, tab, tab_md5, crop=None):
    t = table(tab, tab_md5); m = mix(t, seed if crop is None else crop); O = np.zeros(B.shape, np.float64)
    for q, a in ((t['a'], 1 - m), (t['b'], m)):
        if a > 0: O = O + a * mod(q).paint(B, K, w, s, k, seed, tab=q['tab'], tab_md5=q['tab_md5'])
    return O
