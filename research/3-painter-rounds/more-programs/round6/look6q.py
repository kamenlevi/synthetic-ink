"""look6q.py (lab round6, dial Ci): 'real ink on new shapes'. A thin door to lab match's inkquilt.py and its bank of real clear ink: both are md5-checked, both calls are passed through unchanged. It adds nothing of its own.

bare() is the twin: the same blocks, donors and joins (same seed) without ink. dv6b.py lays it in the other view on the same stroke, where the blank labels are. A bank without its twin is refused.
Table: {"side": "A" | "B" | "both", "name": "real ink on new shapes", "module", "module_md5", "bank", "bank_md5", "block": 32}"""
import os, json, hashlib, importlib.util as iu
_T = {}
def stop(m): raise AssertionError('look6q: ' + m)
def at(p, tab): q = os.path.join(os.path.dirname(os.path.abspath(tab)), os.path.basename(p)); return q if os.path.exists(q) else p
def table(path, md5):
    if (path, md5) not in _T:
        b = open(path, 'rb').read(); hashlib.md5(b).hexdigest() == md5 or stop('table md5'); t = json.loads(b); t['module'], t['bank'] = at(t['module'], path), at(t['bank'], path); hashlib.md5(open(t['module'], 'rb').read()).hexdigest() == t['module_md5'] or stop('module md5')
        s = iu.spec_from_file_location('look6q_' + t['module_md5'][:8], t['module']); m = iu.module_from_spec(s); s.loader.exec_module(m); K = m.bank(t['bank'], t['bank_md5']); (K['b'] == t['block'] == 32 and K['ink'].shape == K['bare'].shape and callable(m.paint) and callable(m.bare)) or stop('32 px blocks with a bare twin only (the judge 03:28:43)'); _T[path, md5] = (t, m)
    return _T[path, md5]
def paint(B, K, w, s, k, seed, tab, tab_md5): t, m = table(tab, tab_md5); return m.paint(B, K, w, s, k, seed, t['bank'], t['bank_md5'])
def bare(B, K, w, s, k, seed, tab, tab_md5): t, m = table(tab, tab_md5); return m.bare(B, K, w, s, k, seed, t['bank'], t['bank_md5'])
