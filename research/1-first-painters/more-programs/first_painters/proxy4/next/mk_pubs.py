"""mk_pubs.py: makes train3mixs.py from train3mix.py (30d2c4e5) and pod3d_ms.py from pod3d_m.py (42ab63b3) by the replacements below and nothing else. PUBS 511-514 = PUB 511-514 (arm MB: 8 crops with real ink + 8 blank crops of public TRAIN windows, no paint) with the public labels moved onto the ink: 0139 / 0814 by 9 px up and left (the judge 05:32:33), 0500P2 by 8."""
import base64, hashlib, zlib; m = lambda b: hashlib.md5(b).hexdigest()
def make(src, h, out, R):
    t = open(src).read(); assert m(t.encode()) == h, src
    for a, b in R: assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)
    open(out, 'w').write(t); return m(t.encode()), t
T = make('train3mix.py', '30d2c4e5e0f889f5eaf989d466d620f0', 'train3mixs.py', [
    ('class Mix:', '''MOVE = {'PHerc0139': (9, 9), 'PHerc0814': (9, 9), 'PHerc0500P2': (8, 8)}; UNKNOWN = 100          # PUBS: the public labels lie that far down and right of the ink
def moved(t, p, dy, dx):
    """lab scale128's real1s.py, word for word: px (y, x) gets the label that was written at (y + dy, x + dx); 100 = neither ink (128 or more) nor bare (64 or less) where that place is not visible papyrus"""
    o = np.full_like(t, UNKNOWN); h, w = t.shape; o[:h - dy, :w - dx] = np.where(p[dy:, dx:], t[dy:, dx:], UNKNOWN); return o
def straight(D): plain = D.T; D.plain = plain; D.T = lambda n: moved(np.asarray(plain(n)), D.P(n), *MOVE[D.q[n]['sample']]); return D
_Data = A.Data; A.Data = lambda *q, **k: straight(_Data(*q, **k))
class Mix:'''),
    ("def code(): return {'train3mix.py':", "def code(): return {'train3mixs.py':"), ("real if arm == 'MB' else", "real if arm == 'MS' else"),
    ("assert arm in ('MB', 'MX')", "assert arm == 'MS'"), ("json.dump(dict(arm=arm,", "json.dump(dict(moved=MOVE, arm=arm,"), ('usage: train3mix.py PACK SPLIT3 INKROOT OUT MB|MX:CELL:SEED', 'PUBS: this file is train3mix.py with every label moved onto the ink (MOVE below); its one arm MS is arm MB on those labels. Same windows, seeds, steps and recipe.\nusage: train3mixs.py PACK SPLIT3 INKROOT OUT MS:CELL:SEED')])
b = base64.b85encode(zlib.compress(T[1].encode(), 9)).decode()
P = make('pod3d_m.py', '42ab63b3ab9b937bc2ce5b29dcf3fb89', 'pod3d_ms.py', [
    ("EXTRA = {", f"EXTRA = {{'proxy4/next/train3mixs.py': ({T[0]!r}, {b!r}), "), ("{'train3mix'}.py", "{'train3mixs'}.py"),
    ("assert arms == ['MB', 'MX'] and len(sd) == 2 and CELL in ('0A', '0B')", "assert arms == ['MS'] and 1 <= len(sd) <= 4 and CELL == '0B'")])
print('train3mixs.py', T[0]); print('pod3d_ms.py', P[0])
