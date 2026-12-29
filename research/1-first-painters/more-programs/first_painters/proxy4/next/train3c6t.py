"""the painter lab train3c6t.py: THE C6T ARM (typical halo) FOR ROUND 3 ((275) 042f7d33 4, (276) cd222ba8 5; our yes 10:31 via the lead 10:36).
C6T = C6's build at P_FE3 = P_typ 0.299 (C6T_C1 bed683bd), run under its OWN tag T3__C6T__0B__sS ((276) 5: not T3__C6__).
How: this file runs lab c6's train3c6.py 2b10a508 itself (md5 asserted; c6dial fe209731 beside it asserted too), with exactly five exact-string
substitutions in its source text, each asserted to occur the stated number of times, and nothing else:
  (1) the run tag            nm = f'T3__C6__{c}__s{s}'   ->  nm = f'T3__C6T__{c}__s{s}'                                  (1x)
  (2) the cell / P pin       assert cell == 'C6' and     ->  assert cell == 'C6T' and a.p_fe3 == 0.299 and               (1x)
  (3) the arm name in the two records   arm='C6',        ->  arm='C6T',                                                  (2x)
  (4) code(): adds this wrapper's md5    {'train3c6.py':  ->  {'train3c6t.py': WRAP_MD5, 'train3c6.py':                   (1x)
  (5) the docstring's tag line          Tag T3__C6__0B__sS.  ->  Tag T3__C6T__0B__sS (as run by train3c6t).               (1x)
The patched text is compiled under train3c6.py's own path, so HERE / NX / code() / logger resolve exactly as for C6 (train3c6.py's md5 in code() and
'logger' stays 2b10a508). Data, paint, neighbours, F, logging ((258) 5 by mlog) and every refusal are C6's.
"""
import os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); md5b = lambda b: hashlib.md5(b).hexdigest()
TC6, DIAL = f'{HERE}/train3c6.py', f'{HERE}/c6dial.py'
md5b(open(TC6, 'rb').read()) == '2b10a50834c9365a51bc0eb4ed271364' or sys.exit('REFUSED: train3c6.py is not 2b10a508')
md5b(open(DIAL, 'rb').read()) == 'fe209731e053ca66d95b4d8b25dc95ba' or sys.exit('REFUSED: c6dial.py is not fe209731')
WRAP_MD5 = md5b(open(os.path.abspath(__file__), 'rb').read())
src = open(TC6).read()
SUBS = [("nm = f'T3__C6__{c}__s{s}'", "nm = f'T3__C6T__{c}__s{s}'", 1),
        ("assert cell == 'C6' and", "assert cell == 'C6T' and a.p_fe3 == 0.299 and", 1),
        ("arm='C6',", "arm='C6T',", 2),
        ("def code(): return {'train3c6.py':", "def code(): return {'train3c6t.py': WRAP_MD5, 'train3c6.py':", 1),
        ("Tag T3__C6__0B__sS.", "Tag T3__C6T__0B__sS (as run by train3c6t).", 1)]
for old, new, n in SUBS:
    src.count(old) == n or sys.exit(f'REFUSED: {old!r} occurs {src.count(old)}x, not {n}x'); src = src.replace(old, new)
'T3__C6__' not in src or sys.exit('REFUSED: a T3__C6__ tag is left')
g = {'__name__': '__main__', '__file__': TC6, 'WRAP_MD5': WRAP_MD5}
exec(compile(src, TC6, 'exec'), g)
