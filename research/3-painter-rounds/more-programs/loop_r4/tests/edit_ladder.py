"""edit_ladder.py: one-time edit of mk_dv.py, mkver.py and tests/identity_r4.py: the ladder's dv.py keeps only the dials Ap and Rp (B2's dial lives in bold2)."""
s = open('mk_dv.py').read()
def cut(s, a, b): i = s.index(a); return s[:i] + s[s.index(b, i):]
def r(s, a, b): assert s.count(a) == 1, (s.count(a), a[:70]); return s.replace(a, b)
s = r(s, ', Dz=0.0)")', ')")'); s = r(s, ", 'Dz')\")", ")\")"); s = r(s, "D['Rp'] is None and D['Dz'] == 0\")", "D['Rp'] is None\")"); s = r(s, "three dials, by exact", "two dials, by exact")
s = cut(s, "Dz  THE SHEET LIES DEEPER", "Rp  THE LADDER"); s = cut(s, "def sink(B, K, dz, X15, move):", "def prof_paint("); s = cut(s, "                    if D['Dz']: Da, Db", "                    if RP is not None:"); s = r(s, "and not D['Dz'] ", ""); s = r(s, "none of Ap / Dz / Wa", "none of Ap / Wa")
m = open('mkver.py').read(); m = r(m, ", r4sink=dict(Dz=1.0), r4all=dict(Dz=1.0, Js=2, Dq=2 / 3, Sc=.5, Ro=1.0, Ct=1, Nb=2))          # r4film, r4faint: reserves", ")"); m = r(m, ", r4film=dict(Ap=film), r4faint=dict(Sv=.8)", "")
t = open('tests/identity_r4.py').read(); t = r(t, "('r4soak', 'r4sink', 'r4all')", "('r4soak',)"); t = r(t, "'r4sham', 'r4sink', 'r4soak', 'r4all')", "'r4sham', 'r4soak')")
open('mk_dv.py', 'w').write(s); open('mkver.py', 'w').write(m); open('tests/identity_r4.py', 'w').write(t); print('edited')
