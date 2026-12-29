"""curve10.py: DEVELOPMENT after the count: would MORE STROKES lift calculated ink over .90? Epoch 9's stored numbers, fresh places by lot; the rule of film + smooth, stage 384, taught by every 8th, 4th, 2nd place and by all; mean over up to four ways to thin."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge10 as Q,judge5 as J
for sc in ('P4','0139'):
    s=Q.Scroll(sc,'e9'); c=s.c; v=lambda r:c.val(c(r[s.new])); best=max(v(s.real(Q.S384)),v(s.real(Q.ALL))); o=[]
    for kinds in (('film','smooth'),('smooth',),('film',)):
        l=[]
        for st in (8,4,2,1): x=[v(s.ink(Q.S384,kinds,st=st,k0=k)) for k in (range(st) if st<=4 else (0,2,4,6))]; l.append(f'{s.n[kinds[0]]//st} places {np.mean(x):.3f} ({(np.mean(x)-.5)/(best-.5):.2f})')
        print(sc,'+'.join(kinds),'|',' | '.join(l),'| real',round(best,3),flush=True)
