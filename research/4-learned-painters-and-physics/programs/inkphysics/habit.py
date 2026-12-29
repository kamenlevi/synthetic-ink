"""habit.py: the one thing a film can't carry: real labels sit on slightly thicker, wholer sheet. Four numbers (thickness, thin share, mass, holes: ink less bare, in the bare cells' own units) decide by lot WHERE calculated strokes are laid: bare cells get weights exp(l.g) so that their mean shape shifts by just these numbers."""
import numpy as np
USE=(3,6,7,8)          # thickness, thin, mass, holes of geom.py
def weights(g,target,it=60):
    """g [n,4] shape of bare cells (spreads of a bare cell, mean 0), target [4] -> weights, mean 1"""
    l=np.zeros(4); g=np.clip(g,-4,4)
    for _ in range(it):
        w=np.exp(g@l-(g@l).max()); w/=w.sum(); m=w@g; H=(g*w[:,None]).T@g-np.outer(m,m); l+=np.linalg.solve(H+1e-3*np.eye(4),target-m)*.7
    return w*len(w),l
