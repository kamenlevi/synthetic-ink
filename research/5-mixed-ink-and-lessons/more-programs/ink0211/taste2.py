"""lab ink0211 taste2.py (the test page): taste.py with the label map moved UP and LEFT by 9 px (sign +1) or, as a control, the wrong way (sign -1). Nothing else changes.
taste2.py test | taste2.py read (once)"""
import sys; A = sys.argv[1]; sys.argv = ['taste.py', 'none']; sys.path.insert(0, 'LABS/ink0211/code'); import numpy as np, taste as T
old, S = T.tp, 9
def move(t, P, s):
    """px (y, x) takes the old label at (y + s, x + s); px without one: label 0, not papyrus"""
    n = np.zeros_like(t); q = np.zeros_like(P); a = abs(s); d, e = (slice(0, -a), slice(a, None)) if s > 0 else (slice(a, None), slice(0, -a)); n[d, d] = t[e, e]; q[d, d] = True; return n, P & q
if A == 'test':
    t = np.zeros((1024, 1024), np.uint8); t[50, 60] = 200; P = np.ones(t.shape, bool); print('label point (50, 60) ->', [tuple(map(int, np.argwhere(move(t, P, s)[0])[0])) for s in (S, -S)], '| px kept', move(t, P, S)[1].mean().round(3))
if A == 'read':
    for nm, s in (('MOVED ONTO THE INK, 9 px up and left', S), ('CONTROL, no word: 9 px the wrong way', -S)):
        print('=====', nm); T.tp = lambda w, s=s: move(*old(w), s); a = T.read()
        if s > 0: print('--- known answer: +6 planted on gap marks'); b = T.read(6.); print(f'came back as {b - a:+.2f}')
