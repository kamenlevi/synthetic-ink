"""judge2.py TAG .. : like judge211.py, short: the simple programs and the first single measures (shift and spread), with the real strokes' own outline"""
import sys,glob; sys.path[:0]=["LABS/sameink/ink211"]; import tell3 as T,numpy as np; B='DISK/Prizes/SAMEINK/B211/'
for t in sys.argv[1:]:
    Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; g=np.concatenate([z['piece'] for z in Z]); F={k:np.array([T.feats(z[k][j],z['mask0' if k=='real' else 'mask'][j]) for z in Z for j in range(len(z['mask']))]) for k in ('real','ours')}; print(t,len(g),'| ours against real',T.judges(F['ours'],F['real'],g,g)); print('   ',' ; '.join(f'{a} {b[0]}{c}' for a,b,c,*_ in T.single(F['ours'],F['real'],14)))
