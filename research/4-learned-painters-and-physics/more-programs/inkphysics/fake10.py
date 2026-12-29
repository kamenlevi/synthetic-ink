"""fake10.py make|clean: made-up answers for IN10.npz (tag fakeT) to run judge10.py from file to word: every fresh cell gets the stored numbers of a cell of the same label from the picked crops of its scroll, the seam strokes those of roll"""
import numpy as np,sys,os,glob; sys.path.insert(0,'LABS/inkphysics/code'); import judge5 as J; C=J.C_
if sys.argv[1]=='clean': [os.remove(f) for f in glob.glob(f'{C}/OUT10fakeT_*.npz')+glob.glob(f'{J.H}/out/JUDGE10_fakeT.json')]; sys.exit()
z=np.load(f'{C}/IN10.npz'); n=len(z['kind']); R=np.zeros((n,36,1360),np.float16); G=np.zeros((n,36)); r=np.random.default_rng(3)
for sc in ('0139','P4'):
    D=J.load(sc,'e9'); k=np.flatnonzero(D['kind']=='real'); X=D['R'][k].reshape(-1,1360); g=D['G'][k].ravel(); y=D['cel'][k].ravel(); P={l:np.flatnonzero(y==l) for l in (0,1,2)}
    for i in np.flatnonzero(z['sc']==sc):
        if z['kind'][i]=='seam': j=next(q for q in np.flatnonzero(D['name']=='roll') if D['grp'][q]==z['grp'][i]); R[i],G[i]=D['R'][j],D['G'][j]; continue
        for l in (0,1,2): c=np.flatnonzero(z['cells'][i]==l); q=P[l if len(P[l]) else 2][r.integers(len(P[l if len(P[l]) else 2]),size=len(c))]; R[i][c],G[i][c]=X[q],g[q]
    del D,X
for a in range(0,n,100): np.savez(f'{C}/OUT10fakeT_{a//100}.npz',rows=R[a:a+100],logit=G[a:a+100],i=np.arange(a,min(a+100,n)))
print('made up',n)
