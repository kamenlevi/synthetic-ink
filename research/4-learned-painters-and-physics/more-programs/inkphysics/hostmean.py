"""window means (42 numbers) for the hosts' windows, so that a host cell can be levelled as any other cell; scan only"""
import sys,json,os; sys.path.insert(0,'code'); import numpy as np,patch as P,feats as FE; from scipy import ndimage as ndi
L=json.load(open('out/BARE92.json')); W=json.load(open('out/OPEN_WINDOWS.json')); pos={(w[5],w[6]):i for i,w in enumerate(W)}; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; O={}
for i in sorted({pos[l[5],l[6]] for l in L}):
    f=f'big/L_a/{i}.npz'
    if os.path.exists(f): z=np.load(f); X,n=z['X'],z['n']
    else: X,n=FE.raw(np.asarray(v[W[i][5]][W[i][6]]))
    ok=ndi.binary_erosion(np.pad(n>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]; O[str(i)]=X[ok].mean(0)
np.savez('out/HOSTMEAN.npz',**O); print(len(O),'windows')
