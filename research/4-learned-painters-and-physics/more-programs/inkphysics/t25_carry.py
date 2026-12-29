"""Does the machine CARRY ink's look? The 42 numbers, ink less bare, at the same cells of the 28 patches: real coarse scan against the coarse scan PREDICTED from the 2.4 um scan alone (filter fitted on other patches)."""
import sys,os,json; sys.path.insert(0,'code'); import numpy as np,mach as M,patch as P,feats as FE,t13_bands as T,pickle; from scipy import ndimage as ndi
S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(M.pf(l))]; CA='TMP'; os.makedirs(CA,exist_ok=True); D=[]
for l in S:
    f=f'{CA}/{os.path.basename(M.pf(l))}'
    if not os.path.exists(f): d=np.load(M.pf(l)); sh,r,_=M.rough(d,'F2',(0,0,0)); np.savez(f,C=d['C'][6:23],B=M.basis(d,'F2',sh,lay=range(6,23)).astype(np.float32))
    z=np.load(f); D.append(dict(l=l,C=z['C'].astype(np.float32),B=z['B'],N=M.normal(z['B'],z['C'].astype(np.float32))))
sd=np.load('out/LOOK_a.npz')['sd']; A=[]; LK=[]
for i,o in enumerate(D):
    l=o['l']; a=M.solve([q['N'] for j,q in enumerate(D) if j!=i],1e-8); Q=np.clip(np.rint(M.predict(o['B'],a)),1,255); lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; r=[]
    rng=np.random.default_rng(i); dl=o['C']-Q
    for V in (o['C'],Q): X,_=FE.raw(V.astype(np.uint8)); r.append(X[1:-1,1:-1]/sd)
    h=11; I=(lab==1).reshape(h,16,h,16).mean((1,3))[1:-1,1:-1]; J=(lab==0).reshape(h,16,h,16).mean((1,3))[1:-1,1:-1]; p,q=(I>.8),(J>.9)
    if p.sum()>4 and q.sum()>8: A.append([x[p].mean(0)-x[q].mean(0) for x in r]); LK.append(p.sum()**.5)
A=np.array(A); w=np.array(LK); m=np.average(A,axis=0,weights=w); df=A[:,1]-A[:,0]; e=df.std(0)/len(A)**.5; er=A[:,0].std(0)/len(A)**.5; print(len(A),'patches; spreads of a (smoothed) cell')
for i,k in enumerate(('grey','w3','w6','w12','w24','like6','like12')): print(f'{k:7s} real',' '.join(f'{v:+.2f}' for v in m[0][6*i:6*i+6]),' error '+' '.join(f'{v:.2f}' for v in er[6*i:6*i+6]),'| predicted',' '.join(f'{v:+.2f}' for v in m[1][6*i:6*i+6]),' error of the difference '+' '.join(f'{v:.2f}' for v in e[6*i:6*i+6]))
