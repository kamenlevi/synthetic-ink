"""First look at ink: ink less bare, layer by layer, in the real coarse scan and in the one predicted from the fine scans (filter fitted on OTHER patches), and how far the label lies off (move the label, see where the difference is largest)."""
import sys; sys.path.insert(0,'code'); import json,numpy as np,mach as M,os,t13_bands as T,patch as P; from scipy import ndimage as ndi
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))]; D=[T.load(l) for l in S]; X=lambda o:np.concatenate([o['F2'],o['F1']]); N=[M.normal(X(o),o['C']) for o in D]; N2=[M.normal(o['F2'],o['C']) for o in D]; E=[]; HI=[]
for i,(l,o) in enumerate(zip(S,D)):
    lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; Pm=M.predict(X(o),M.solve([q for j,q in enumerate(N) if j!=i],1e-8)); P2=M.predict(o['F2'],M.solve([q for j,q in enumerate(N2) if j!=i],1e-8)); g=np.s_[:,10:-10,10:-10]; L=lab[10:-10,10:-10]; a,b=L==1,L==0
    d=lambda V:V[g][:,a].mean(1)-V[g][:,b].mean(1); E.append((d(o['C']),d(Pm),d(P2))); print(l[0],'ink px',a.sum(),'bare px',b.sum(),'| ink less bare by layer 3..24 REAL',d(o['C']).round(1).tolist()); print('                                   PREDICTED',d(Pm).round(1).tolist())
    best=[]
    for dy in range(-12,13,2):
        for dx in range(-12,13,2):
            q=np.roll(lab,(dy,dx),(0,1))[24:-24,24:-24]; v=o['C'][5:16,24:-24,24:-24].mean(0); best.append((v[q==1].mean()-v[q==0].mean() if (q==1).sum()>200 else -9,dy,dx))
    HI.append(np.array([b[0] for b in best]).reshape(13,13))
e=np.array(E); print('MEAN of',len(E),'patches: real',e[:,0].mean(0).round(1).tolist()); print('             predicted (both)',e[:,1].mean(0).round(1).tolist()); print('             predicted (F2)  ',e[:,2].mean(0).round(1).tolist())
h=np.mean(HI,0); k=np.unravel_index(h.argmax(),h.shape); print('label moved by (rows, columns) for the largest brightness gain',k[0]*2-12,k[1]*2-12,h.max().round(2),'at 0,0',h[6,6].round(2)); print(h[::2,::2].round(1))
