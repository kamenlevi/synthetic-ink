"""FIT places only: mean ink by distance from the outline, real - bare papyrus and paint - bare papyrus; by scroll. Tuning."""
import sys,json; H='LABS/first_painters/code/proxy4/next'; sys.path[:0]=[H,H+'/..']; import numpy as np, cv2, dials as L, fit_dials as F
C='DISK/prizes_renders/the painter lab/dials/cache'; J=json.load(open(C+'/LETTERS.json'))['letters']; h=F.halves(J); J=[x for x in J if h[x['place']]==0]; r=np.random.default_rng(1); q=F.Q1.lean(np.load(C+'/unit.npy'))[0]; B=[-12,-6,-3,0,2,4,6,8,11,14,18,24]; T={}; reach=[]
for i in r.permutation(len(J)):
    x=J[i]; z=np.load(f"{C}/{x['f']}"); K,M,st=z['K'],z['M'],z['st']; sd=cv2.distanceTransform((~K).astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform(K.astype(np.uint8),cv2.DIST_L2,5); reach.append(sd[M].max()); nn=(sd>0)&(sd<=14)
    if z['free'][nn].mean()<.7: continue
    P=L.crop(z['B'],M,z['D']/128.); f=lambda X,s: np.tensordot(q,(X.astype(np.float32)-s[0])/s[1],1); m=dict(real=f(z['V'],st[0]),raw=f(P,st[1]),blank=f(z['B'],st[1])); ok=z['free']|K; o=[]
    for k in m: n=z['N'] if k=='real' else z['Nh']; b=m[k][n].mean(); o.append([ (m[k][(sd>a)&(sd<=c)&ok].mean()-b) if ((sd>a)&(sd<=c)&ok).sum()>20 else np.nan for a,c in zip(B[:-1],B[1:])])
    T.setdefault(x['sc'],[]).append((x['place'],x['m'],o))
print('painted mask reaches (px outside the outline), median / 5 % / 95 %:',np.percentile(reach,[50,5,95]).round(1)); print('bins',list(zip(B[:-1],B[1:])))
for s,v in T.items():
    pl=np.array([a[0] for a in v]); A=np.array([a[2] for a in v]); u=np.unique(pl); g=[np.flatnonzero(pl==p) for p in u]; rr=np.random.default_rng(2); D={'real-blank':A[:,0]-A[:,2],'raw-blank':A[:,1]-A[:,2]}
    for k,d in D.items(): bo=np.array([np.nanmean(d[np.concatenate([g[j] for j in rr.integers(len(g),size=len(g))])],0) for _ in range(500)]); print(s,len(v),len(u),k,np.nanmean(d,0).round(3).tolist(),'+-',((np.percentile(bo,97.5,0)-np.percentile(bo,2.5,0))/2).round(3).tolist())
