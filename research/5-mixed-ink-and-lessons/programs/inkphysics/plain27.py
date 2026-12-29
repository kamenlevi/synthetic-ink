"""plain27.py: the winner's FINAL net on PHerc 0139, for the list SENTENCES_FINAL_NET.md: on the windings it was TAUGHT (out/TAUGHT_0139.json) and on those it NEVER MET by name, side by side: its plain answer; rules of made ink (film + smooth less the untouched twin), of real letters of other windings and of seams, alone; and the net + .25 rule less the plain net. Stored numbers of the 224 real crops (judge5's load), one middle for the whole scroll, nothing taken off a crop; the judged winding left out of every rule. Opened long ago: DEVELOPMENT."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import json,numpy as np,judge5 as J,bench as BE; H=J.H; WD=json.load(open(f'{H}/out/WIND.json')); BE.wind=lambda x:WD[x]; T=json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']; f4=np.float32
D=J.load('0139',''); R,G,kind,grp,name,cel,wind=(D[k] for k in ('R','G','kind','grp','name','cel','wind')); re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; B=np.concatenate([R[i] for i in tw.values()]); sd=B.std(0)+1e-6; B=(B/sd).astype(f4); B-=B.mean(0); S=(B.T@B/len(B)).astype(f4); S[np.diag_indices(len(S))]+=30
X=np.concatenate([R[i] for i in re])/sd; X=(X-np.median(X,0)).astype(f4); Y=np.concatenate([cel[i] for i in re]); w=np.repeat(wind[re],36); v=np.repeat(grp[re],36); g=np.concatenate([G[i] for i in re]); g=(g-np.median(g))/g.std()
def arm(nms):
    E=[(np.mean([(R[i][o]-R[tw[kind[i],grp[i]]][o]).mean(0)/sd],0),wind[i],n) for n in nms for i in np.flatnonzero(name==n) if (kind[i],grp[i]) in tw for o in [cel[i]==1] if o.any()]
    return np.array([e[0] for e in E],f4),np.array([e[1] for e in E]),np.array([e[2] for e in E])
A={'made ink':arm(('str','nf')),'seam':arm(('seam',))}; ws=np.unique(w); P={k:np.zeros(len(X)) for k in ('made ink','seam','real letters')}
M=[];q=[]
for q_ in ws:
    j=w==q_; ms=[]
    for k,(a,wa,na) in A.items(): d=[a[(wa!=q_)&(na==n)].mean(0) for n in np.unique(na)]; ms.append(np.sum([x/np.sqrt((x**2).mean()) for x in d],0))
    o=~j; ms.append(X[o&(Y==1)].mean(0)-X[o&(Y==2)].mean(0)); q+=[j]*3; M+=ms
Z=np.linalg.solve(S.astype(float),np.array(M,float).T)
for k in range(len(q)): r=X[q[k]]@Z[:,k]; P[('made ink','seam','real letters')[k%3]][q[k]]=r
P={k:x/x.std() for k,x in P.items()}
for lab,m in (('TAUGHT',np.isin(w,T)),('NEVER MET',~np.isin(w,T))):
    c=J.Count(Y[m],v[m],w[m]); f=lambda r:c(r[m]); pl=f(g); z=lambda r:c.rng(((f(r),),lambda a:a)); t=lambda q:f'{q[0]:.4f} [{min(q[1][0],q[2][0]):.3f}, {max(q[1][1],q[2][1]):.3f}]'; d=lambda q:f'{q[0]:+.4f} [{min(q[1][0],q[2][0]):+.3f}, {max(q[1][1],q[2][1]):+.3f}]'
    print(f'{lab}: windings {sorted(set(w[m].tolist()))}, {len(c.ix)} windows with both kinds, {int(c.den.sum())} inked cells\n  plain net {t(z(g))}\n  '+'\n  '.join(f'{k:13s} alone {t(z(r))} | net + .25 of it less the plain net {d(c.diff(f(g+.25*r),pl))}' for k,r in P.items()),flush=True)
