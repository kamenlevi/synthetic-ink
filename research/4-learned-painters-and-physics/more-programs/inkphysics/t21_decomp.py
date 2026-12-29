"""How much of real ink's look is the film, how much the sheet's shape (thickness, holes, where the faces lie)? In bare cells the 42 numbers are predicted from the shape (squares and products too); what is left over is compared ink against bare. And: how well does shape alone, look alone, look less shape tell ink from bare (windings left out)."""
import sys; sys.path.insert(0,'code'); import json,os,numpy as np,bench as BE,patch as P
W=json.load(open('out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,[]) if os.path.exists(f'big/G/{d["i"]}.npz')]; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); sd=np.load('out/LOOK_a.npz')['sd']
def ex(G): X=(G-G.mean(0))/ (G.std(0)+1e-6); X=np.clip(X,-4,4); k=X.shape[1]; return np.concatenate([X,X**2]+[X[:,[i]]*X[:,[j]] for i in range(k) for j in range(i)],1)
for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); G=np.load(f'big/G/{d["i"]}.npz')['G']; d['G']=BE.smooth(G-G[d['ok']].mean(0),d['ok'])
use=[d for d in D if bare(d).sum()>50]; Gb=np.concatenate([d['G'][bare(d)] for d in use]); mu,s=Gb.mean(0),Gb.std(0)+1e-6
def E(G): X=np.clip((G-mu)/s,-4,4); k=X.shape[1]; return np.concatenate([np.ones((len(X),1)),X,X**2]+[X[:,[i]]*X[:,[j]] for i in range(k) for j in range(i)],1)
Zb=np.concatenate([d['Z'][bare(d)] for d in use]); B=E(Gb); co=np.linalg.solve(B.T@B+1e-3*len(B)*np.eye(B.shape[1]),B.T@Zb); print('share of the bare cells own swing explained by shape',(1-((Zb-B@co)**2).mean(0)/(Zb**2).mean(0)).reshape(7,6).round(2).tolist())
for d in D: q=d['G'].reshape(-1,d['G'].shape[-1]); d['R']=d['Z']-(E(q)@co).reshape(d['Z'].shape)
R=[d for d in D if real(d).sum()>8 and bare(d).sum()>50]; w=np.array([real(d).sum()**.5 for d in R]); f=lambda key:np.average([d[key][real(d)].mean(0)-d[key][bare(d)].mean(0) for d in R],axis=0,weights=w); a,b=f('Z'),f('R'); 
np.save('out/LEFT.npy',b)
for i,k in enumerate(BE.KIND): print(f'{k:7s} whole look',' '.join(f'{v:+.2f}' for v in a[6*i:6*i+6]),'  what is left after shape',' '.join(f'{v:+.2f}' for v in b[6*i:6*i+6]))
gi=['share with sheet','bottom','top','thickness','rough bottom','rough top','thin','mass','holes']; g=np.array([d['G'][real(d)].mean(0)-d['G'][bare(d)].mean(0) for d in R]); print('shape itself, ink less bare in spreads of a bare cell',dict(zip(gi,(np.average(g,axis=0,weights=w)/s).round(2).tolist())))
grp=np.array([(BE.wind(d['seg'])-23)//4 for d in D]); res={}
for key in ('Z','R','G','ZG'):
    N=np.zeros(len(D));M=np.zeros(len(D)); X=lambda d:d['Z'] if key=='Z' else d['R'] if key=='R' else (d['G']-0)/s if key=='G' else np.concatenate([d['Z'],d['G']/s],-1)
    for h in np.unique(grp):
        tr=[d for d,k in zip(D,grp) if k!=h]; wv=BE.fit(np.concatenate([X(d)[real(d)] for d in tr]),np.concatenate([X(d)[bare(d)][::3] for d in tr]))
        for i in np.flatnonzero(grp==h):
            p,q=real(D[i]),bare(D[i])
            if p.sum()<4 or q.sum()<50: continue
            N[i]=BE.auc_w(X(D[i])@wv,p,q).sum(); M[i]=p.sum()
    k=M>0; print({'Z':'42 numbers','R':'42 numbers less shape','G':'shape alone (9 numbers)','ZG':'both'}[key],'ink above bare %.4f [%.4f, %.4f]'%BE.boot(N[k],M[k])[:3])
