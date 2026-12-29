"""How far could a PERFECT film (without the thicker sheet that real ink's labels sit on) teach the linear reader? Mean look of real ink less what the sheet's shape explains, taken from other windings, with the bare papyrus' own covariance."""
import sys,os,json; sys.path.insert(0,'code'); import numpy as np,bench as BE
W=json.load(open('out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,[]) if os.path.exists(f'big/G/{d["i"]}.npz')]; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); sd=np.load('out/LOOK_a.npz')['sd']
for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); G=np.load(f'big/G/{d["i"]}.npz')['G']; d['G']=BE.smooth(G-G[d['ok']].mean(0),d['ok'])
Gb=np.concatenate([d['G'][bare(d)] for d in D if bare(d).sum()>50]); mu,s=Gb.mean(0),Gb.std(0)+1e-6
def E(G): X=np.clip((G-mu)/s,-4,4); k=X.shape[1]; return np.concatenate([np.ones((len(X),1)),X,X**2]+[X[:,[i]]*X[:,[j]] for i in range(k) for j in range(i)],1)
Zb=np.concatenate([d['Z'][bare(d)] for d in D if bare(d).sum()>50]); B=E(Gb); co=np.linalg.solve(B.T@B+1e-3*len(B)*np.eye(B.shape[1]),B.T@Zb)
for d in D: d['R']=d['Z']-(E(d['G'].reshape(-1,9))@co).reshape(d['Z'].shape)
grp=np.array([(BE.wind(d['seg'])-23)//4 for d in D]); S={k:(np.zeros(len(D)),np.zeros(len(D))) for k in ('real ink','real mean look, bare covariance','film part only, bare covariance','shape part only')}
for h in np.unique(grp):
    tr=[d for d,k in zip(D,grp) if k!=h]; p=np.concatenate([d['Z'][real(d)] for d in tr]); q=np.concatenate([d['Z'][bare(d)][::3] for d in tr]); rp=np.concatenate([d['R'][real(d)] for d in tr]).mean(0)-np.concatenate([d['R'][bare(d)][::3] for d in tr]).mean(0); C=np.cov(q.T); A=C+.05*np.trace(C)/42*np.eye(42); dm=p.mean(0)-q.mean(0); ws={'real ink':BE.fit(p,q),'real mean look, bare covariance':np.linalg.solve(A,dm),'film part only, bare covariance':np.linalg.solve(A,rp),'shape part only':np.linalg.solve(A,dm-rp)}
    for i in np.flatnonzero(grp==h):
        a,b=real(D[i]),bare(D[i])
        if a.sum()<4 or b.sum()<50: continue
        for k,w in ws.items(): S[k][0][i]=BE.auc_w(D[i]['Z']@w,a,b).sum(); S[k][1][i]=a.sum()
u=S['real ink'][1]>0; m0,_,_,v0=BE.boot(S['real ink'][0][u],S['real ink'][1][u])
for k in S: m,lo,hi,v=BE.boot(S[k][0][u],S[k][1][u]); r=(v-.5)/(v0-.5); print(f'{k:34s} {m:.4f} [{lo:.4f}, {hi:.4f}]  share {(m-.5)/(m0-.5):.3f} [{np.percentile(r,2.5):.3f}, {np.percentile(r,97.5):.3f}]')
