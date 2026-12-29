"""Mass and depth of the film from the FINE scan alone: lay an even film of mass m at depth d under the written face into bare columns of the 2.4 um stacks (through that scan's own response), find the faces again, compare 'painted less bare' with the measured 'ink less bare' at equal thickness."""
import sys,glob,os,json; sys.path.insert(0,'code'); import numpy as np,surf as SF,kernel as KE,mach as M
z=np.load('out/FINE.npz'); rel=z['rel']; A=z['A']; TB=[8,14,19,25,33,45]; q=np.nanmean(A,1)[:,0]; k=np.isfinite(q[:,0]); q=q[k]; mean=q.mean(0); se=q.std(0,ddof=1)/len(q)**.5; use=(rel>=-4)&(rel<=12); C=np.cov(q[:,use].T)/len(q); C+=np.eye(use.sum())*.15*np.trace(C)/use.sum(); iC=np.linalg.inv(C)
CA='TMP'; F=sorted(glob.glob(f'{CA}/*.npz')); f=np.linspace(-.5,.5,2001); K2=KE.unsharp(np.abs(f))*KE.phase(np.abs(f),2.399e-6,78.,.2197,1000.,KE.DB78)*np.exp(-2*np.pi**2*float(os.environ.get('SBF','1.15'))**2*f*f); k1=lambda d:(K2[None]*np.cos(2*np.pi*f[None]*d[:,None])).sum(1)*(f[1]-f[0]); dz=np.arange(-40,40.01,.1); tab=k1(dz); print('response of the 2.4 um scan to a thin film, per layer, at 0, 1, 2, 3, 4, 5 layers',k1(np.arange(6.)).round(3))
rng=np.random.default_rng(0); D=[]
for g in F:
    y=np.load(g); V=y['V'].astype(np.float32)/2; ok=np.isfinite(y['top'])&(y['lab']==0)&(y['bot']<V.shape[0]-14)&(y['top']>6)
    s=np.argwhere(ok[2:-2,2:-2])+2; s=s[rng.permutation(len(s))[:2500]]
    if len(s)<500: continue
    # small neighbourhoods 5 x 5 kept so that the face finder's blur works as before
    P=np.stack([V[:,a-2:a+3,b-2:b+3] for a,b in s],1); D.append((P,y['bot'][s[:,0],s[:,1]],y['top'][s[:,0],s[:,1]]))
P=np.concatenate([d[0] for d in D],1); B=np.concatenate([d[1] for d in D]); T=np.concatenate([d[2] for d in D]); mid=54.; print('bare columns',P.shape)
def look(P,mid0):
    n=P.shape[1]; V=P.reshape(P.shape[0],n,25); from scipy import ndimage as ndi; w=np.exp(-.5*(np.indices((5,5))-2.)**2).prod(0); w/=w.sum(); S=ndi.gaussian_filter1d((V*w.ravel()).sum(2),1.2,axis=0); m=S>68.; L=len(S); zz=np.arange(L)[:,None]; dist=np.where(m,np.abs(zz-mid0[None]),1e9); c=dist.argmin(0); dn=np.where(~m&(zz>=c[None]),zz,L).min(0); up=np.where(~m&(zz<=c[None]),zz,-1).max(0); i=np.arange(n); d=np.clip(dn,1,L-1); a,b=S[d-1,i],S[d,i]; bot=d-1+(a-68)/np.maximum(a-b,1e-3); u=np.clip(up,0,L-2); a,b=S[u,i],S[u+1,i]; top=u+(68-a)/np.maximum(b-a,1e-3); good=(dn<L-6)&(up>0); return V[:,:,12],top,bot,good
mid0=(B+T)/2; V0,t0,b0,g0=look(P,mid0)
def prof(V,b,s): zz=b[s][:,None]-rel[None]; fl=np.clip(np.floor(zz).astype(int),0,len(V)-2); w=np.clip(zz-fl,0,1); j=np.flatnonzero(s)[:,None]; return (V[fl,j]*(1-w)+V[fl+1,j]*w).mean(0)
def diff(m,d,sk=0.):
    zc=B-d/2.399; zz=np.arange(P.shape[0])[:,None]-zc[None]; add=0
    for a in ((0.,) if sk==0 else (-1.2,0,1.2)): add=add+np.interp(zz-a*sk/2.399,dz,tab)
    add=add/(1 if sk==0 else 3)*m/2.399; V1,t1,b1,g1=look(P+add[:,:,None,None].astype(np.float32),mid0); o=[]
    for x,y in zip(TB[:-1],TB[1:]):
        s,r=g1&(b1-t1>=x)&(b1-t1<y),g0&(b0-t0>=x)&(b0-t0<y)
        if min(s.sum(),r.sum())>300: o.append(prof(V1,b1,s)-prof(V0,b0,r))
    return np.mean(o,0),float(np.median(b1-b0)*2.399)
print('measured  ',*[f'{v:5.1f}' for v in mean[8:26:1]]); print('um below  ',*[f'{v*2.399:5.0f}' for v in rel[8:26]]); R=[]
for sk in (0.,3.):
    for d in (0.,3.,5.,7.,9.,11.):
        for m in (20,40,60,80,120):
            o,sh=diff(m,d,sk); r=(o-mean)[use]; R.append((float(r@iC@r),m,d,sk,sh,o))
R.sort(key=lambda r:r[0]); print('best fits: chi2 (numbers',use.sum(),'), mass grey x um, depth um, spread um, face pushed out um')
for r in R[:10]: print('  %.1f  m %d (= %.1f grey px of the coarse scan)  depth %.0f  spread %.0f  face +%.2f um'%(r[0],r[1],r[1]*.944/9.362,r[2],r[3],r[4]))
print('best      ',*[f'{v:5.1f}' for v in R[0][5][8:26]]); np.savez('out/F2FILM.npz',R=np.array([r[:5] for r in R]),mean=mean,se=se,rel=rel)
