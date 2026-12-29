"""lab ink139 read449b.py: the reading of the test page. Estimator as in read449.py."""
import json,glob,numpy as np; LB='LABS/'; O=f'{LB}/ink139/out'; Z=[np.load(x) for x in sorted(glob.glob(f'{O}/F449B_*.npz'))]; q,bd,L,F,h=[np.concatenate([z[k] for z in Z]) for k in ('q','body','L','F','h')]; why={}
for z in Z:
    for k,v in json.loads(str(z['why'])).items(): why[k]=why.get(k,0)+v
T=np.load(f'{LB}/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True); place=T['place'].astype(str); scr=T['scroll'].astype(str); used=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); N=len(place); U=sorted(set(place[used])); rng=np.random.default_rng(59); Cd=np.stack([np.bincount(rng.integers(0,len(U),len(U)),minlength=len(U)) for _ in range(4000)]); g=np.where(used,np.searchsorted(U,place),0)
def pool(M):
    M=np.asarray(M,float); M=M[:,None] if M.ndim==1 else M; ok=used&np.isfinite(M).all(1); n=np.bincount(g[ok],minlength=len(U)).astype(float); P=np.zeros((len(U),M.shape[1])); np.add.at(P,g[ok],M[ok]); P/=np.maximum(n,1)[:,None]; w=np.sqrt(n); return (w@P)/w.sum(),(Cd@(w[:,None]*P))/(Cd@w)[:,None]
iv=lambda v,d: f'{v:+.3f} [{np.nanpercentile(d,2.5):+.3f}, {np.nanpercentile(d,97.5):+.3f}]'
def rowsof(b,X,j):
    """(N, 4): arm j minus divisor, o -1..+2, mean over the turns"""
    M=np.full((N,4),np.nan)
    for i in np.flatnonzero(bd==b):
        A=[]
        for r in range(3):
            if not np.isfinite(h[i,r]): continue
            z=int(np.rint(h[i,r]))+np.arange(-1,3)
            if z.min()<0 or z.max()>16: continue
            A.append(X[i,j,z]-X[i,3+r,z])
        if A: M[q[i]]=np.mean(A,0)
    return M
A=('LIE','MOVED','WRONG'); R={(b,a): rowsof(b,L,j) for b in ('letter','twin') for j,a in enumerate(A)}; RF={(b,a): rowsof(b,F,j) for b in ('letter','twin') for j,a in enumerate(A)}; S={}; ok=np.isfinite(R['letter','LIE'][:,0]); print('letters',int((bd=='letter').sum()),'usable',ok.sum(),'places',len(set(place[ok])),'0814:',int((scr[ok]=='PHerc0814').sum()),'| twins',int(np.isfinite(R['twin','LIE'][:,0]).sum()),'| left out',why)
for b in ('letter','twin'):
    for a in A: v,d=pool(R[b,a]); S[b,a]=(v,d,v.sum(),d.sum(1)); print(f'{b:6s} {a:5s} sum {iv(v.sum(),d.sum(1))} | '+' '.join(iv(v[j],d[:,j]) for j in range(4))+(' | shares '+' '.join(f'{v[j]/v.sum():.3f} [{np.percentile(d[:,j]/d.sum(1),2.5):.2f}, {np.percentile(d[:,j]/d.sum(1),97.5):.2f}]' for j in range(4)) if b=='letter' and a!='WRONG' else ''))
for b in ('letter','twin'):
    for x,y in (('MOVED','LIE'),('LIE','WRONG'),('MOVED','WRONG')): v,d=S[b,x][2]-S[b,y][2],S[b,x][3]-S[b,y][3]; e=S[b,x][0]-S[b,y][0]; print(f'{b:6s} {x}-{y} sum {iv(v,d)} | by o',' '.join(f'{t:+.3f}' for t in e))
r=S['letter','MOVED'][3]/S['letter','LIE'][3]; print('factor MOVED/LIE %.2f [%.2f, %.2f]'%(S['letter','MOVED'][2]/S['letter','LIE'][2],*np.percentile(r,(2.5,97.5))))
print('\nFINE, mean of the four layers | beyond brightness')
for b in ('letter','twin'):
    for a in A: v,d=pool(RF[b,a].mean(1)); v2,d2=pool((RF[b,a]-R[b,a]).mean(1)); print(f'{b:6s} {a:5s} {iv(v[0],d[:,0])} | {iv(v2[0],d2[:,0])}')
    v,d=pool((RF[b,'MOVED']-RF[b,'LIE']).mean(1)); print(b,'MOVED-LIE fine',iv(v[0],d[:,0]))
print('\nFIXED LAYERS 6..22, x1000 (minus the mean of the spots)')
fx=lambda b,X,j: (lambda M,i: (M.__setitem__(q[i],X[i,j]-np.nanmean(X[i,3:],1)),M)[1])(np.full((N,17),np.nan),np.flatnonzero((bd==b)))
for nm,X in (('bright',L),('fine',F)):
    for b in ('letter','twin'):
        M=[fx(b,X,j) for j in range(3)]
        for a,m in zip(A+('MOVED-LIE',),M+[M[1]-M[0]]): v,d=pool(m); print(f'{nm:6s} {b:6s} {a:9s}',' '.join(f'{1000*x:+4.0f}' for x in v),'| half widths',' '.join(f'{500*(np.percentile(d[:,j],97.5)-np.percentile(d[:,j],2.5)):.0f}' for j in range(17)))
print('\nSTANDS OUT'); t=R['twin','MOVED'].mean(1); t=t[np.isfinite(t)]
for a in A: m=R['letter',a].mean(1); m=m[np.isfinite(m)]; print(f'{a:5s} mean {m.mean():+.3f} / twin sd {t.std():.3f} = {m.mean()/t.std():.2f} spreads; above 0: {100*(m>0).mean():.0f} % (twin {100*(t>0).mean():.0f} %)')
json.dump({f'{b} {a}':dict(o=S[b,a][0].tolist(),sum=S[b,a][2],lo=float(np.percentile(S[b,a][3],2.5)),hi=float(np.percentile(S[b,a][3],97.5))) for b in ('letter','twin') for a in A},open(f'{O}/READ_449B.json','w'),indent=1)
