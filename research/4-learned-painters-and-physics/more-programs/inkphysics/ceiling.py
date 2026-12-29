"""ceiling.py SCROLL: THE FAIR CEILING. How much of what a scroll's real ink teaches a linear rule could any ink teach that is laid on bare papyrus? Real ink's mark (42 numbers, ink less bare of the same window) is split in two: the part that the plain shape of the sheet explains (thickness, relief of both faces, mass, holes, height; law learned on bare cells only, with squares) and what is left. Each part alone is made a rule and judged on all windows. 95 % by whole windows."""
import sys,json,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; n=sys.argv[1]; D=[]; er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]
if n=='0139':
    W=json.load(open(f'{H}/out/OPEN_WINDOWS.json'))
    for d in BE.load('a',W,[]):
        f=f'{H}/big/G/{d["i"]}.npz'
        if os.path.exists(f): D.append((d['X'],np.load(f)['G'],d['ok'],d['ok']&(d['I']>.6)&(d['I']+d['J']>.9),d['ok']&(d['J']>.9)&(d['I']<.02)))
else:
    for pk in {'0841':['new0841a'],'0009B':['new0009b','new0009b2']}[n]:
        lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
        for i in range(len(lab)): z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=er(z['n']); I,J=FE.cells(np.asarray(lab[i])); D.append((z['X'],np.load(f'{H}/big/D2/G_{pk}_{i}.npz')['G'],ok,ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)))
D=[d for d in D if d[2].sum()>=200]; sd=np.sqrt(np.mean([BE.level(x,ok)[ok].var(0) for x,_,ok,_,_ in D],0)); A=[];B=[];GA=[];GB=[];w=[]
for x,g,ok,a,b in D:
    if a.sum()<4 or b.sum()<50: continue
    Z=BE.smooth(BE.level(x,ok,sd),ok); g=np.where(np.isfinite(g),g,0); g=BE.smooth(g-g[ok].mean(0),ok); A.append(Z[a]-Z[b].mean(0)); B.append(Z[b]-Z[b].mean(0)); GA.append(g[a]-g[b].mean(0)); GB.append(g[b]-g[b].mean(0))
gs=np.concatenate(GB).std(0)+1e-9; ex=lambda g:(lambda q:np.concatenate([q,q*q],-1))(np.clip(g/gs,-4,4)); Bz=np.concatenate(B)[::3]; Bg=ex(np.concatenate(GB)[::3]); mu=Bg.mean(0); co=np.linalg.solve((Bg-mu).T@(Bg-mu)+50*np.eye(Bg.shape[1]),(Bg-mu).T@Bz); C=np.cov(Bz.T); C=C+.05*np.trace(C)/42*np.eye(42); wt=np.array([len(a)**.5 for a in A]); m=np.average([a.mean(0) for a in A],axis=0,weights=wt); p=np.average([(ex(g)-mu).mean(0)@co for g in GA],axis=0,weights=wt); den=np.array([len(a) for a in A],float); J=[np.random.default_rng(k).integers(0,len(A),len(A)) for k in range(1000)]
def judge(v): u=np.linalg.solve(C,v); return np.array([(lambda a,b:((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/2/len(b)).sum())(a@u,np.sort(b@u)) for a,b in zip(A,B)])
R=judge(m); val=lambda q,i=slice(None):q[i].sum()/den[i].sum(); print(f'{n}: {len(A)} windows; real ink teaches {val(R):.4f}; shape of the sheet explains {1-((Bz-(Bg-mu)@co)**2).mean()/(Bz**2).mean():.2f} of bare papyrus\' own scatter'); O=json.load(open(f'{H}/out/D2Q.json')) if os.path.exists(f'{H}/out/D2Q.json') else {}
np.savez(f'{H}/out/CEIL_{n}.npz',m=m,p=p,C=C,sd=sd); L=judge(m-p); rows=[('WHAT IS LEFT for ink (mark less shape)',m-p),('the shape\'s part alone',p)]+[(f'made: {k}',np.array(o[n][3:])) for k,o in O.items() if n in o]
for k,v in rows: q=judge(v); s=[(val(q,i)-.5)/(val(R,i)-.5) for i in J]; f=[(val(q,i)-.5)/(val(L,i)-.5) for i in J]; print(f'  {k:42s} {val(q):.4f} = {(val(q)-.5)/(val(R)-.5):.2f} of real [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}]; of the ceiling {(val(q)-.5)/(val(L)-.5):.2f} [{np.percentile(f,2.5):.2f}, {np.percentile(f,97.5):.2f}]')
