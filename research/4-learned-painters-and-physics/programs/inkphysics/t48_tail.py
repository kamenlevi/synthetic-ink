"""t48_tail.py: the whole distribution of ink's skin, not only its mean. Same map as t47_spots.py. Share of px over a height, inside strokes and in sham strokes; what ink adds at each height. Then the mix 'share p of the stroke with extra grey G (own spread s)' fitted to the histogram."""
import sys,glob; sys.path.insert(0,'code'); src=open('code/t47_spots.py').read().split("rng=np.random.default_rng(0)\nfor q,nm")[0]; src=src.replace("i_=cov(a-a[bare].mean(),ink)","HI[q].append((np.histogram(a[ink]-a[bare].mean(),BINS)[0]/ink.sum(),np.mean([np.histogram(a[s]-m,BINS)[0]/s.sum() for s,m in sh],0))); i_=cov(a-a[bare].mean(),ink)").replace("R={q:[]","import numpy as np; BINS=np.array([-99,-25,-20,-15,-10,-5,0,5,10,15,20,25,30,40,50,99.]); HI={q:[] for q in (0,1)}; R={q:[]",1); exec(src)
from scipy.stats import norm; from scipy.optimize import minimize
rng=np.random.default_rng(0)
for q,nm in ((0,'WRITTEN'),(1,'OTHER')):
    X=np.array(HI[q]); n=len(X); m=X.mean(0); d=X[:,0]-X[:,1]; print(nm,'bins',[f'{a:.0f}..{b:.0f}' for a,b in zip(BINS[:-1],BINS[1:])]); print('  ink ',(100*m[0]).round(1).tolist()); print('  sham',(100*m[1]).round(1).tolist()); print('  ink less sham, % of the area',(100*d.mean(0)).round(1).tolist(),'+-',(100*d.std(0)/n**.5).round(1).tolist())
    # sham as the bare law: fine histogram by interpolation of its cumulative curve
    c=np.concatenate([[0],np.cumsum(m[1])]); e=BINS.copy(); e[0]=-35; e[-1]=45; gx=np.arange(-60,120,.5); cb=np.interp(gx,e,c); pb=np.diff(cb); gx=gx[:-1]+.25
    def mix(p,G,s,b):
        k=np.arange(-60,120,.5); k=np.arange(-80,80.1,.5); w=norm.pdf(k,G,max(s,.5)); w/=w.sum(); hit=np.convolve(pb,w,'same') ; nothit=pb; tot=(1-p)*nothit+p*hit; cc=np.interp(BINS+0,gx+.25,np.cumsum(tot)); cc[0]=0; cc[-1]=1; return np.diff(cc)
    er=d.std(0)/n**.5+.002
    f=lambda t:(((mix(1/(1+np.exp(-t[0])),t[1],np.exp(t[2]),0)-m[0])/er)**2).sum(); best=min((minimize(f,[a,g,1.],method='Nelder-Mead',options=dict(maxiter=600)) for a in (-2,-1,0) for g in (8,15,30)),key=lambda r:r.fun); t=best.x; print('  best mix: share %.2f, extra grey %.1f, spread %.1f, misfit %.1f for %d numbers'%(1/(1+np.exp(-t[0])),t[1],np.exp(t[2]),best.fun,len(er)-3))
    for p,G in ((.12,41.5),(.3,13.),(.5,8.),(.15,28.)): r=min((minimize(lambda t:(((mix(p,G,np.exp(t[0]),0)-m[0])/er)**2).sum(),[1.],method='Nelder-Mead') for _ in (0,)),key=lambda r:r.fun); print(f'    share {p} grey {G}: misfit {r.fun:.0f} (own spread {np.exp(r.x[0]):.1f})')
