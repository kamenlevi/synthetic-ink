"""room25.py : IS THERE MORE ROOM FOR A LESSON THAN .02? (for the test page; the lead, 25 Dec 17:38: 'judge where the first net is weak; count what we'd gain in use'.) Only numbers stored on 24 Dec: epoch 9, PHerc 0139, places by lot on open windows, labels opened before. A look: no word, nothing is picked for the answer it gives; it only says which measure and which ground see the CEILING lesson (a straight rule from as many real letters of other windings) most surely.
MEASURES: PAIRS = an inked cell above a bare one of the same window (as before). FOUND = share of the inked cells above ONE threshold for all windows that lets 1 in 100 (1 in 30, 1 in 300) of the surely bare cells through: what we'd gain in use.
GROUND: all windows; the WEAK third: windings are ranked by the plain net's PAIRS on one half of their windows (by lot) and judged on the other half, 30 lots, never by the windows judged.
Also: what the maker's own long lesson with real letters brought: the FINAL net against the FIRST on the same stored crops, on windings the final net was taught and on those it never met."""
import sys,time; sys.argv=['x']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,glob,judge5 as J,types,bench as BE; t0=time.time(); H=J.H; f4=np.float32
src=open(f'{H}/code/judge10.py').read(); src2=src.replace("mid=J.mid;","mid=lambda a:np.asarray(a);").replace("sd=np.concatenate([s.L,s.T]).std(0)+1e-6; s.L,s.X,s.T=((a/sd).astype(f4) for a in (s.L,s.X,s.T))","md=np.median(s.L,0); s.gl=s.gl-np.median(s.gl); sd=np.concatenate([s.L-md,s.T-md]).std(0)+1e-6; s.L,s.X,s.T=(((a-md)/sd).astype(f4) for a in (s.L,s.X,s.T))").replace("np.concatenate([(a[o]-np.median(b,0))/sd for a,b,o,*_ in E])","np.concatenate([(a[o]-md)/sd for a,b,o,*_ in E])"); assert src2.count('md=np.median(s.L,0)')==1 and src2.count('(a[o]-md)/sd')==1
Q=types.ModuleType('Q2'); exec(compile(src2,'judge10_plain','exec'),Q.__dict__); WD=json.load(open(f'{H}/out/WIND.json')); BE.wind=lambda x:WD[x]; T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught'])
s=Q.Scroll('0139','e9'); print(f'loaded {time.time()-t0:.0f}s',flush=True); R=dict(real_all=s.real(Q.ALL),real_384=s.real(Q.S384),ink=s.ink(Q.S384,('film','smooth')),seam=s.ink(Q.S384,('seam',))); print(f'rules {time.time()-t0:.0f}s',flush=True)
SC={'plain net':s.g}; [SC.update({f'+ {a} {n}':s.g+a*R[k]}) for n,k in (('real letters','real_all'),('real letters (384)','real_384'),('my old ink','ink'),('seam, no ink','seam')) for a in (.25,.5,1.)]
Y,v,w=s.Yl,s.vl,s.wl; uw=np.unique(w); wi=np.searchsorted(uw,w); vs=np.unique(v); vw=np.array([w[v==x][0] for x in vs]); both=np.array([(Y[v==x]==1).sum()>0 and (Y[v==x]==2).sum()>=3 for x in vs]); print(f'{len(Y)} cells of {len(vs)} windows, {int(both.sum())} with both kinds, {len(uw)} windings; inked cells {(Y==1).sum()}, surely bare {(Y==2).sum()}')
def pairs(S,vv):
    o=[]
    for x in vv: k=v==x; a,b=S[k][Y[k]==1],S[k][Y[k]==2]; o.append((J.auc(a,b),len(a)))
    return np.array(o,float)          # sum of wins, inked cells
class Found:
    """share of inked cells over the threshold that lets a share q of the bare ones through, for weights by winding"""
    def __init__(f,S,mask): b=mask&(Y==2); a=mask&(Y==1); i=np.argsort(-S[b]); f.b,f.bw=S[b][i],wi[b][i]; j=np.argsort(-S[a]); f.a,f.aw=S[a][j],wi[a][j]
    def __call__(f,m,q): c=np.cumsum(m[f.bw]); k=np.searchsorted(c,q*c[-1]); t=f.b[min(k,len(f.b)-1)]; n=np.searchsorted(-f.a,-t); W=m[f.aw]; return W[:n].sum()/max(W.sum(),1e-9)
r=np.random.default_rng(7); K=len(uw); DR=[np.bincount(r.integers(0,K,K),minlength=K).astype(float) for _ in range(600)]; one=np.ones(K); QS=(.01,1/30,1/300)
def table(mask,vv,title):
    print(f'\n{title}: {len(vv)} windows, inked cells {int((mask&(Y==1)).sum())}, bare {int((mask&(Y==2)).sum())}, windings {len(np.unique(w[mask]))}'); P0=None; res={}
    for n,S in SC.items():
        p=pairs(S,vv); pw=np.searchsorted(uw,[w[v==x][0] for x in vv]); g=lambda m:(m[pw]*p[:,0]).sum()/max((m[pw]*p[:,1]).sum(),1e-9); F_=Found(S,mask); val=[g(one)]+[F_(one,q) for q in QS]; dr=np.array([[g(m)]+[F_(m,q) for q in QS] for m in DR])
        if P0 is None: P0=(val,dr); print(f'  {n:26s} PAIRS {val[0]:.3f} | FOUND at 1 in 100 {val[1]:.3f}, 1 in 30 {val[2]:.3f}, 1 in 300 {val[3]:.3f}'); continue
        d=np.array(val)-P0[0]; sd=(dr-P0[1]).std(0)*np.sqrt(K/(K-1)); res[n]=(d,sd); print(f'  {n:26s} '+' | '.join(f'{x:+.3f} +-{y:.3f} ({x/max(y,1e-9):+.1f})' for x,y in zip(d,sd)),flush=True)
    return res
vb=vs[both]; allm=np.isin(v,vb); A=table(allm,vb,'ALL WINDOWS WITH INK AND BARE PAPYRUS (gain +- error, how many errors)')
# the weak third, 30 lots
base=pairs(s.g,vb); bw=vw[both]; ac={}; print('\nTHE WEAK THIRD OF WINDINGS, ranked on one half of their windows, judged on the other (30 lots, both ways):',flush=True)
for L in range(30):
    q=np.random.default_rng(100+L); h=np.zeros(len(vb),bool)
    for a in np.unique(bw): i=q.permutation(np.flatnonzero(bw==a)); h[i[:len(i)//2]]=1
    for side in (h,~h):
        lv={a:base[side&(bw==a),0].sum()/base[side&(bw==a),1].sum() for a in np.unique(bw) if (side&(bw==a)).any() and (~side&(bw==a)).any()}; ks=sorted(lv,key=lv.get); n_=[base[~side&(bw==a),1].sum() for a in ks]; cut=np.searchsorted(np.cumsum(n_),sum(n_)/3)+1; weak=ks[:cut]; vv=vb[~side&np.isin(bw,weak)]; m=np.isin(v,vv); F0=Found(s.g,m); p0=pairs(s.g,vv); x0=[p0[:,0].sum()/p0[:,1].sum(),F0(one,.01),F0(one,1/30)]; ac.setdefault('plain net',[]).append(x0)
        for n in ('+ 0.25 real letters','+ 0.5 real letters','+ 1.0 real letters','+ 0.5 real letters (384)','+ 0.25 my old ink','+ 0.5 my old ink','+ 0.5 seam, no ink'): p=pairs(SC[n],vv); f_=Found(SC[n],m); ac.setdefault(n,[]).append([p[:,0].sum()/p[:,1].sum()-x0[0],f_(one,.01)-x0[1],f_(one,1/30)-x0[2]])
for n,x in ac.items(): x=np.array(x); print(f'  {n:26s} PAIRS {x[:,0].mean():+.3f} (lots {x[:,0].std():.3f}) | FOUND at 1 in 100 {x[:,1].mean():+.3f} ({x[:,1].std():.3f}) | at 1 in 30 {x[:,2].mean():+.3f} ({x[:,2].std():.3f})')
# the maker's long lesson: FINAL less FIRST on the same crops
z=np.load(f'{J.C_}/IN.npz'); q_=lambda f:int(f.split('_')[-1][:-4]); kind,grp,cel=z['kind'],z['grp'],z['cells']; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); fin=np.concatenate([np.load(f)['logit'] for f in sorted(glob.glob(f'{J.C_}/OUT_[0-9]*.npz'),key=q_)]); o=[np.load(f) for f in sorted(glob.glob(f'{J.C_}/OUTe9_[0-9]*.npz'),key=q_)]; ie=np.concatenate([a['i'] for a in o]); fe=np.concatenate([a['logit'] for a in o]); k=kind[ie]=='real'; ie,fe=ie[k],fe[k]; wd=np.array([WD[W[g][0]] for g in grp[ie]]); print(f"\nTHE MAKER'S OWN LONG LESSON WITH REAL LETTERS, {len(ie)} picked crops both nets read:")
for t_,m in (('windings the final net was taught',np.isin(wd,list(T))),('windings it never met',~np.isin(wd,list(T)))):
    a=lambda G:np.array([(J.auc(G[i][cel[ie[i]]==1],G[i][cel[ie[i]]==2]),(cel[ie[i]]==1).sum()) for i in np.flatnonzero(m) if (cel[ie[i]]==1).any() and (cel[ie[i]]==2).sum()>=3],float); x,y=a(fe),a(fin[ie]); val=lambda p:p[:,0].sum()/p[:,1].sum(); g=np.random.default_rng(1); d=[(lambda j:val(y[j])-val(x[j]))(g.integers(0,len(x),len(x))) for _ in range(1000)]; print(f'  {t_}: {len(x)} crops on {len(np.unique(wd[m]))} windings: FIRST {val(x):.3f}, FINAL {val(y):.3f}, gain {val(y)-val(x):+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}] by crops')
print(f'({time.time()-t0:.0f}s, {time.process_time():.0f}s of processor)')
