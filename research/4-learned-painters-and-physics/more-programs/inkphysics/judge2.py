"""judge2.py [e9|cpu|fake]: THE MENDED JUDGE of the best net's inner numbers (IDEAS_1726.md, the test page), PHerc 0139, windings the net never learned. For a mark m (inked less bare; for made ink: stroke less twin) of the 1,360 numbers and of the net's own log odds (gm): noise S = half the spread of bare cells + half the spread INSIDE inked cells, each about its own mean; what the net already reads is taken out, rest = m - s c, s = gm / (c' S^-1 c), c = how the numbers go with the net's log odds g; the new direction is r = x' (S + L)^-1 rest, every number in spreads of a bare cell. SCORE = g + K r, both in spreads of bare cells: THE NET'S ANSWER STAYS WHOLE, the new direction is added with a small fixed weight. Headline L = 10, K = .25; K = .1, .5 and L = 100 are prints. (Tried first on a planted case, test_judges.py: with L = 1000 even perfect ink gained nothing, and with the net's own weight s, ink that hardly moves the net's answer threw that answer away.) Whole WINDINGS left out, in six groups, of real crops and of the places where made ink lay. Count: AUC of inked over bare cells of 16 px inside a crop, crops of one window together, weighted by inked cells, less the net alone; 95 % by windows. Noughts: labels exchanged inside every crop; the rules of seam, US, UM (no ink).
Main arm 'calc' = half my film (str) and half light film on a loosened surface (mr8), each brought to size 1; all other arms are prints."""
import sys,glob,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE; from scipy.linalg import cho_factor,cho_solve
H='LABS/inkphysics'; LAM=(10.,100.); WAY=((10.,.25),(10.,.1),(10.,.5),(100.,.25)); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); MP=json.load(open(f'{H}/out/MADE_PLACES.json')); LK=json.load(open('LABS/mark/PLACES.json'))['look']
def fine():
    f=f'{H}/out/FINE_PLACES.json'
    if not os.path.exists(f):
        LE={16,17,28,29,35,39,40,41,43,44,45,46}; B=json.load(open(f'{H}/out/BARE92.json')); inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3))); o=[]
        for j in range(len(B)):
            if BE.wind(B[j][0]) in LE or len(o)>=55: continue
            Z=[np.load(f'{H}/big/{s}/{j}.npz') if os.path.exists(f'{H}/big/{s}/{j}.npz') else None for s in ('HOST','HOST3','HOST4')]
            if any(z is None or 'bad' in z.files for z in Z) or max((inner(Z[0][f'm{k}'])==1).sum() for k in range(3))<4: continue
            o.append(BE.wind(B[j][0]))
        json.dump(o,open(f,'w'))
    return json.load(open(f))
def load(tag):
    z=np.load(f'{H}/big/CARD/IN.npz'); q=lambda f:int(f.split('_')[-1][:-4]); F=sorted(glob.glob(f'{H}/big/CARD/CPU_[0-9]*.npz' if tag=='cpu' else f'{H}/big/CARD/OUT{tag}_[0-9]*.npz'),key=q); O=[np.load(f) for f in F]; R=np.concatenate([o['rows'] for o in O]).astype(np.float32); G=np.concatenate([o['logit'] for o in O]).astype(np.float64); ix=np.concatenate([o['i'] for o in O]) if 'i' in O[0].files else np.arange(len(R)); kind,grp,name,cel=(z[k][ix] for k in ('kind','grp','name','cells')); FP=fine()
    wind=np.array([(BE.wind(W[g][0]) if g<10000 else U[g-10000][2]) if k=='real' else BE.wind(W[MP[g]][0]) if k=='made' else FP[g] if k=='fine' else LK[g]['wind'] for k,g in zip(kind,grp)]); assert len(set(wind[kind=='real'].tolist()))<=14 and not set(wind[kind=='real'].tolist())&{16,17,28,29,35,39,40,41,43,44,45,46},'windings'; return R,G,kind,grp,name,cel,wind
def st(X,g): m=X.mean(0); Q=X-m; return m,Q.T@Q/len(Q),Q.T@(g-g.mean())/len(Q),float(g.mean()),len(X)
def rules(m,gm,S,c):
    """-> {L: (w, s)}"""
    I=np.eye(len(S)); v=cho_solve(cho_factor(S+.01*I),c); s=gm/float(c@v); d=m-s*c; return {L:(cho_solve(cho_factor(S+L*I),d),s) for L in LAM},d
def auc(x,y): y=np.sort(y); return ((np.searchsorted(y,x,'left')+np.searchsorted(y,x,'right'))/2/len(y)).sum()
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else ''; t0=time.time(); R,G,kind,grp,name,cel,wind=load(tag); re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; st_={(kind[i],grp[i]):i for i in np.flatnonzero(name=='skintwin')}; bc={(kind[i],grp[i]):i for i in np.flatnonzero(name=='barecol')}; rng=np.random.default_rng(0)
    X=[];g=[];Y=[];Ys=[];w=[];wi=[]
    for i in re:
        a,b=cel[i]==1,cel[i]==2; k=a|b
        if a.sum()<1 or b.sum()<3: continue
        X.append(R[i][k]-R[i][b].mean(0)); g.append(G[i][k]-G[i][b].mean()); y=a[k].astype(int); Y.append(y); Ys.append(rng.permutation(y)); w+=[grp[i]]*k.sum(); wi+=[wind[i]]*k.sum()
    X,g,Y,Ys=map(np.concatenate,(X,g,Y,Ys)); w,wi=np.array(w),np.array(wi); TB=[(R[i]-R[i].mean(0),G[i]-G[i].mean(),wind[i]) for i in tw.values()]; sd=np.sqrt(np.average([X[Y==0].var(0),np.concatenate([q[0] for q in TB]).var(0)],axis=0))+1e-6; X=(X/sd).astype(np.float32); TB=[(a/sd,b,c) for a,b,c in TB]; ARM={}
    for nm in dict.fromkeys(name[np.isin(kind,('made','fine','mark'))&~np.isin(name,('twin','skintwin','mbare','barecol'))]):
        D=[]
        for i in np.flatnonzero(name==nm):
            t=(st_ if nm=='skin' else bc if nm=='inkcol' else tw).get((kind[i],grp[i])); on=cel[i]==1
            if t is not None and on.any(): D.append(((R[i][on]-R[t][on])/sd,G[i][on]-G[t][on],(R[i][on]-R[t].mean(0))/sd,G[i][on]-G[t].mean(),wind[i]))
        if len(D)>=6: ARM[nm]=D
    WI=np.unique(wi); UW=np.unique(w); ix={u:np.flatnonzero(w==u) for u in UW}; UW=np.array([u for u in UW if (Y[ix[u]]==1).any() and (Y[ix[u]]==0).sum()>=3]); den=np.array([(Y[ix[u]]==1).sum() for u in UW],float); cnt=lambda s:np.array([auc(s[ix[u]][Y[ix[u]]==1],s[ix[u]][Y[ix[u]]==0]) for u in UW]); val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); J=rng.integers(0,len(UW),(2000,len(UW))); own=cnt(g); SC={}; LIK={}
    size_=[(wi==x).sum() for x in WI]; GR=[[] for _ in range(min(6,len(WI)))]; [GR[int(np.argmin([sum(size_[list(WI).index(q)] for q in g_) for g_ in GR]))].append(x) for x in WI[np.argsort(size_)[::-1]]]
    for f in GR:
        o=~np.isin(wi,f); te=~o; TBf=[q for q in TB if q[2] not in f]; b0=st(np.concatenate([X[o&(Y==0)]]+[q[0] for q in TBf]),np.concatenate([g[o&(Y==0)]]+[q[1] for q in TBf])); r1=st(X[o&(Y==1)],g[o&(Y==1)]); bz=st(X[o&(Y==0)],g[o&(Y==0)]); M={'REAL INK':(r1[0]-bz[0],r1[3]-bz[3],r1[1],r1[2])}; s1=st(X[o&(Ys==1)],g[o&(Ys==1)]); s0=st(X[o&(Ys==0)],g[o&(Ys==0)]); M['labels exchanged']=(s1[0]-s0[0],s1[3]-s0[3],s1[1],s1[2]); M['REAL, noise of bare only (as before)']=(*M['REAL INK'][:2],b0[1],b0[2])
        for nm,D in ARM.items():
            E=[d for d in D if d[4] not in f]
            if len(E)<5: continue
            k=st(np.concatenate([d[2] for d in E]),np.concatenate([d[3] for d in E])); M[nm]=(np.concatenate([d[0] for d in E]).mean(0),float(np.concatenate([d[1] for d in E]).mean()),k[1],k[2])
        size=lambda q:float(np.sqrt(q[0]@cho_solve(cho_factor(.5*(b0[1]+q[2])+10*np.eye(1360)),q[0])))
        if 'str' in M and 'mr8' in M: a,b=M['str'],M['mr8']; za,zb=size(a),size(b); M['calc = film + loosened (MAIN)']=(a[0]/za+b[0]/zb,a[1]/za+b[1]/zb,.5*(a[2]+b[2]),.5*(a[3]+b[3]))
        ref=None
        for nm,(m,gm,S1,c1) in M.items():
            S,c=.5*(b0[1]+S1),.5*(b0[2]+c1); RL,d=rules(m,gm,S,c)
            if nm=='REAL INK': ref=(d,cho_factor(.5*(b0[1]+r1[1])+10*np.eye(1360)))
            q=cho_solve(ref[1],d); LIK.setdefault(nm,[]).append(float(q@ref[0]/np.sqrt((q@d)*(ref[0]@cho_solve(ref[1],ref[0])))))
            nb=o&(Y==0); sg=g[nb].std(); rr={L:(lambda y:y/y[nb].std())(X@v) for L,(v,_) in RL.items()}; [SC.setdefault((nm,L,K),np.zeros(len(g))).__setitem__(te,g[te]/sg+K*rr[L][te]) for L,K in WAY]; SC.setdefault((nm,'alone',0),np.zeros(len(g)))[te]=rr[10.][te]
    print(f'{len(R)} windows read; {len(re)} real crops on {len(UW)} windows, windings {WI.tolist()}; {int(den.sum())} inked cells. THE NET ALONE {val(own):.4f} [{np.percentile([val(own,j) for j in J],2.5):.3f}, {np.percentile([val(own,j) for j in J],97.5):.3f}]  ({time.time()-t0:.0f}s)\n{"arm":38s} places  its rest like real ink\'s | gain over the net at K = .25 [95 % by windows] | K = .1, K = .5, L = 100 | the new direction alone')
    for nm in [k for k in ('REAL INK','REAL, noise of bare only (as before)','labels exchanged','calc = film + loosened (MAIN)') if (k,*WAY[0]) in SC]+[k for k in ARM if (k,*WAY[0]) in SC]:
        c=[cnt(SC[nm,L,K]) for L,K in WAY]; al=cnt(SC[nm,'alone',0]); e=[val(c[0],j)-val(own,j) for j in J]; print(f'{nm:38s} {len(ARM[nm]) if nm in ARM else "":>5} {np.mean(LIK[nm]):+.2f}   | {val(c[0])-val(own):+.4f} [{np.percentile(e,2.5):+.4f}, {np.percentile(e,97.5):+.4f}] | '+' '.join(f'{val(x)-val(own):+.4f}' for x in c[1:])+f' | {val(al):.3f}',flush=True)
    np.savez(f'{H}/out/JUDGE2{tag}.npz',den=den,own=own,win=UW,**{f'{k[0]}|{k[1]}|{k[2]}':cnt(v) for k,v in SC.items()}); print(f'({time.time()-t0:.0f}s)')
