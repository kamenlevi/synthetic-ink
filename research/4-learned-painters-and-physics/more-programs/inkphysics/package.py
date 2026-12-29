"""WITHDRAWN, 24 Dec 21:15. DON'T USE. It was measured against a net I had weakened by taking every crop's own middle off; beside the PLAIN net it loses (Paris 4 -.039, 0139 -.005 by lot). RESULTS.md, 21:09. Kept only so that the count can be repeated.
package.py: THE LABEL-FREE PACKAGE for the winner's net on a scroll nobody has letters of (the test page, words C and D; what it can and can't do: README_GENERATOR.md, last part). No scan is opened here: numbers in, numbers out.
  L = lesson(rows, logit, strokes)      rows [n, 36, 1360], logit [n, 36]: the net's inner numbers (lab copy's inner.py, order 640 384 192 96 48, averaged to cells of 16 px, 6 x 6 a crop of 128 px) and its log odds, for n crops BY LOT of the scroll's own papyrus (300 or more, no choosing);
                                        strokes = {'film': (S, T, on), 'smooth': (S, T, on)}: the same for crops WITH a made stroke (S) and the same crops without it (T), on [m, 36] bool = cells inside the stroke (over .9 inked). 50 to 60 places a kind are enough.
  score, ink, self_ = apply(L, rows, logit)   for any crops of the same scroll: score = g + self + .5 ink. Every crop is measured against its OWN middle: more than half a crop full of ink turns it round. For a map overlap the crops and average.
  package.py test                       the same numbers as judge10.py on the stored crops of Paris 4 and 0139"""
import sys; import numpy as np; from scipy.linalg import cho_factor,cho_solve
f4=np.float32; S384,FINE=np.arange(640,1024),np.arange(1024,1360); FLOOR=30.
mid=lambda a:a-np.median(a,axis=1,keepdims=True); flat=lambda a:a.reshape(-1,a.shape[-1])
def cov(B): B=B-B.mean(0); return (B.T@B/len(B)).astype(f4)
def solve(S0,S1,m): return cho_solve(cho_factor(f4(.5)*(S0+S1)+f4(FLOOR*len(m)/1360)*np.eye(len(m),dtype=f4)),m)
def lesson(rows,logit,strokes):
    P=flat(mid(rows.astype(f4))); T=flat(mid(np.concatenate([v[1] for v in strokes.values()]).astype(f4)))          # twins that two kinds share may stand in twice: harmless
    sd=np.concatenate([P,T]).std(0)+1e-6; P,T=P/sd,T/sd; g=mid(logit.astype(float)[...,None])[...,0].ravel(); gs=g.std(); g=g/gs; c=S384; B=np.concatenate([P[:,c],T[:,c]]); S0=cov(B); F=cho_factor(S0+f4(FLOOR*len(c)/1360)*np.eye(len(c),dtype=f4)); M=[]
    for S,Tw,on in strokes.values(): a=((S.astype(f4)-Tw)[on]/sd)[:,c]; b=((S.astype(f4)-np.median(Tw.astype(f4),axis=1,keepdims=True))[on]/sd)[:,c]; m=a.mean(0); M.append((m/np.sqrt(m@cho_solve(F,m)),cov(b)))
    vi=solve(S0,np.mean([b for _,b in M],0),np.mean([a for a,_ in M],0)); vi=vi/(B@vi).std(); s=g+.5*(P[:,c]@vi); c=FINE; hi=P[s>=np.quantile(s,.9)][:,c]; B=np.concatenate([P[:,c],T[:,c]]); vs=solve(cov(B),cov(hi),hi.mean(0)-P[s<=np.quantile(s,.5)][:,c].mean(0)); vs=vs/(B@vs).std(); return dict(sd=sd,gs=gs,ink=vi,self=vs)
def apply(L,rows,logit):
    X=mid(rows.astype(f4))/L['sd']; g=mid(logit.astype(float)[...,None])[...,0]/L['gs']; i=X[...,S384]@L['ink']; s=X[...,FINE]@L['self']; return g+s+.5*i,i,s
if __name__=='__main__' and sys.argv[1:]==['test']:
    sys.path.insert(0,'LABS/inkphysics/code'); import judge10 as Q,judge5 as J,glob
    for sc in ('P4','0139'):
        D=J.load(sc,'e9'); z=np.load(f'{J.C_}/IN10.npz'); O=[np.load(f) for f in sorted(glob.glob(f'{J.C_}/OUT10e9_[0-9]*.npz'),key=lambda f:int(f.split('_')[-1][:-4]))]; ix=np.concatenate([o['i'] for o in O]); k=z['kind'][ix]=='lot'+sc; R=np.concatenate([o['rows'] for o in O])[k].astype(f4); G=np.concatenate([o['logit'] for o in O])[k].astype(float); C=z['cells'][ix][k]; w=z['wind'][ix][k]; win=z['win'][ix][k]; tw={int(g):i for i,g in enumerate(D['grp']) if D['kind'][i]=='made' and D['name'][i]=='twin'}; out=np.zeros(G.shape); own=np.zeros(G.shape)
        for x in np.unique(w):          # one winding or surface left out at a time
            st={}
            for nm in ('film','smooth'): i=np.array([q for q in np.flatnonzero(D['name']==nm) if D['wind'][q]!=x]); st[nm]=(D['R'][i],D['R'][[tw[int(D['grp'][q])] for q in i]],D['cel'][i]==1)
            L=lesson(R[w!=x],G[w!=x],st); out[w==x]=apply(L,R[w==x],G[w==x])[0]; own[w==x]=G[w==x]-np.median(G[w==x],1,keepdims=True)
        c=J.Count(C.ravel(),np.repeat(win,36),np.repeat(w,36)); a,b=c(own.ravel()),c(out.ravel()); print(f'{sc}: the net alone {c.val(a):.4f}, with the package {c.val(b):.4f}, gain {Q.fm(c.diff(b,a))}  (judge10.py: '+{'P4':'+.0270','0139':'+.0324; it also used the crops by lot of the first turn'}[sc]+')',flush=True)
