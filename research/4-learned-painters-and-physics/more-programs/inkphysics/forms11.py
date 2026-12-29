"""forms11.py: DEVELOPMENT (labels opened, answers seen): which FORM of ink teaches stage 384 of epoch 9 best? 15 variants (lists11.py) against film and smooth at the SAME half of the places. For each: rule alone on Paris 4 by lot | Paris 4 picked | 0139 by lot (fresh) | 0139 picked, how alike its mark is to real ink's (cosine in noise units, real ink of all windings), and how far the net's own answer moves. Then mixtures of the best."""
import sys,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J,types; src=open('LABS/inkphysics/code/judge10.py').read(); a_='s.L,s.X,s.T=((a/sd).astype(f4)'; assert src.count(a_)==1; Q=types.ModuleType('Q'); exec(compile(src.replace(a_,'s.sd=sd; s.xw=np.repeat(grp[re],36); '+a_),'judge10_plus','exec'),Q.__dict__); from scipy.linalg import cho_factor,cho_solve
f4=np.float32; C_=J.C_; z=np.load(f'{C_}/IN11.npz'); O=[np.load(f) for f in sorted(glob.glob(f'{C_}/OUT11e9_[0-9]*.npz'),key=lambda f:int(f.split('_')[-1][:-4]))]; ix=np.concatenate([o['i'] for o in O]); R11=np.concatenate([o['rows'] for o in O]).astype(f4); G11=np.concatenate([o['logit'] for o in O]).astype(float); NM=list(dict.fromkeys(z['name'].tolist())); print(len(ix),'of',len(z['name']),'read'); res={}; c=Q.S384
class Both:
    def __init__(b,sc):
        s=b.s=Q.Scroll(sc,'e9'); D=J.load(sc,'e9'); tw={int(g):i for i,g in enumerate(D['grp']) if D['kind'][i]=='made' and D['name'][i]=='twin'}; m=z['sc'][ix]==sc; b.move={}
        # the scale of judge10.Scroll again (cells by lot + twins)
        s.half={g for g in tw if g%2==0}
        b.D,b.tw,b.m=D,tw,m
    def add(b,sd):
        s=b.s
        for nm in NM:
            E=[(R11[k],b.D['R'][b.tw[int(z['grp'][i])]],z['cells'][i]==1,b.D['wind'][b.tw[int(z['grp'][i])]],int(z['grp'][i]),G11[k],b.D['G'][b.tw[int(z['grp'][i])]]) for k,i in enumerate(ix) if b.m[k] and z['name'][i]==nm]; E=[e for e in E if e[2].any()]
            if len(E)>4: s.A[nm]=(np.concatenate([(a[o]-t[o])/sd for a,t,o,*_ in E]).astype(f4),np.concatenate([(a[o]-np.median(t,0))/sd for a,t,o,*_ in E]).astype(f4),np.concatenate([[w]*int(o.sum()) for a,t,o,w,*_ in E]),np.concatenate([[p]*int(o.sum()) for a,t,o,w,p,*_ in E])); s.n[nm]=len(E); b.move[nm]=float(np.concatenate([(g-h)[o] for a,t,o,w,p,g,h in E]).mean()/s.gl.std())
def scale(s): return None
def run(sc):
    b=Both(sc); s=b.s; sd=s.sd; b.add(sd); cp=J.Count(s.Y,s.xw,s.wx)
    def picks(nms,st=1):
        out=np.zeros(len(s.X))
        for f in s.F+[[x] for x in np.unique(s.wx) if not any(x in g for g in s.F)]:
            te=np.isin(s.wx,f)
            if not te.any(): continue
            P=s.L[~np.isin(s.wl,f)][:,c]; T=s.T[~np.isin(s.wt,f)][:,c]; B=np.concatenate([P,T]); S0=Q.cov(B); L=f4(30.*384/1360); E=np.eye(384,dtype=f4); F=cho_factor(S0+L*E); M=[]
            for k in nms: d,q,w,p=s.A[k]; m=~np.isin(w,f)&(p%st==0); a=d[m][:,c].mean(0); M.append((a/np.sqrt(a@cho_solve(F,a)),Q.cov(q[m][:,c])))
            v=cho_solve(cho_factor((f4(.5)*(S0+np.mean([x for _,x in M],0))+L*E).astype(f4)),np.mean([a for a,_ in M],0)); out[te]=s.X[te][:,c]@v/(B@v).std()
        return cp.val(cp(out))
    B=np.concatenate([s.L,s.T])[:,c]; F=cho_factor(Q.cov(B)+f4(30.*384/1360)*np.eye(384,dtype=f4)); y=np.concatenate([s.Y,s.Yl]); X=np.concatenate([s.X,s.L])[:,c]; mr=X[y==1].mean(0)-X[y==2].mean(0); nr=np.sqrt(mr@cho_solve(F,mr)); alike=lambda k,st=1:(lambda a:float(a@cho_solve(F,mr)/np.sqrt(a@cho_solve(F,a))/nr))(s.A[k][0][s.A[k][3]%st==0][:,c].mean(0)); lots=lambda nms,st:s.c.val(s.c(s.ink(c,nms,st=st)[s.new])); return b,lots,picks,alike
P4,Z=run('P4'),run('0139'); say=lambda nms,st:(P4[1](nms,st),P4[2](nms,st),Z[1](nms,st),Z[2](nms,st)); print('form                | Paris 4 by lot, picked | 0139 by lot, picked | mean | like real ink: Paris 4, 0139 | the net moves')
for nms,st in [(('smooth',),2),(('film',),2),(('film','smooth'),2)]+[((k,),1) for k in NM]:
    r=say(nms,st); res[nms]=np.mean(r); print(f'{"+".join(nms):19s} | {r[0]:.4f} {r[1]:.4f} | {r[2]:.4f} {r[3]:.4f} | {np.mean(r):.4f} | '+(f'{P4[3](nms[0],st):+.2f} {Z[3](nms[0],st):+.2f} | '+(f'{P4[0].move[nms[0]]:+.2f} {Z[0].move[nms[0]]:+.2f}' if nms[0] in P4[0].move else '') if len(nms)==1 else ''),flush=True)
best=sorted([k for k in res if len(k)==1 and k[0] in NM],key=lambda k:-res[k])[:5]; print('best forms',[k[0] for k in best])
for nms in ((best[0][0],best[1][0]),(best[0][0],best[1][0],best[2][0]),tuple(k[0] for k in best)): r=say(nms,1); print(f'{"+".join(nms):40s} | {r[0]:.4f} {r[1]:.4f} | {r[2]:.4f} {r[3]:.4f} | {np.mean(r):.4f}',flush=True)
