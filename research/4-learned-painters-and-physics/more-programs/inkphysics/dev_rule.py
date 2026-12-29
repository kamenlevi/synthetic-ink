"""dev_rule.py PART: DEVELOPMENT on the OLD net's stored answers (softloss, PHerc 0139, opened before) of the rule that will read epoch 9: which made strokes, which floor L, which noise, how many places, how large a share K beside the net's own answer. NO LABEL of the judged scroll enters the rule: noise = all 36 cells of the real crops of OTHER windings WITHOUT their labels + the made strokes' bare twins. PART a: single arms and floors; b: mixtures; c: number of places. -> logs/dev_rule_<PART>.log"""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge2 as J2; from scipy.linalg import cho_factor,cho_solve
part=sys.argv[1]; t0=time.time(); R,G,kind,grp,name,cel,wind=J2.load(''); re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; sk={(kind[i],grp[i]):i for i in np.flatnonzero(name=='skintwin')}; bc={(kind[i],grp[i]):i for i in np.flatnonzero(name=='barecol')}
RC=np.concatenate([R[i]-np.median(R[i],0) for i in re]); gC=np.concatenate([G[i]-np.median(G[i]) for i in re]); g0=np.concatenate([G[i] for i in re]); Y=np.concatenate([cel[i] for i in re]); w=np.repeat(grp[re],36); wi=np.repeat(wind[re],36); TB=[(R[i]-np.median(R[i],0),wind[i]) for i in tw.values()]; sd=np.concatenate([RC]+[q[0] for q in TB]).std(0)+1e-6; RC=(RC/sd).astype(np.float32); TB=[(a/sd,b) for a,b in TB]; ARM={}
for nm in ('str','nf','r3','mr7','mr8','HOST3','sunk','U1','U2','US','UM','seam','inkcol'):
    D=[]
    for i in np.flatnonzero(name==nm):
        t=(bc if nm=='inkcol' else tw).get((kind[i],grp[i])); on=cel[i]==1
        if t is not None and on.any(): D.append(((R[i][on]-R[t][on])/sd,(R[i][on]-np.median(R[t],0))/sd,wind[i]))
    ARM[nm]=D
ix=[np.flatnonzero(w==u) for u in np.unique(w)]; ix=[k for k in ix if (Y[k]==1).any() and (Y[k]==2).sum()>=3]; den=sum((Y[k]==1).sum() for k in ix); inn=lambda s:sum(J2.auc(s[k][Y[k]==1],s[k][Y[k]==2]) for k in ix)/den; al=np.concatenate(ix); one=lambda s:J2.auc(s[al][Y[al]==1],s[al][Y[al]==2])/(Y[al]==1).sum(); WI=np.unique(wi); size_={x:(wi==x).sum() for x in WI}; GR=[[] for _ in range(6)]; [GR[int(np.argmin([sum(size_[q] for q in g_) for g_ in GR]))].append(x) for x in sorted(size_,key=lambda x:-size_[x])]
print(f'the net alone: inside windows {inn(gC):.4f}, one threshold raw {one(g0):.4f}, centred {one(gC):.4f}  ({time.time()-t0:.0f}s)',flush=True); I=np.eye(1360); FOLD=[]
for f in GR:
    o=~np.isin(wi,f); B=np.concatenate([RC[o]]+[q[0] for q in TB if q[1] not in f]); B=B-B.mean(0); FOLD.append((f,~o,B.T@B/len(B),B,gC[o].std()))
def marks(nm,f,lim=None,r=None):
    E=[d for d in ARM[nm] if d[2] not in f]
    if lim: E=[E[k] for k in r.permutation(len(E))[:lim]]
    a=np.concatenate([d[0] for d in E]).mean(0); q=np.concatenate([d[1] for d in E]); q=q-q.mean(0); return a,q.T@q/len(q)
def test(label,nms,L=10.,half=True,lim=None,seed=0):
    s=np.zeros(len(gC)); r=np.random.default_rng(seed)
    for f,te,S0,B,sg in FOLD:
        M=[marks(n,f,lim,r) for n in nms]; F0=cho_factor(S0+L*I); m=np.mean([a/np.sqrt(a@cho_solve(F0,a)) for a,_ in M],0); S=.5*(S0+np.mean([b for _,b in M],0)) if half else S0; v=cho_solve(cho_factor(S+L*I),m); s[te]=RC[te]@v/(B@v).std()
    gs=gC/gC.std(); print(f'{label:46s} alone {inn(s):.3f} one thr {one(s):.3f} | added K .25 {inn(gs+.25*s)-inn(gC):+.4f}  .5 {inn(gs+.5*s)-inn(gC):+.4f}  1 {inn(gs+s)-inn(gC):+.4f} | one thr, K .5 on raw answer {one(g0/g0.std()+.5*s)-one(g0):+.4f}  ({time.time()-t0:.0f}s)',flush=True)
if part=='a':
    for n in ('str','mr7','mr8','nf','r3','HOST3','sunk','inkcol','US','seam'): test(n,[n])
    for L in (1.,3.,30.,100.): test(f'str, floor {L:g}',['str'],L); test(f'US, floor {L:g}',['US'],L)
if part=='b':
    for n in (['str','nf'],['str','mr7','mr8'],['str','mr7','mr8','nf'],['str','mr7','mr8','nf','r3','HOST3'],['str','mr7','mr8','nf','r3','HOST3','sunk'],['nf','sunk','mr8'],['mr7','mr8'],['US','UM']): test('+'.join(n),n)
    test('str+mr7+mr8+nf, noise of papyrus only',['str','mr7','mr8','nf'],10.,False); test('US+UM, noise of papyrus only',['US','UM'],10.,False)
def real(label,L,ex=False):
    s=np.zeros(len(gC)); r=np.random.default_rng(3); y=Y.copy()
    if ex:
        for k in ix: q=k[(Y[k]==1)|(Y[k]==2)]; y[q]=r.permutation(Y[q])
    for f,te,S0,B,sg in FOLD:
        o=~te; q=RC[o&(y==1)]; m=q.mean(0)-RC[o&(y==2)].mean(0); q=q-q.mean(0); v=cho_solve(cho_factor(.5*(S0+q.T@q/len(q))+L*I),m); s[te]=RC[te]@v/(B@v).std()
    gs=gC/gC.std(); print(f'{label:46s} alone {inn(s):.3f} one thr {one(s):.3f} | added K .25 {inn(gs+.25*s)-inn(gC):+.4f}  .5 {inn(gs+.5*s)-inn(gC):+.4f}  1 {inn(gs+s)-inn(gC):+.4f} | one thr, K .5, against the centred net {one(gs+.5*s)-one(gC):+.4f}  ({time.time()-t0:.0f}s)',flush=True)
if part=='d':
    M4=['str','mr7','mr8','nf']
    for L in (10.,30.,100.,300.): real(f'REAL INK, floor {L:g}',L); test(f'str+mr7+mr8+nf, floor {L:g}',M4,L); test(f'US+UM, floor {L:g}',['US','UM'],L); test(f'seam, floor {L:g}',['seam'],L)
    real('labels exchanged, floor 30',30.,True)
if part=='c':
    for n in ('str','nf'):
        for k in (18,36,60): [test(f'{n}, {k} places, draw {s}',[n],lim=k,seed=s) for s in (1,2,3)]
        test(f'{n}, all places',[n])
