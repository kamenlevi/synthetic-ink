"""judge3.py 0139|P4 [e9|fake|soft]: DOES CALCULATED INK HELP THE BEST NET ON A SCROLL IT HAS NEVER SEEN? (the test page). Net: epoch 9 (learned only 0814, 0841, 0009B); strangers: PHerc 0139 (big/CARD/IN.npz) and Paris 4 (IN4.npz).
From pairs 'same papyrus with and without a made stroke' comes a mark m of the 1,360 inner numbers; rule r = x' (S + 10)^-1 m, S = half the spread of bare cells + half the spread inside inked cells (made ink: of the made cells), every number in spreads of a bare cell. SCORE = g + K r, g = the net's own log odds, both in spreads of bare cells of the windows that teach: the net's answer stays whole. Headline K = .25; K = .1, .5 and the rule alone are prints.
Whole windings (Paris 4: surfaces) left out in groups, for real crops and for the places of made strokes. Count: AUC of inked over bare cells of 16 px inside a window, weighted by inked cells, less the net alone; 95 % by windows and by windings (surfaces); and, a print, with ONE threshold for all windows.
Main arm 'calc': 0139: smooth patches (nf), wet papyrus with flat plates (sunk), light film on a loosened surface (mr8), each brought to size 1 and averaged; Paris 4: thick cracked ink on the sheet (thick)."""
import sys,json,os,glob,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge2 as J2; from scipy.linalg import cho_factor,cho_solve
H=J2.H; sc=sys.argv[1]; tag={'soft':''}.get(sys.argv[2],sys.argv[2]) if len(sys.argv)>2 else 'e9'; t0=time.time(); auc=J2.auc; st=J2.st; KS=(.25,.1,.5); rng=np.random.default_rng(0)
if sc=='0139': R,G,kind,grp,name,cel,wind=J2.load(tag); MAIN=('nf','sunk','mr8'); NOU=('seam','US')
else:
    z=np.load(f'{H}/big/CARD/IN4.npz'); q=lambda f:int(f.split('_')[-1][:-4]); O=[np.load(f) for f in sorted(glob.glob(f'{H}/big/CARD/OUT4{tag}_[0-9]*.npz'),key=q)]; R=np.concatenate([o['rows'] for o in O]).astype(np.float32); G=np.concatenate([o['logit'] for o in O]).astype(float); n=len(R); kind,grp,name,cel=(z[k][:n] for k in ('kind','grp','name','cells')); nb=[int(l.split('bare places')[1].split()[0]) for l in open(f'{H}/logs/lists_e9.log') if 'bare places' in l]; ofp=np.repeat(np.arange(len(nb)),nb); wind=np.array([g//1000 if k in ('real','turn') else ofp[g] for k,g in zip(kind,grp)]); MAIN=('thick',); NOU=('rough',)
    a=lambda k:np.mean([auc(G[i][cel[i]==1],G[i][cel[i]==2])/(cel[i]==1).sum() for i in np.flatnonzero(kind==k)]); print(f'layer order, Paris 4, mean AUC a crop: as stored {a("real"):.3f}, turned over {a("turn"):.3f}'); flip=a('turn')>a('real')+.02; print('ORDER USED:','TURNED (made strokes were read as stored: their marks are then of the wrong order, no word)' if flip else 'as stored'); kind=np.where(kind==('turn' if flip else 'real'),'real',np.where(np.isin(kind,('real','turn')),'other',kind))
re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; sk={(kind[i],grp[i]):i for i in np.flatnonzero(name=='skintwin')}; bc={(kind[i],grp[i]):i for i in np.flatnonzero(name=='barecol')}; X=[];g=[];g0=[];Y=[];Ys=[];w=[];wi=[]
for i in re:
    a,b=cel[i]==1,cel[i]==2; k=a|b
    if a.sum()<1 or b.sum()<3: continue
    X.append(R[i][k]-np.median(R[i],0)); g.append(G[i][k]-np.median(G[i])); g0.append(G[i][k]); y=a[k].astype(int); Y.append(y); Ys.append(rng.permutation(y)); w+=[grp[i]]*k.sum(); wi+=[wind[i]]*k.sum()
X,g,g0,Y,Ys=map(np.concatenate,(X,g,g0,Y,Ys)); w,wi=np.array(w),np.array(wi); TB=[(R[i]-np.median(R[i],0),G[i]-np.median(G[i]),wind[i]) for i in tw.values()]; sd=np.sqrt(np.average([X[Y==0].var(0),np.concatenate([q[0] for q in TB]).var(0)],axis=0))+1e-6; X=(X/sd).astype(np.float32); TB=[(a/sd,b,c) for a,b,c in TB]; ARM={}
for nm in dict.fromkeys(name[np.isin(kind,('made','fine','mark'))&~np.isin(name,('twin','skintwin','mbare','barecol'))]):
    D=[]
    for i in np.flatnonzero(name==nm):
        t=(sk if nm=='skin' else bc if nm=='inkcol' else tw).get((kind[i],grp[i])); on=cel[i]==1
        if t is not None and on.any(): D.append(((R[i][on]-R[t][on])/sd,G[i][on]-G[t][on],(R[i][on]-np.median(R[t],0))/sd,G[i][on]-np.median(G[t]),wind[i]))
    if len(D)>=6: ARM[nm]=D
WI=np.unique(wi); ix={u:np.flatnonzero(w==u) for u in np.unique(w)}; UW=np.array([u for u in ix if (Y[ix[u]]==1).any() and (Y[ix[u]]==0).sum()>=3]); den=np.array([(Y[ix[u]]==1).sum() for u in UW],float); uw=np.array([wi[ix[u]][0] for u in UW]); cnt=lambda s:np.array([auc(s[ix[u]][Y[ix[u]]==1],s[ix[u]][Y[ix[u]]==0]) for u in UW]); val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); JW=rng.integers(0,len(UW),(2000,len(UW))); gi={x:np.flatnonzero(uw==x) for x in np.unique(uw)}; kk=list(gi); JG=[np.concatenate([gi[x] for x in rng.choice(kk,len(kk))]) for _ in range(2000)]; own=cnt(g); one=lambda s:auc(s[Y==1],s[Y==0])/(Y==1).sum(); SC={}
size_={x:(wi==x).sum() for x in WI}; GR=[[] for _ in range(min(6 if sc=='0139' else 4,len(WI)))]; [GR[int(np.argmin([sum(size_[q] for q in g_) for g_ in GR]))].append(x) for x in sorted(size_,key=lambda x:-size_[x])]
for f in GR:
    o=~np.isin(wi,f); te=~o; TBf=[q for q in TB if q[2] not in f]; Bx=np.concatenate([X[o&(Y==0)]]+[q[0] for q in TBf]); Bg=np.concatenate([g[o&(Y==0)]]+[q[1] for q in TBf]); b0=st(Bx,Bg); r1=st(X[o&(Y==1)],g[o&(Y==1)]); bz=X[o&(Y==0)].mean(0); s1=st(X[o&(Ys==1)],g[o&(Ys==1)]); M={'REAL INK of other windings':(r1[0]-bz,r1[1]),'labels exchanged':(s1[0]-X[o&(Ys==0)].mean(0),s1[1])}; I=np.eye(X.shape[1])
    for nm,D in ARM.items():
        E=[d for d in D if d[4] not in f]
        if len(E)>=5: M[nm]=(np.concatenate([d[0] for d in E]).mean(0),st(np.concatenate([d[2] for d in E]),np.concatenate([d[3] for d in E]))[1])
    if all(k in M for k in MAIN): F=cho_factor(b0[1]+10*I); n1=[M[k][0]/np.sqrt(M[k][0]@cho_solve(F,M[k][0])) for k in MAIN]; M['CALCULATED INK (main arm)']=(np.mean(n1,0),np.mean([M[k][1] for k in MAIN],0))
    if sc=='0139' and all(k in M for k in ('US','UM')): M['nought: slides that follow nothing (US+UM)']=(M['US'][0]+M['UM'][0],.5*(M['US'][1]+M['UM'][1]))
    for nm,(m,S1) in M.items():
        v=cho_solve(cho_factor(.5*(b0[1]+S1)+10*I),m); r=X@v; sr=(Bx@v).std(); sg=Bg.std(); SC.setdefault((nm,'alone'),np.zeros(len(g)))[te]=r[te]/sr; [SC.setdefault((nm,K),np.zeros(len(g))).__setitem__(te,g[te]/sg+K*r[te]/sr) for K in KS]
lab=lambda nm:nm if nm not in MAIN and nm not in ARM else nm
print(f'PHerc {sc}, net {tag or "softloss"}: {len(R)} windows read; real crops on {len(UW)} windows, {len(WI)} windings or surfaces, {int(den.sum())} inked cells. THE NET ALONE {val(own):.4f} [{np.percentile([val(own,j) for j in JW],2.5):.3f}, {np.percentile([val(own,j) for j in JW],97.5):.3f}]; one threshold {one(g0):.4f}  ({time.time()-t0:.0f}s)\n{"arm":44s} places | the rule alone | GAIN over the net, K = .25 [by windows] [by windings] | K = .1, .5 | one threshold'); res={}; g0s=g0/np.concatenate([g0[Y==0]]).std()
for nm in [k for k in ('REAL INK of other windings','labels exchanged','CALCULATED INK (main arm)','nought: slides that follow nothing (US+UM)') if (k,.25) in SC]+[k for k in ARM if (k,.25) in SC]:
    c=[cnt(SC[nm,K]) for K in KS]; al=cnt(SC[nm,'alone']); a=np.percentile([val(c[0],j)-val(own,j) for j in JW],(2.5,97.5)); b=np.percentile([val(c[0],j)-val(own,j) for j in JG],(2.5,97.5)); d1=one(g0s+.25*SC[nm,'alone'])-one(g0s); res[nm]=(c[0],a,b); print(f'{nm:44s} {len(ARM[nm]) if nm in ARM else "":>5} | {val(al):.3f} | {val(c[0])-val(own):+.4f} [{a[0]:+.4f}, {a[1]:+.4f}] [{b[0]:+.4f}, {b[1]:+.4f}] | {val(c[1])-val(own):+.4f} {val(c[2])-val(own):+.4f} | {d1:+.4f}',flush=True)
if 'CALCULATED INK (main arm)' in res:
    q,a,b=res['CALCULATED INK (main arm)']; rl=res['REAL INK of other windings']; x=res['labels exchanged']; gate=val(rl[0])-val(own)>=.008 and rl[1][0]>0 and x[1][0]<=0; lost=[]
    for n_ in NOU:
        if n_ in res: d=[val(q,j)-val(res[n_][0],j) for j in JW]; e=np.percentile(d,(2.5,97.5)); print(f'calculated ink less {n_}: {val(q)-val(res[n_][0]):+.4f} [{e[0]:+.4f}, {e[1]:+.4f}]'); lost+=[n_] if e[0]<=0 else []
    print('GATE (real ink must be seen to help by .008):','OPEN' if gate else 'LIST_aaf, the count is blind'); print('WORD, calculated ink on this stranger:',('HELPS' if a[0]>0 and b[0]>0 else 'HARMS' if a[1]<0 and b[1]<0 else 'NOT SHOWN')+('' if gate else ' (gate shut: no word)')+(', BUT NOT SHOWN TO BE THE INK (not above '+', '.join(lost)+')' if a[0]>0 and b[0]>0 and lost else ''))
np.savez(f'{H}/out/JUDGE3_{sc}{tag}.npz',den=den,own=own,win=UW,wind=uw,**{f'{a}|{b}':cnt(v) for (a,b),v in SC.items()}); print(f'({time.time()-t0:.0f}s)')
