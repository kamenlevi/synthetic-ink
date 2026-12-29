"""strange.py SCROLL [linear|net] [TAG]: A SCROLL NOBODY HAS LETTERS OF. Its labels are used only by the judge and by the yardstick. Lessons:
  made       calculated ink on ITS OWN papyrus (recipe SPEC_STRANGE.json; big/D2/R5_*), stroke less twin
  place      NOUGHT: two numbers (dip outside the face, grey outside) known from the OTHER scrolls' real ink tilt this scroll's own bare cells; no ink at all
  others     real ink of the other two scrolls, as it is
  and their sums; for the nets: one net a lesson, answers added in spreads of bare cells.
Yardstick: as many real cells (5,414) of this scroll's OTHER pieces. AUC of inked cells over bare cells of the same window; share = (x-.5)/(yardstick-.5), 95 % by windows. DEVELOPMENT: the labels of all three scrolls were opened before."""
import sys,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,d2_free as D2,numnet as NN,pub,rd; from scipy import ndimage as ndi
H=pub.H; A='DISK/Prizes/atra9'; er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]; FR=(2,7)
def cells(nm,tag=None):
    """windows of a scroll: Zu (42 numbers, levelled, not smoothed), Z (smoothed), ok, a ink, b bare, g free.py's numbers, Yu made"""
    D=[]; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')) if nm=='0139' else None; L=[(f'y139{r[5]}',r[6],f'{H}/big/L_a/{j}.npz',r[0]) for j,r in enumerate(W)] if W else [(p,i,f'{H}/big/D2/{p}_{i}.npz',r['seg']) for p in {'0841':['new0841a'],'0009B':['new0009b','new0009b2']}[nm] for i,r in enumerate(json.load(open(f'{A}/{p}/names.json')))]
    for p,i,f,sg in L:
        q=f'{H}/big/FREE/{nm}_{p}_{i}.npz'; y=f'{H}/big/D2/{tag}_{p}_{i}.npz'
        if not (os.path.exists(f) and os.path.exists(q)) or (tag and not os.path.exists(y)): continue
        z=np.load(f); ok=er(z['n'])
        if ok.sum()<200: continue
        I,J=FE.cells(rd.win(f'{A}/{p}/b0.npy',i)); g=np.load(q)['G'].astype(np.float64); d=dict(X=z['X'],ok=ok,a=ok&(I>.6)&(I+J>.9),b=ok&(J>.9)&(I<.02),g=BE.smooth(g-g[ok].mean(0),ok),seg=sg)
        if tag: u=np.load(y); d.update(Y=u['Y'],m=ok&(z['full']>.9)&(u['M']>.3))
        D.append(d)
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']][::3] for d in D]).std(0)+1e-6
    for d in D:
        d['Zu']=BE.level(d['X'],d['ok'],sd); d['Z']=BE.smooth(d['Zu'],d['ok']); d['g']=d['g']/gs; del d['X']
        if tag: d['Yu']=BE.level(d['Y'],d['ok'],sd); d['Q']=BE.smooth(d['Yu'],d['ok']); del d['Y']
    return D
mark=lambda D,k='Z':np.average([d[k][d['a']].mean(0)-d[k][d['b']].mean(0) for d in D if d['a'].sum()>8 and d['b'].sum()>50],axis=0,weights=[d['a'].sum()**.5 for d in D if d['a'].sum()>8 and d['b'].sum()>50])
def pick(r,sel,n,w=None): p=np.argwhere(sel); o=np.zeros(sel.shape,bool); q=None if w is None else w[sel]/w[sel].sum(); (o.__setitem__(tuple(p[r.choice(len(p),min(n,len(p)),replace=False,p=q)].T),True) if len(p) else None); return o
if __name__=='__main__':
    nm=sys.argv[1]; how=sys.argv[2] if len(sys.argv)>2 else 'linear'; tag=sys.argv[3] if len(sys.argv)>3 else 'R5'; t0=time.time(); r=np.random.default_rng(5); D=cells(nm,tag); OT={o:cells(o) for o in ('0139','0841','0009B') if o!=nm}; MK={o:mark(d) for o,d in OT.items()}; TG=np.mean([mark(d,'g') for d in OT.values()],0)[list(FR)]; print(f'PHerc {nm}, {how}: {len(D)} windows; made ink on {sum(d["m"].any() for d in D)}. The two numbers from the others: dip {TG[0]:+.2f}, grey outside {TG[1]:+.2f}  {time.time()-t0:.0f}s',flush=True)
    seg=np.array([d['seg'] for d in D]); F=np.unique(seg); F=[F[k::5] for k in range(5)] if len(F)>5 else [[s] for s in F]; S={}; put=lambda k,i,v:S.setdefault(k,{}).__setitem__(i,v); ou=[d for v in OT.values() for d in v if d['a'].sum()>8 and d['b'].sum()>50]; auc=lambda x,y:((np.searchsorted(y,x,'left')+np.searchsorted(y,x,'right'))/2/len(y)).sum()
    if how=='net':
        no=min(5414,min(sum(d['a'].sum() for d in v) for v in OT.values())); Po,Qo=[],[]
        for v in OT.values():
            v=[d for d in v if d['a'].sum()>8 and d['b'].sum()>50]; x=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in v]); y=np.concatenate([NN.around(d['Zu'],d['ok'],pick(r,d['b'],60)) for d in v]); Po.append(x[r.permutation(len(x))[:no]]); Qo.append(y[r.permutation(len(y))[:2*no]])
        Po,Qo=np.concatenate(Po),np.concatenate(Qo); NO=[NN.teach(Po,Qo,s) for s in (0,1)]; print(f'  the others\' net taught on {len(Po)} real cells  {time.time()-t0:.0f}s',flush=True)
    for k,fo in enumerate(F):
        te=np.isin(seg,fo); tr=[d for d,q in zip(D,te) if not q]; u=[d for d in tr if d['a'].sum()>8 and d['b'].sum()>50]; q=[];n=0
        for j in r.permutation(len(u)):
            q.append(u[j]); n+=u[j]['a'].sum()
            if n>=5414: break
        g=np.concatenate([d['g'][d['ok']][::2] for d in tr])[:,FR]; w=D2.weights(g,TG); lam=np.linalg.lstsq(np.clip(g,-4,4)-0,np.log(w+1e-12)-np.log(w+1e-12).mean(),rcond=None)[0]; wt=lambda d:np.exp(np.clip(d['g'][...,list(FR)],-4,4)@lam)
        if how=='linear':
            Z=np.concatenate([d['Z'][d['ok']][::2] for d in tr]); C=np.cov(Z.T); G=np.linalg.inv(C+.05*np.trace(C)/42*np.eye(42)); made=np.concatenate([(d['Q']-d['Z'])[d['m']] for d in tr]).mean(0); pl=(w[:,None]*Z).mean(0)-Z.mean(0); oth=np.mean(list(MK.values()),0); V={'real':mark(q),'made':made,'place (nought)':pl,'made x.25 + place':.25*made+pl,'made x.5 + place':.5*made+pl,'others':oth,'others + place':oth+pl,'others + made x.25':oth+.25*made,'others + made x.5':oth+.5*made,'others + made x.5 + place':oth+.5*made+pl}
            for i in np.flatnonzero(te):
                d=D[i]
                if d['a'].sum()>=4 and d['b'].sum()>=50: [put(a,i,BE.auc_w(d['Z']@(G@v),d['a'],d['b']).sum()) for a,v in V.items()]
        else:
            Tm=[d for d in tr if d['m'].any()]; ar=NN.around; P=np.concatenate([ar(d['Yu'],d['ok'],pick(r,d['m'],60)*1>0) for d in Tm]); r2=np.random.default_rng(7+k); sel=[pick(r2,d['m'],60) for d in Tm]; P=np.concatenate([ar(d['Yu'],d['ok'],s) for d,s in zip(Tm,sel)]); T=np.concatenate([ar(d['Zu'],d['ok'],s) for d,s in zip(Tm,sel)]); hp=np.concatenate([ar(d['Zu'],d['ok'],pick(r,d['ok'],25,wt(d))) for d in tr]); B=np.concatenate([ar(d['Zu'],d['ok'],pick(r,d['ok'],25)) for d in tr]); sa=[pick(r2,d['a'],10**6) for d in q]; N={'real':NN.teach(np.concatenate([ar(d['Zu'],d['ok'],s) for d,s in zip(q,sa)]),np.concatenate([ar(d['Zu'],d['ok'],pick(r,d['b'],250)) for d in q]),k),'made':NN.teach(P,T,k),'place (nought)':NN.teach(hp,B,k)}
            nx=lambda X:np.mean([NN.say(n_,X) for n_ in NO],0)
            for i in np.flatnonzero(te):
                d=D[i]
                if d['a'].sum()<4 or d['b'].sum()<50: continue
                a5,b5=ar(d['Zu'],d['ok'],d['a']),ar(d['Zu'],d['ok'],pick(r,d['b'],1200)); O={k_:(NN.say(v,a5),NN.say(v,b5)) for k_,v in N.items()}; O['others']=(nx(a5),nx(b5)); z=lambda k_:(O[k_][0]/O[k_][1].std(),O[k_][1]/O[k_][1].std()); add=lambda *t:tuple(sum(c*z(k_)[e] for k_,c in t) for e in (0,1)); O.update({'made + place':add(('made',1),('place (nought)',1)),'others + place':add(('others',1),('place (nought)',.5)),'others + made x.5':add(('others',1),('made',.5)),'others + made':add(('others',1),('made',1)),'others + made + place x.5':add(('others',1),('made',1),('place (nought)',.5))})
                for k_,(x,y) in O.items(): put(k_,i,auc(x,np.sort(y)))
            print('  part',k+1,f'{time.time()-t0:.0f}s',file=sys.stderr,flush=True)
    ix=sorted(S['real']); den=np.array([D[i]['a'].sum() for i in ix],float); J=[r.integers(0,len(ix),len(ix)) for _ in range(1500)]; val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); Q={k:np.array([v[i] for i in ix]) for k,v in S.items()}; ref=Q['real']; print(f'  yardstick, real ink of its other pieces {val(ref):.4f}  ({time.time()-t0:.0f}s)')
    for k,q in Q.items():
        if k!='real': s=[(val(q,j)-.5)/(val(ref,j)-.5) for j in J]; e=[val(q,j)-val(Q['others'],j) for j in J]; print(f'  {k:28s} {val(q):.4f}  {(val(q)-.5)/(val(ref)-.5):.2f} of real [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}]'+(f'; over the others alone {val(q)-val(Q["others"]):+.4f} [{np.percentile(e,2.5):+.4f}, {np.percentile(e,97.5):+.4f}]' if k.startswith('others +') else ''))
    sg=np.array([D[i]['seg'] for i in ix]); big=sorted(np.unique(sg),key=lambda g:-den[sg==g].sum())[:9]; ks=[k for k in ('real','made','others','others + made x.5','others + made','place (nought)') if k in Q]; print('  piece by piece (inked cells; '+', '.join(ks)+'):')
    for g in big: j=np.flatnonzero(sg==g); print(f'    {g:24.24s} {int(den[j].sum()):6d}  '+'  '.join(f'{val(Q[k],j):.3f}' for k in ks))
