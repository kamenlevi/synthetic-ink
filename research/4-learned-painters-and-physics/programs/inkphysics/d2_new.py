"""d2_new.py: DEVELOPMENT on the two strange scrolls of test D2 (their labels were counted once there; this is a second look): what do the PLACE (0139's four shape numbers laid on THIS scroll's own papyrus, no label of it) and a net instead of a linear rule add to calculated ink? Readers: linear rule and the net on the 42 numbers. Lessons: made ink (range 5 to 100, as filed), place alone, made + place, 0139's real look carried over, that + made + place; real ink of the other pieces of the same scroll as the measure. Pieces left out in turn."""
import sys,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,habit as HA,numnet as NN,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; z9=np.load(f'{H}/out/LOOK_a.npz'); real0139=z9['real']; TG=np.array([.25,-.22,.19,-.17]); t0=time.time()
def run(nm,packs):
    D=[]
    for pk in packs:
        N=json.load(open(f'{A_}/{pk}/names.json')); lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
        for i,r in enumerate(N):
            z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
            if ok.sum()<200: continue
            I,J=FE.cells(np.asarray(lab[i])); G=np.load(f'{H}/big/D2/G_{pk}_{i}.npz')['G']; D.append(dict(seg=r['seg'],ok=ok,X=z['X'],Y=np.load(f'{H}/big/D2/R_{pk}_{i}.npz')['Y'],M=z['M_calc'],full=z['full'],a=ok&(I>.6)&(I+J>.9),b=ok&(J>.9)&(I<.02),g=BE.smooth(G-G[ok].mean(0),ok)[...,HA.USE]))
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']] for d in D]).std(0)
    for d in D:
        d['Zu']=BE.level(d['X'],d['ok'],sd); d['Yu']=BE.level(d['Y'],d['ok'],sd); d['Z'],d['Q']=BE.smooth(d['Zu'],d['ok']),BE.smooth(d['Yu'],d['ok']); f=d['full']>.9; d['m']=d['ok']&f&(d['M']>.3*np.median(d['M'][f])) if f.any() else np.zeros((64,64),bool)
    seg=np.array([d['seg'] for d in D]); U=[d for d in D if d['a'].sum()>8 and d['b'].sum()>50]; print(f'\n{nm}: {len(D)} windows; shape of real ink\'s places here (label, for the eye only):',np.average([(d['g'][d['a']].mean(0)-d['g'][d['b']].mean(0))/gs for d in U],axis=0,weights=[d['a'].sum()**.5 for d in U]).round(2).tolist(),flush=True); S={}; r=np.random.default_rng(5); F=np.unique(seg); F=[F[k::5] for k in range(5)] if len(F)>5 else [[s] for s in F]
    for k,fo in enumerate(F):
        te=np.isin(seg,fo); tr=[d for d,q in zip(D,te) if not q]; u=[d for d in tr if d['a'].sum()>8 and d['b'].sum()>50]; Zc=np.concatenate([d['Z'][d['ok']][::3] for d in tr]); C=np.cov(Zc.T); A=C+.05*np.trace(C)/42*np.eye(42); gb=np.concatenate([d['g'][d['ok']][::3] for d in tr])/gs; w,l=HA.weights(gb-gb.mean(0),TG); dh=(w[:,None]*Zc).mean(0)-Zc.mean(0); made=np.concatenate([(d['Q']-d['Z'])[d['m']] for d in tr]).mean(0); n=0;q=[]
        for j in r.permutation(len(u)):
            q.append(u[j]); n+=u[j]['a'].sum()
            if n>=5414: break
        W={'real, as many':BE.fit(np.concatenate([d['Z'][d['a']] for d in q]),np.concatenate([d['Z'][d['b']] for d in q])),'real, all':BE.fit(np.concatenate([d['Z'][d['a']] for d in u]),np.concatenate([d['Z'][d['b']][::3] for d in u]))}; W.update({k_:np.linalg.solve(A,v) for k_,v in {'made':made,'place':dh,'made + place':made+dh,'half made + place':.5*made+dh,"0139's real look":real0139,"0139's look + made + place":real0139+.5*made+.5*dh}.items()})
        ar=lambda d,sel,which='Zu':NN.around(d[which],d['ok'],sel); lw=lambda d:np.exp(np.clip(d['g']/gs,-4,4)@l); pick=lambda d,sel,n_,wt=None:(lambda p:(lambda c:(lambda m_:(m_.__setitem__(tuple(c.T),True),m_)[1])(np.zeros((64,64),bool)))(p[r.choice(len(p),min(n_,len(p)),replace=False,p=None if wt is None else wt[sel]/wt[sel].sum())]) if len(p) else np.zeros((64,64),bool))(np.argwhere(sel)); Tm=[d for d in tr if d['m'].any()]; P=np.concatenate([ar(d,d['m'],'Yu') for d in Tm]); T=np.concatenate([ar(d,d['m']) for d in Tm]); wm=np.concatenate([lw(d)[d['m']] for d in Tm]); B=np.concatenate([ar(d,pick(d,d['ok'],40)) for d in tr]); hp=np.concatenate([ar(d,pick(d,d['ok'],25,lw(d))) for d in tr]); i_=r.choice(len(P),len(P),p=wm/wm.sum()); N={'net: real, as many':[NN.teach(np.concatenate([ar(d,d['a']) for d in q]),np.concatenate([ar(d,pick(d,d['b'],250)) for d in q]),s) for s in (0,1)],'net: made, twins':[NN.teach(P,T,s) for s in (0,1)],'net: made in the right places':[NN.teach(P[i_],B,s) for s in (0,1)],'net: place alone':[NN.teach(hp,B,s) for s in (0,1)]}
        for i in np.flatnonzero(te):
            d=D[i]
            if d['a'].sum()<4 or d['b'].sum()<50: continue
            for k_,v in W.items(): S.setdefault(k_,{})[i]=BE.auc_w(d['Z']@v,d['a'],d['b']).sum()
            a5,b5=ar(d,d['a']),ar(d,d['b'])
            for k_,v in N.items():
                o=[]; [o.append((lambda x,y:((np.searchsorted(y,x,'left')+np.searchsorted(y,x,'right'))/2/len(y)).sum())(NN.say(n_,a5),np.sort(NN.say(n_,b5)))) for n_ in v]; S.setdefault(k_,{})[i]=np.mean(o)
        print('  part',k+1,f'{time.time()-t0:.0f}s',file=sys.stderr,flush=True)
    ix=sorted(S['made']); den=np.array([D[i]['a'].sum() for i in ix],float); J=[r.integers(0,len(ix),len(ix)) for _ in range(2000)]; V={k:np.array([v[i] for i in ix]) for k,v in S.items()}; val=lambda q,j=slice(None):q[j].sum()/den[j].sum()
    for k,q in V.items(): ref=V['net: real, as many' if k.startswith('net') else 'real, as many']; s=[(val(q,j)-.5)/(val(ref,j)-.5) for j in J]; print(f'  {k:32s} {val(q):.4f}  {(val(q)-.5)/(val(ref)-.5):.2f} of real [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}]',flush=True)
for a in (('PHerc 0841',['new0841a']),('PHerc 0009B',['new0009b','new0009b2'])):
    if len(sys.argv)<2 or sys.argv[1] in a[0]: run(*a)
