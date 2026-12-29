"""maps_NNb.py: THE NN LIST_aaf WINDOWS OF PHerc 0139 (and D1b's 150 opened ones as the rehearsal): the answer of every arm on every cell, written down BEFORE any label of the NN is read (no label file of the pack new139up is opened here). Everything is taught on the OPEN half (other windings than the NN).
Readers: linear rule (l_), small net (n_, two starts, answers averaged). Arms: made = the stranger's final ink (SPEC_R7) | loose = the same film on a surface loosened as measured under real ink of 0139 | rivals: rough, nophys, place, hand (linear) | others = real ink of 0841 and 0009B | yardsticks from 0139's own real ink of the open half: 5,414 cells drawn evenly, 20 lots (linear), 6 lots of two starts (net); all cells (two starts). -> big/UNN/MAPS_<set>.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,d2_free as D2,strange as ST,feats as FE,rd; H=ST.H; FR=list(ST.FR); HAND=np.zeros(42); HAND[[32,33,38,39]]=-1; HAND[2]=1
if __name__=='__main__':
    t0=time.time(); r=np.random.default_rng(NN); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=[]
    for j,w in enumerate(W):
        p=f'y139{w[5]}'; f,q,y,v=(f'{H}/big/L_a/{j}.npz',f'{H}/big/FREE/0139_{p}_{w[6]}.npz',f'{H}/big/D2/R7_{p}_{w[6]}.npz',f'{H}/big/D2/RV_{p}_{w[6]}.npz')
        if not all(map(os.path.exists,(f,q,y))): continue
        z=np.load(f); ok=ST.er(z['n'])
        if ok.sum()<200: continue
        I,J=FE.cells(rd.win(f'{D2.A}/{p}/b0.npy',w[6])); g=np.load(q)['G'].astype(np.float64); u=np.load(y); full=z['full']>.9; Y={'made':u['Y']}; M={'made':u['M']}; e=np.load(v) if os.path.exists(v) else None
        if e is not None: Y.update({k:e['Y_'+k] for k in ('rough','nophys','loose')}); M.update({k:e['M_'+k] for k in ('rough','nophys','loose')})
        D.append(dict(X=z['X'],Y=Y,ok=ok,a=ok&(I>.6)&(I+J>.9),b=ok&(J>.9)&(I<.02),m={k:ok&full&(M[k]>.3) for k in Y},g=BE.smooth(g-g[ok].mean(0),ok)))
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']][::3] for d in D]).std(0)+1e-6
    for d in D: d['Zu']=BE.level(d['X'],d['ok'],sd).astype(np.float32); d['Z']=BE.smooth(d['Zu'],d['ok']); d['Yu']={k:BE.level(v,d['ok'],sd).astype(np.float32) for k,v in d['Y'].items() if d['m'][k].any()}; d['g']=d['g']/gs; del d['X'],d['Y']
    print(f'{len(D)} open windows, made cells',{k:sum(int(d['m'][k].sum()) for d in D if k in d['m']) for k in ('made','rough','nophys','loose')},f'{time.time()-t0:.0f}s',flush=True); OT={o:ST.cells(o) for o in ('0841','0009B')}; TG=np.mean([ST.mark(d,'g') for d in OT.values()],0)[FR]; MK=[ST.mark(d) for d in OT.values()]; Po,Qo=[],[]
    for v in OT.values(): v=[d for d in v if d['a'].sum()>8 and d['b'].sum()>50]; x=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in v]); y=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],60)) for d in v]); Po.append(x[r.permutation(len(x))[:5414]]); Qo.append(y[r.permutation(len(y))[:10828]])
    Z=np.concatenate([d['Z'][d['ok']][::2] for d in D]); C=np.cov(Z.T); G=np.linalg.inv(C+.05*np.trace(C)/42*np.eye(42)); g=np.concatenate([d['g'][d['ok']][::2] for d in D])[:,FR]; w=D2.weights(g,TG); lam=np.linalg.lstsq(np.clip(g,-4,4),np.log(w+1e-12)-np.log(w+1e-12).mean(),rcond=None)[0]; wt=lambda d:np.exp(np.clip(d['g'][...,FR],-4,4)@lam); L={'l_hand':G@HAND,'l_place':G@((w[:,None]*Z).mean(0)-Z.mean(0)),'l_others':G@np.mean(MK,0)}; N={'n_others':[NN.teach(np.concatenate(Po),np.concatenate(Qo),s) for s in (0,1)]}; del OT,Po,Qo,Z
    for k in ('made','loose','rough','nophys'):
        T=[d for d in D if k in d['Yu']]; L['l_'+k]=G@np.concatenate([(BE.smooth(d['Yu'][k],d['ok'])-d['Z'])[d['m'][k]] for d in T]).mean(0); sel=[ST.pick(np.random.default_rng([NN,i]),d['m'][k],60) for i,d in enumerate(T)]; P=np.concatenate([NN.around(d['Yu'][k],d['ok'],s) for d,s in zip(T,sel)]); Q=np.concatenate([NN.around(d['Zu'],d['ok'],s) for d,s in zip(T,sel)]); N['n_'+k]=[NN.teach(P,Q,s) for s in (0,1)]
    hp=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['ok'],25,wt(d))) for d in D]); B=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['ok'],25)) for d in D]); N['n_place']=[NN.teach(hp,B,s) for s in (0,1)]; print(f'lessons without 0139\'s letters taught  {time.time()-t0:.0f}s',flush=True)
    U=[d for d in D if d['a'].sum()>=4 and d['b'].sum()>=50]; za=np.concatenate([d['Z'][d['a']]-d['Z'][d['b']].mean(0) for d in U]); PA=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in U]); PB=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],250)) for d in U]); L['l_real, all cells']=G@za.mean(0); N['n_real, all cells']=[NN.teach(PA[(e:=np.random.default_rng([8,99])).permutation(len(PA))[:30000]],PB[e.permutation(len(PB))[:60000]],s) for s in (0,1)]
    for l in range(20): L[f'l_real lot {l}']=G@za[r.permutation(len(za))[:5414]].mean(0)
    for l in range(6): e=np.random.default_rng([8,l]); N[f'n_real lot {l}']=[NN.teach(PA[e.permutation(len(PA))[:5414]],PB[e.permutation(len(PB))[:10828]],10*l+s) for s in (0,1)]
    print(f'yardsticks taught on {len(PA)} cells of the open half  {time.time()-t0:.0f}s',flush=True); del PA,PB
    for st,F in (('up',[f'{H}/big/U/{j}.npz' for j in range(150)]),('sNN',[f'{H}/big/UNN/{j}.npz' for j in range(NN)])):
        M={k:np.full((len(F),64,64),np.nan,np.float32) for k in (*L,*N)}; OK=np.zeros((len(F),64,64),bool)
        for i,f in enumerate(F):
            z=np.load(f); ok=ST.er(z['n'])
            if ok.sum()<200: continue
            OK[i]=ok; Zu=BE.level(z['X'],ok,sd); Zs=BE.smooth(Zu,ok); a=NN.around(Zu,ok,ok)
            for k,v in L.items(): M[k][i]=np.where(ok,Zs@v,np.nan)
            for k,v in N.items(): M[k][i][ok]=np.mean([NN.say(n_,a) for n_ in v],0)
        assert all((np.isfinite(m)==OK).all() for m in M.values()); f=f'{H}/big/UNN/MAPS_{st}.npz'; np.savez(f+'.tmp.npz',ok=OK,**{k.replace(' ','_').replace(',',''):v for k,v in M.items()}); os.replace(f+'.tmp.npz',f); print(st,int(OK.any((1,2)).sum()),'windows written',f'{time.time()-t0:.0f}s',flush=True)
