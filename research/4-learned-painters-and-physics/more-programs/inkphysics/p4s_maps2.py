"""p4s_maps2.py: PHerc PARIS 4 AS THE LIST_b31, after the reviews: the answer of every arm on every cell that may count, written down BEFORE any label of Paris 4 is read (no label file is opened here).
Cells: LAYOUT's stored numbers of the raw scan, tiles of 64 x 64 cells, levelled as on the other scrolls. Only cells of big/P4S/JUDGE.npz (every piece of papyrus once, nothing near shut papyrus) teach or count. Lessons for a surface come from blocks of other surfaces (four folds of two); the four outer rings of cells of a block teach nothing (blocks are cut without a margin: their two outer rings differ from LAYOUT's numbers, further in the largest gap is .055). The scale of the numbers is taken from the scan of all eight surfaces.
Arms, each with the linear rule (l_) and the small net (n_, two starts, answers averaged):
  m15 made ink, recipe of 15:18 (SPEC_STRANGE), THE MAIN ARM | m7 made ink, recipe of 15:44 (SPEC_R7), chosen knowing that Paris 4's ink is thick
  rivals without the right ink: rough (papyrus' own fine pattern 15 % stronger), nophys (m15's film through a plain blur), far (m7's film on the far face), place (two numbers of the face known from the other scrolls, no ink), hand (linear only: D1's hand-written look, less alike in 6-11, brighter in 6-8)
  others = real ink of 0139, 0841, 0009B in equal numbers. -> big/P4S/A_<surface>.npz, G_<fold>.npz"""
import sys,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,d2_free as D2,strange as ST,p4s_maps as PM; H=PM.H; SEGS=PM.SEGS; FOLD=PM.FOLD; FR=PM.FR; MADE=('m15','m7','rough','nophys','far'); HAND=np.zeros(42); HAND[[32,33,38,39]]=-1; HAND[2]=1
if __name__=='__main__':
    t0=time.time(); r=np.random.default_rng(11); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); JU={k:JU[k] for k in JU.files}; D=[]; ring=np.zeros((64,64),bool); ring[4:-4,4:-4]=True; inside=np.zeros((64,64),bool); inside[2:-2,2:-2]=True
    for j in range(64):
        a,b,w=(np.load(f'{H}/big/D2/{t}_P4_{j}.npz') for t in ('R7','ARMS','R7W')); s=str(a['seg']); y,x=a['yx']; ok=PM.er(a['n'])
        if ok.sum()<200: continue
        g=a['G'].astype(np.float64); may=ok&ring&JU[s][y*64:y*64+64,x*64:x*64+64]; f=may&(a['full']>.9); Y={'m15':b['Y_m15'],'m7':a['Y'],'rough':b['Y_rough'],'nophys':b['Y_nophys'],'far':w['Y']}; M={'m15':b['M_m15'],'m7':a['M'],'rough':b['M_rough'],'nophys':b['M_nophys'],'far':w['M']}; D.append(dict(X=a['X'],Y=Y,ok=ok,may=may,m={k:f&(M[k]>.3) for k in Y},g=BE.smooth(g-g[ok].mean(0),ok),seg=s))
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']][::3] for d in D]).std(0)+1e-6
    for d in D: d['Zu']=BE.level(d['X'],d['ok'],sd); d['Z']=BE.smooth(d['Zu'],d['ok']); d['Yu']={k:BE.level(v,d['ok'],sd) for k,v in d['Y'].items()}; d['Q']={k:BE.smooth(v,d['ok']) for k,v in d['Yu'].items()}; d['g']=d['g']/gs; del d['X'],d['Y']
    OT={o:ST.cells(o) for o in ('0139','0841','0009B')}; MK=[ST.mark(d) for d in OT.values()]; TG=np.mean([ST.mark(d,'g') for d in OT.values()],0)[FR]; no=min(5414,min(sum(d['a'].sum() for d in v) for v in OT.values())); Po,Qo=[],[]; print(f'{len(D)} blocks; cells that may teach {sum(int(d["may"].sum()) for d in D)}, made cells',{k:sum(int(d['m'][k].sum()) for d in D) for k in MADE},f'{time.time()-t0:.0f}s',flush=True)
    for v in OT.values(): v=[d for d in v if d['a'].sum()>8 and d['b'].sum()>50]; x=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in v]); y=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],60)) for d in v]); Po.append(x[r.permutation(len(x))[:no]]); Qo.append(y[r.permutation(len(y))[:2*no]])
    Po,Qo=np.concatenate(Po),np.concatenate(Qo); NO=[NN.teach(Po,Qo,s) for s in (0,1)]; del Po,Qo,OT; LES={}
    for f in range(4):
        tr=[d for d in D if FOLD[d['seg']]!=f]; Z=np.concatenate([d['Z'][d['may']][::2] for d in tr]); C=np.cov(Z.T); G=np.linalg.inv(C+.05*np.trace(C)/42*np.eye(42)); np.savez(f'{H}/big/P4S/G_{f}.npz',G=G,sd=sd); g=np.concatenate([d['g'][d['may']][::2] for d in tr])[:,FR]; w=D2.weights(g,TG); lam=np.linalg.lstsq(np.clip(g,-4,4),np.log(w+1e-12)-np.log(w+1e-12).mean(),rcond=None)[0]; wt=lambda d:np.exp(np.clip(d['g'][...,FR],-4,4)@lam); l={'l_hand':G@HAND,'l_place':G@((w[:,None]*Z).mean(0)-Z.mean(0)),'l_others':G@np.mean(MK,0)}; n={'n_others':NO}
        for k in MADE:
            l['l_'+k]=G@np.concatenate([(d['Q'][k]-d['Z'])[d['m'][k]] for d in tr]).mean(0); sel=[ST.pick(np.random.default_rng([77,f,i]),d['m'][k],120) for i,d in enumerate(tr)]; P=np.concatenate([NN.around(d['Yu'][k],d['ok'],s) for d,s in zip(tr,sel)]); T=np.concatenate([NN.around(d['Zu'],d['ok'],s) for d,s in zip(tr,sel)]); n['n_'+k]=[NN.teach(P,T,s) for s in (0,1)]
        hp=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['may'],100,wt(d))) for d in tr if d['may'].any()]); B=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['may'],100)) for d in tr if d['may'].any()]); n['n_place']=[NN.teach(hp,B,s) for s in (0,1)]; LES[f]=(l,n); print(f'fold {f}: {len(tr)} blocks, last lesson {len(P)} made cells  {time.time()-t0:.0f}s',flush=True)
    worst=0.
    for s in SEGS:
        X,n=PM.surface(s); L,N=LES[FOLD[s]]; M={k:np.full(n.shape,np.nan,np.float32) for k in (*L,*N)}; nt=0
        for j in range(64):
            a=np.load(f'{H}/big/D2/R7_P4_{j}.npz')
            if str(a['seg'])==s: y,x=a['yx']; q=np.s_[y*64:y*64+64,x*64:x*64+64]; o=PM.er(a['n'])&PM.er(n[q])&inside; e=float(np.abs(a['X']-X[q])[o].max()) if o.any() else 0.; worst=max(worst,e); assert e<.1,('my numbers differ from LAYOUT\'s',s,j,e)
        for q,ok in PM.tiles(X,n):
            c=ok&JU[s][q]
            if not c.any(): continue
            Zu=BE.level(X[q],ok,sd); Z=BE.smooth(Zu,ok); a=NN.around(Zu,ok,c); nt+=1
            for k,v in L.items(): M[k][q]=np.where(c,Z@v,np.nan)
            for k,v in N.items(): o=np.full(ok.shape,np.nan,np.float32); o[c]=np.mean([NN.say(net,a) for net in v],0); M[k][q]=o
            assert all(np.isfinite(m[q][c]).all() for m in M.values()),'an answer is missing'
        f=f'{H}/big/P4S/A_{s}.npz'; np.savez(f+'.tmp.npz',**M); os.replace(f+'.tmp.npz',f); print(s,'fold',FOLD[s],nt,'tiles',f'{time.time()-t0:.0f}s',flush=True)
    print(f'largest gap between LAYOUT\'s numbers and mine on all 64 blocks {worst:.3f} spreads; DONE')
