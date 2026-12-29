"""p4s_maps.py TAG: PHerc PARIS 4 AS THE LIST_b31: the answer of every arm on every cell of the eight surfaces, written down BEFORE any label of Paris 4 is read (no label file is opened here; what is known of ink comes from 0139, 0841, 0009B).
Cells: LAYOUT's stored numbers of the raw scan (F_<surface>.npz, its shut band out with 160 px round it), cut into tiles of 64 x 64 cells, levelled as on the other scrolls. Lessons for a surface come from blocks of OTHER surfaces only (four folds of two).
Arms, each with the linear rule (l_) and the small net on 5 x 5 cells (n_): made = made ink, stroke less twin, recipe SPEC_<TAG>.json; place = NOUGHT: two numbers of the face known from the other scrolls, no ink; others = real ink of 0139, 0841, 0009B in equal numbers. -> big/P4S/<TAG>_<surface>.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,d2_free as D2,strange as ST,pub; import chan; from scipy import ndimage as ndi
H=pub.H; SEGS=['PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE']; FOLD={s:i%4 for i,s in enumerate(sorted(SEGS,key=lambda s:{'PLACE':0,'PLACE':1,'PLACE':2,'PLACE':3,'PLACE':4,'PLACE':5,'PLACE':6,'PLACE':7}[s]))}; er=ST.er; FR=list(ST.FR)
def surface(s):
    """X [ny, nx, 42], n: LAYOUT's numbers, its own way of leaving the shut band out; read in bands to keep memory low"""
    z=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz'); F=z['F']; n=z['n'].copy()
    for w,(q,y0,x0) in json.load(open('LABS/layout/LIST_5c5.json'))['shut'].items():
        if q==s: n[max(0,(y0-160)//16):(y0+1024+160)//16,max(0,(x0-160)//16):(x0+1024+160)//16]=0
    X=np.zeros(F.shape[:2]+(42,),np.float32)
    for a in range(0,len(F),64): f=F[a:a+64].astype(np.float32)*(n[a:a+64]>0)[...,None]; X[a:a+64]=chan.grouped(chan.full(f))[0][...,:42]
    return X,n
def tiles(X,n):
    for y in range(0,X.shape[0]-63,64):
        for x in range(0,X.shape[1]-63,64):
            q=np.s_[y:y+64,x:x+64]; ok=er(n[q])
            if ok.sum()>=200: yield q,ok
def blocks(tag):
    D=[]; j=0
    while os.path.exists(f'{H}/big/D2/{tag}_P4_{j}.npz'):
        z=np.load(f'{H}/big/D2/{tag}_P4_{j}.npz'); ok=er(z['n']); g=z['G'].astype(np.float64); D.append(dict(X=z['X'],Y=z['Y'],ok=ok,m=ok&(z['full']>.9)&(z['M']>.3),g=BE.smooth(g-g[ok].mean(0),ok),seg=str(z['seg']),yx=z['yx'])) if ok.sum()>=200 else None; j+=1
    return D,j
if __name__=='__main__':
    tag=sys.argv[1]; t0=time.time(); r=np.random.default_rng(11); D,j=blocks(tag); sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']][::3] for d in D]).std(0)+1e-6
    for d in D: d['Zu'],d['Yu']=BE.level(d['X'],d['ok'],sd),BE.level(d['Y'],d['ok'],sd); d['Z'],d['Q']=BE.smooth(d['Zu'],d['ok']),BE.smooth(d['Yu'],d['ok']); d['g']=d['g']/gs; del d['X'],d['Y']
    OT={o:ST.cells(o) for o in ('0139','0841','0009B')}; MK=[ST.mark(d) for d in OT.values()]; TG=np.mean([ST.mark(d,'g') for d in OT.values()],0)[FR]; print(f'{j} blocks, {len(D)} used; two numbers of the others: dip {TG[0]:+.2f}, grey outside {TG[1]:+.2f}  {time.time()-t0:.0f}s',flush=True); no=min(5414,min(sum(d['a'].sum() for d in v) for v in OT.values())); Po,Qo=[],[]
    for v in OT.values(): v=[d for d in v if d['a'].sum()>8 and d['b'].sum()>50]; x=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in v]); y=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],60)) for d in v]); Po.append(x[r.permutation(len(x))[:no]]); Qo.append(y[r.permutation(len(y))[:2*no]])
    Po,Qo=np.concatenate(Po),np.concatenate(Qo); NO=[NN.teach(Po,Qo,s) for s in (0,1)]; del Po,Qo,OT; print(f'others taught  {time.time()-t0:.0f}s',flush=True); LES={}
    for f in range(4):
        tr=[d for d in D if FOLD[d['seg']]!=f]; Z=np.concatenate([d['Z'][d['ok']][::2] for d in tr]); C=np.cov(Z.T); G=np.linalg.inv(C+.05*np.trace(C)/42*np.eye(42)); g=np.concatenate([d['g'][d['ok']][::2] for d in tr])[:,FR]; w=D2.weights(g,TG); lam=np.linalg.lstsq(np.clip(g,-4,4),np.log(w+1e-12)-np.log(w+1e-12).mean(),rcond=None)[0]; wt=lambda d:np.exp(np.clip(d['g'][...,FR],-4,4)@lam); np.savez(f'{H}/big/P4S/{tag}_G{f}.npz',G=G,sd=sd); made=np.concatenate([(d['Q']-d['Z'])[d['m']] for d in tr]).mean(0); pl=(w[:,None]*Z).mean(0)-Z.mean(0)
        sel=[ST.pick(r,d['m'],120) for d in tr]; P=np.concatenate([NN.around(d['Yu'],d['ok'],s) for d,s in zip(tr,sel)]); T=np.concatenate([NN.around(d['Zu'],d['ok'],s) for d,s in zip(tr,sel)]); hp=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['ok'],100,wt(d))) for d in tr]); B=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['ok'],100)) for d in tr]); LES[f]=(dict(l_made=G@made,l_place=G@pl,l_others=G@np.mean(MK,0)),dict(n_made=[NN.teach(P,T,s) for s in (0,1)],n_place=[NN.teach(hp,B,s) for s in (0,1)],n_others=NO)); print(f'fold {f}: {len(tr)} blocks, {len(P)} made cells  {time.time()-t0:.0f}s',flush=True)
    for s in SEGS:
        X,n=surface(s); M={k:np.full(n.shape,np.nan,np.float32) for f in LES[0] for k in f}; L,N=LES[FOLD[s]]; nt=0
        chk=[float(np.abs(np.load(f'{H}/big/D2/{tag}_P4_{i}.npz')['X']-X[y*64:y*64+64,x*64:x*64+64])[8:-8,8:-8].max()) for i,(q,y,x) in enumerate((str(np.load(f'{H}/big/D2/{tag}_P4_{i}.npz')['seg']),*np.load(f'{H}/big/D2/{tag}_P4_{i}.npz')['yx']) for i in range(j)) if q==s][:2]
        for q,ok in tiles(X,n):
            Zu=BE.level(X[q],ok,sd); Z=BE.smooth(Zu,ok); a=NN.around(Zu,ok,ok); nt+=1
            for k,v in L.items(): M[k][q]=np.where(ok,Z@v,np.nan)
            for k,v in N.items(): o=np.full(ok.shape,np.nan,np.float32); o[ok]=np.mean([NN.say(net,a) for net in v],0); M[k][q]=o
        f=f'{H}/big/P4S/{tag}_{s}.npz'; np.savez(f+'.tmp.npz',**M); os.replace(f+'.tmp.npz',f); print(s,'fold',FOLD[s],nt,'tiles; LAYOUT\'s numbers against mine on lesson blocks, largest gap',chk,f'{time.time()-t0:.0f}s',flush=True)
