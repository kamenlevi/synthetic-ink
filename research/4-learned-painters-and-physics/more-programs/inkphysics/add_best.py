"""add_best.py TAG: DOES A SMALL NET THAT HAS SEEN ONLY CALCULATED INK HELP THE BEST NET? PHerc 0139, open windows, windings the First Letters winner's net never learned. Its answers are lab faint's stored ones (crops of 128 px, inner 96 judged; read only). Small nets on the 42 numbers (5 x 5 cells), taught as in strange.py on pieces OTHER than the judged one: made (recipe SPEC_<TAG>), place (nought), others (real ink of 0841 and 0009B), real (0139's own other pieces: what the same reader brings with letters of this scroll). Each map is put to spread 1 over the open cells of its window (no label) and added to the winner's log odds (spread 1 over ALL blocks) with weights .1 .25 .5. Blocks of 8 px: inked if over .9 of their px are, bare if none is; every inked block against every bare block of the same window (AUC); 95 % by windows. DEVELOPMENT: labels opened before."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,strange as ST,d2_free as D2,rd; from scipy import ndimage as ndi
H=ST.H; tag=sys.argv[1]; t0=time.time(); r=np.random.default_rng(31); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; F_='DISK/Prizes/faint/'; FR=list(ST.FR); C={}; E9={}
if len(sys.argv)>2 and sys.argv[2]=='e9':          # epoch 9's own answers on the same crops (card_e9.py, list 3)
    import glob; src=np.load(f'{H}/big/CARD/IN3.npz')['src']; p9=np.concatenate([np.load(f)['p'] for f in sorted(glob.glob(f'{H}/big/CARD/OUT3e9_[0-9]*.npz'),key=lambda f:int(f.split('_')[-1][:-4]))]).astype(np.float32); assert len(p9)==len(src),(len(p9),len(src)); [E9.setdefault(('r1_m','r3_y139b_m','r3_y139c_m')[a],{}).__setitem__(int(i),q) for (a,i),q in zip(src,p9)]
L=[(j,r_) for j,r_ in enumerate(W) if os.path.exists(f'{H}/big/L_a/{j}.npz') and os.path.exists(f'{H}/big/FREE/0139_y139{r_[5]}_{r_[6]}.npz') and os.path.exists(f'{H}/big/D2/{tag}_y139{r_[5]}_{r_[6]}.npz')]; L=[(j,q) for j,q in L if ST.er(np.load(f'{H}/big/L_a/{j}.npz')['n']).sum()>=200]; D=ST.cells('0139',tag); assert len(D)==len(L) and all(d['seg']==q[0] for d,(j,q) in zip(D,L)); key={(q[5],q[6]):i for i,(j,q) in enumerate(L)}; ck=0
for a,m in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    z=np.load(F_+m+'.npz'); w,y,x,M,pk=z['w'],z['y'],z['x'],z['m'],str(z['pack'])[-1]; P=np.load(F_+a+'.npz')['p']; P=P[:322] if m=='r3_y139b_m' else P[322:] if m=='r3_y139c_m' else P; P=E9[m] if E9 else P; V=np.load(F_+(m[:-2])+'.npz')['v']
    for i in range(len(w)):
        k=key.get((pk,int(w[i])))
        if k is None or BE.wind(L[k][1][0]) in LEARNED: continue
        if ck<6: v=rd.win(f'{D2.A}/y139{pk}/v.npy',int(w[i])); v=v[:16,y[i]:y[i]+128,x[i]:x[i]+128]; assert ((v==V[i])|(V[i]==0)).all() and (V[i]>0).mean()>.5,'crop not where I think'; ck+=1          # lab faint blacked out columns with missing data
        C.setdefault(k,[]).append((int(y[i])+16,int(x[i])+16,M[i],np.log(np.clip(P[i],1e-5,1-1e-5)/(1-np.clip(P[i],1e-5,1-1e-5)))))
    del V
print(f'{sum(map(len,C.values()))} crops on {len(C)} windows, windings {sorted({BE.wind(L[k][1][0]) for k in C})}; {ck} crops checked bit for bit against the pack  {time.time()-t0:.0f}s',flush=True)
OT={o:ST.cells(o) for o in ('0841','0009B')}; TG=np.mean([ST.mark(d,'g') for d in OT.values()],0)[FR]; Po,Qo=[],[]
for v in OT.values(): v=[d for d in v if d['a'].sum()>8 and d['b'].sum()>50]; p=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in v]); q=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],60)) for d in v]); Po.append(p[r.permutation(len(p))[:5414]]); Qo.append(q[r.permutation(len(q))[:10828]])
NO=[NN.teach(np.concatenate(Po),np.concatenate(Qo),s) for s in (0,1)]; del OT,Po,Qo; seg=np.array([d['seg'] for d in D]); F=np.unique(seg[sorted(C)]); F=[F[k::4] for k in range(4)]; MAP={}
for f,fo in enumerate(F):
    te=np.isin(seg,fo); tr=[d for d,q in zip(D,te) if not q]; u=[d for d in tr if d['a'].sum()>8 and d['b'].sum()>50]; q=[];n=0
    for j in r.permutation(len(u)):
        q.append(u[j]); n+=u[j]['a'].sum()
        if n>=5414: break
    g=np.concatenate([d['g'][d['ok']][::2] for d in tr])[:,FR]; w=D2.weights(g,TG); lam=np.linalg.lstsq(np.clip(g,-4,4),np.log(w+1e-12)-np.log(w+1e-12).mean(),rcond=None)[0]; wt=lambda d:np.exp(np.clip(d['g'][...,FR],-4,4)@lam); ar=NN.around; Tm=[d for d in tr if d['m'].any()]; sel=[ST.pick(r,d['m'],60) for d in Tm]; P=np.concatenate([ar(d['Yu'],d['ok'],s) for d,s in zip(Tm,sel)]); T=np.concatenate([ar(d['Zu'],d['ok'],s) for d,s in zip(Tm,sel)]); hp=np.concatenate([ar(d['Zu'],d['ok'],ST.pick(r,d['ok'],25,wt(d))) for d in tr]); B=np.concatenate([ar(d['Zu'],d['ok'],ST.pick(r,d['ok'],25)) for d in tr]); N=dict(made=[NN.teach(P,T,s) for s in (0,1)],place=[NN.teach(hp,B,s) for s in (0,1)],real=[NN.teach(np.concatenate([ar(d['Zu'],d['ok'],d['a']) for d in q]),np.concatenate([ar(d['Zu'],d['ok'],ST.pick(r,d['b'],250)) for d in q]),s) for s in (0,1)],others=NO)
    for k in sorted(C):
        if not te[k]: continue
        d=D[k]; a=ar(d['Zu'],d['ok'],d['ok']); o={}
        for nm,v in N.items(): z=np.full(d['ok'].shape,0.,np.float32); s=np.mean([NN.say(n_,a) for n_ in v],0); z[d['ok']]=(s-np.median(s))/s.std(); o[nm]=z
        o['others + made']=(o['others']+o['made'])/1.6; o['chance (made, turned by 180 degrees)']=o['made'][::-1,::-1].copy(); MAP[k]=o
    print(f'fold {f}: {time.time()-t0:.0f}s',flush=True)
R=[]
for k in sorted(C):
    for y,x,m,lo in C[k]:
        b=lambda a:a.reshape(12,8,12,8).mean((1,3)); ink=b(((m==1)|(m==2))*1.)>.9; bare=b((m==0)*1.)>.999; yy,xx=(y+np.arange(96)-7.5)/16,(x+np.arange(96)-7.5)/16; g=np.meshgrid(yy,xx,indexing='ij'); R.append((k,ink.ravel(),bare.ravel(),b(lo).ravel(),{n:b(ndi.map_coordinates(v,g,order=1,mode='nearest')).ravel() for n,v in MAP[k].items()}))
sd=np.concatenate([l for _,_,_,l,_ in R]).std(); U=sorted({q[0] for q in R}); G={u:[q for q in R if q[0]==u] for u in U}
def count(f):
    o=[]
    for u in U: s=np.concatenate([f(q) for q in G[u]]); a=np.concatenate([q[1] for q in G[u]]); b=np.concatenate([q[2] for q in G[u]]); o.append((BE.auc_w(s,a,b).sum(),a.sum()) if a.sum()>=4 and b.sum()>=10 else (0.,0))
    return np.array(o,float)
base=count(lambda q:q[3]/sd); use=base[:,1]>0; J=[r.choice(np.flatnonzero(use),use.sum()) for _ in range(2000)]; val=lambda c,j=slice(None):c[j,0].sum()/c[j,1].sum(); print(f'\nTHE BEST NET ALONE {val(base):.4f} [{np.percentile([val(base,j) for j in J],2.5):.3f}, {np.percentile([val(base,j) for j in J],97.5):.3f}] on {use.sum()} windows, {int(base[:,1].sum())} inked blocks')
for n in ('real','made','others','others + made','place','chance (made, turned by 180 degrees)'):
    c=count(lambda q:q[4][n]); t=f'  {n:38s} alone {val(c):.4f}'
    for a in (.1,.25,.5): e=count(lambda q:q[3]/sd+a*q[4][n]); d=[val(e,j)-val(base,j) for j in J]; t+=f' | added x{a}: {val(e)-val(base):+.4f} [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]'
    print(t,flush=True)
print(f'{time.time()-t0:.0f}s')
