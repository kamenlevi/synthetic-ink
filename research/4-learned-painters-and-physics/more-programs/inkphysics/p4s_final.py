"""p4s_final.py TAG mock|final: THE COUNT ON PHerc PARIS 4 (the test page). All answers were written down and hashed before (p4s_maps.py); only here are the public ink labels of the eight surfaces opened, once ('final'). 'mock' runs the same program on invented labels (cells where a smooth random field is high), to prove it runs from end to end.
Inked cell: over .6 of it inked and over .9 supervised; bare: over .9 supervised, under .02 inked. Within each tile (64 x 64 cells) every inked cell is held against every bare cell (AUC); tiles with at least 4 inked and 50 bare cells, weighted by inked cells.
Yardstick: the same reader taught by 5,414 real inked cells of the OTHER surfaces (four folds of two), two starts for the net as for every arm."""
import sys,os,json,time,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,p4s_maps as PM,strange as ST; from scipy import ndimage as ndi
H=PM.H; tag,mode=sys.argv[1],sys.argv[2]; assert mode in ('mock','final'); WORD=f'{H}/out/P4_WORD.txt'; t0=time.time(); r=np.random.default_rng(21); md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest(); need=[f'{H}/big/P4S/{tag}_{s}.npz' for s in PM.SEGS]+[f'{H}/big/P4S/{tag}_G{f}.npz' for f in range(4)]+[f'{H}/code/{c}.py' for c in ('p4s_final','p4s_maps','p4s_lesson','strange','numnet','bench','d2_free','ink','face2','feats','kernel')]+[f'{H}/FILED_P4.md',f'{H}/out/SPEC_{tag}.json']
if mode=='final':
    assert not (os.path.exists(WORD) and os.path.getsize(WORD)),'this count has been made'; M=dict(l.split()[::-1] for l in open(f'{H}/FILED_P4.md5') if l.strip()); bad=[f for f in need if M.get(f)!=md(f)]; assert not bad,('not as filed',bad); import lab4; LAB=lab4.labels
else:
    def LAB(s,ny,nx): q=np.random.default_rng(int(s[-6:])); f=ndi.gaussian_filter(q.standard_normal((ny,nx)),1.6); f/=f.std(); z=np.nan_to_num(np.load(f'{H}/big/P4S/{tag}_{s}.npz')['l_others']); z=z/z.std(); return ((f+.25*z)>1.3)*1.,np.ones((ny,nx))
D=[]
for s in PM.SEGS:
    X,n=PM.surface(s); I,S=LAB(s,*n.shape); sd=np.load(f'{H}/big/P4S/{tag}_G{PM.FOLD[s]}.npz')['sd']; m=np.load(f'{H}/big/P4S/{tag}_{s}.npz'); m={k:m[k] for k in m.files}
    for q,ok in PM.tiles(X,n):
        a,b=ok&(I[q]>.6)&(S[q]>.9),ok&(S[q]>.9)&(I[q]<.02)
        if a.sum()>=4 and b.sum()>=50: Zu=BE.level(X[q],ok,sd); D.append(dict(seg=s,fold=PM.FOLD[s],ok=ok,a=a,b=b,Zu=Zu,Z=BE.smooth(Zu,ok),M={k:v[q] for k,v in m.items()}))
    del X
seg=np.array([d['seg'] for d in D]); den=np.array([d['a'].sum() for d in D],float); lines=[f'PHerc Paris 4 as a scroll nobody has letters of ({mode}); {len(D)} tiles on {len(set(seg))} surfaces, {int(den.sum())} inked cells, {sum(int(d["b"].sum()) for d in D)} bare']; auc=lambda x,y:((np.searchsorted(y,x,'left')+np.searchsorted(y,x,'right'))/2/len(y)).sum(); Q={}; put=lambda k,i,v:Q.setdefault(k,np.zeros(len(D))).__setitem__(i,v)
for f in range(4):
    tr=[d for d in D if d['fold']!=f and d['a'].sum()>8]; q=[];n=0
    for j in r.permutation(len(tr)):
        q.append(tr[j]); n+=tr[j]['a'].sum()
        if n>=5414: break
    G=np.load(f'{H}/big/P4S/{tag}_G{f}.npz')['G']; w=G@ST.mark(q); wa=G@ST.mark(tr); P=np.concatenate([NN.around(d['Zu'],d['ok'],d['a']) for d in q]); B=np.concatenate([NN.around(d['Zu'],d['ok'],ST.pick(r,d['b'],250)) for d in q]); N=[NN.teach(P,B,s) for s in (0,1)]
    for i,d in enumerate(D):
        if d['fold']!=f: continue
        a,b,ok=d['a'],d['b'],d['ok']; m=dict(d['M']); m['l_real']=d['Z']@w; m['l_real, all cells']=d['Z']@wa; o=np.full(ok.shape,np.nan,np.float32); o[ok]=np.mean([NN.say(net,NN.around(d['Zu'],ok,ok)) for net in N],0); m['n_real']=o; z=lambda k:m[k]/np.nanstd(m[k][ok]); m['l_others + made x.5']=m['l_others']+.5*m['l_made']; m['n_others + made']=z('n_others')+z('n_made'); m['n_others + made x.5']=z('n_others')+.5*z('n_made'); m['n_others + place']=z('n_others')+.5*z('n_place')
        for k,v in m.items(): put(k,i,auc(v[a],np.sort(v[b])))
    print(f'fold {f}: yardstick taught on {len(P)} cells of {len(q)} tiles  {time.time()-t0:.0f}s',file=sys.stderr,flush=True)
val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); U=sorted(set(seg)); IX={u:np.flatnonzero(seg==u) for u in U}; JT=[r.integers(0,len(D),len(D)) for _ in range(2000)]; JS=[np.concatenate([IX[u] for u in r.choice(U,len(U))]) for _ in range(2000)]; W={}
for p,nm in (('n_','SMALL NET ON THE NUMBERS'),('l_','LINEAR RULE')):
    R=Q[p+'real']; lines.append(f'{nm}: yardstick {val(R):.4f} [{", ".join("%.4f"%x for x in np.percentile([val(R,j) for j in JT],(2.5,97.5)))}]')
    for k in [k for k in Q if k.startswith(p) and k!=p+'real']:
        sh=lambda j=slice(None):(val(Q[k],j)-.5)/(val(R,j)-.5); a,b=np.percentile([sh(j) for j in JT],(2.5,97.5)),np.percentile([sh(j) for j in JS],(2.5,97.5)); W[k]=(sh(),a[0],b[0]); lines.append(f'  {k[2:]:20s} {val(Q[k]):.4f}  {sh():.3f} of real; by tiles [{a[0]:.3f}, {a[1]:.3f}], by surfaces [{b[0]:.3f}, {b[1]:.3f}]')
    d=lambda x,y,J:np.percentile([val(Q[x],j)-val(Q[y],j) for j in J],(2.5,97.5)); x=d(p+'made',p+'place',JT); y=d(p+'made',p+'place',JS); ink=x[0]>0 and y[0]>0; lines.append(f'  made less the nought (place): {val(Q[p+"made"])-val(Q[p+"place"]):+.4f}, by tiles [{x[0]:+.4f}, {x[1]:+.4f}], by surfaces [{y[0]:+.4f}, {y[1]:+.4f}]'); s=W[p+'made']; lines.append(f'  WORD, {nm.lower()}: test D2 on Paris 4 '+('PASSED FIRMLY' if min(s)>=.9 else 'PASSED' if s[0]>=.9 else 'FAILED')+('' if ink else ', BUT NOT SHOWN TO BE THE INK'))
    k=p+('others + made' if p=='n_' else 'others + made x.5'); x=d(k,p+'others',JT); y=d(k,p+'others',JS); lines.append(f'  calculated ink beside the other scrolls\' real ink: {val(Q[k])-val(Q[p+"others"]):+.4f}, by tiles [{x[0]:+.4f}, {x[1]:+.4f}], by surfaces [{y[0]:+.4f}, {y[1]:+.4f}]: '+('HELPS' if x[0]>0 and y[0]>0 else 'HARMS' if x[1]<0 and y[1]<0 else 'NOT SHOWN'))
for u in U: j=IX[u]; lines.append(f'  {u} {int(den[j].sum()):6d} inked cells: '+', '.join(f'{k[2:]} {val(Q[k],j):.3f}' for k in ('n_real','n_made','n_others','n_others + made','n_place')))
out='\n'.join(lines); print(out,f'\n({time.time()-t0:.0f}s)',flush=True)
if mode=='final': open(WORD,'w').write(out+'\n'); np.savez(f'{H}/out/P4_COUNTS.npz',seg=seg,den=den,**{k.replace(' ','_'):v for k,v in Q.items()})
