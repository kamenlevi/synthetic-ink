"""p4s_final2.py mock|check|final: THE COUNT ON PHerc PARIS 4 (the test page), rebuilt after the reviews (skeptic/SKEPTIC_7_8_9_P4.md). All answers were written down and hashed before (p4s_maps2.py). Only 'final' opens the public ink labels of the eight surfaces, once: after every hash and every stored answer is checked, and after out/P4_OPENED.txt is laid down. 'check' stops just before that. 'mock' runs the same path on invented labels (FAST=1: fewer lots; PLANT=pass|noise|rival plants a known case).
Cells that count: big/P4S/JUDGE.npz. Inked: over .6 inked and over .9 supervised; bare: over .9 supervised, under .02 inked. AUC inside each tile of 64 x 64 cells with 4 or more inked and 50 or more bare cells, weighted by inked cells.
Yardstick, taught on the surfaces outside the fold: 5,414 inked cells drawn evenly from ALL their tiles, 20 lots for the linear rule, 6 lots of two starts for the net, AUC averaged over lots; and beside it all inked cells (net: up to 30,000, two starts)."""
import sys,os,json,time,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,numnet as NN,p4s_maps as PM,strange as ST; from scipy import ndimage as ndi
H=PM.H; SEGS=PM.SEGS; FOLD=PM.FOLD; T9='DISK/Prizes/LAYOUT'; LY='LABS/layout'; WORD,OPEN,CNT=f'{H}/out/P4_WORD.txt',f'{H}/out/P4_OPENED.txt',f'{H}/out/P4_COUNTS.npz'; NEED=[f'{H}/FILED_P4.md']+[f'{H}/big/P4S/A_{s}.npz' for s in SEGS]+[f'{H}/big/P4S/G_{f}.npz' for f in range(4)]+[f'{H}/big/P4S/JUDGE.npz']+[f'{T9}/F_{s}.npz' for s in SEGS]+[f'{T9}/KEEP.npz']+[f'{LY}/{f}' for f in ('lab4.py','chan.py','feat4.py','io4.py','LIST_5c5.json','FREEZE.md5')]+[f'{H}/out/SPEC_{t}.json' for t in ('STRANGE','R7','R7W')]+[f'{H}/code/{c}.py' for c in ('p4s_final2','p4s_maps2','p4s_maps','p4s_arms','p4s_lesson','p4s_wrong','p4s_once','strange','numnet','bench','d2_free','ink','face2','loosen','feats','kernel','strokes','prep_NN','pub','rd','patch')]+[f'{H}/big/D2/{t}_P4_{j}.npz' for t in ('R7','ARMS','R7W') for j in range(64)]; md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest()
def word(share,ends,yard):
    """ends: [low by tiles, high by tiles, low by surfaces, high by surfaces]"""
    return 'NO WORD (yardstick under .60)' if yard<.6 else 'PASSED FIRMLY' if min(ends[0],ends[2])>=.9 else 'PASSED, NOT FIRM' if share>=.9 else 'NOT DECIDED' if max(ends[1],ends[3])>=.9 else 'FAILED'
assert [word(*q) for q in ((.95,(.91,.99,.92,.98),.7),(.95,(.85,.99,.92,.98),.7),(.88,(.8,.93,.85,.89),.7),(.8,(.7,.88,.75,.85),.7),(.99,(.9,1,.9,1),.59))]==['PASSED FIRMLY','PASSED, NOT FIRM','NOT DECIDED','FAILED','NO WORD (yardstick under .60)']
if __name__=='__main__':
    mode=sys.argv[1]; assert mode in ('mock','check','final'); t0=time.time(); r=np.random.default_rng(21); FAST=mode=='mock' and os.environ.get('FAST')=='1'; NL,NN_,ALL=(3,2,8000) if FAST else (20,6,30000); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); JU={k:JU[k] for k in JU.files}; NS={s:np.load(f'{T9}/F_{s}.npz')['n'].shape for s in SEGS}
    if mode!='mock':
        assert not any(os.path.exists(f) for f in (WORD,OPEN,CNT)),'this count has been made, or was begun: a new start needs a written reason'; F={}; [F.__setitem__(*l.split()[::-1]) for l in open(f'{H}/FILED_P4.md5') if l.strip()]; bad=[f for f in NEED if F.get(f)!=md(f)]; assert not bad,('not as filed',bad); print(f'all {len(NEED)} files as filed  {time.time()-t0:.0f}s',flush=True)
    LIST_aaf=list(json.load(open(f'{LY}/LIST_5c5.json'))['shut'].values()); A={}
    for s in SEGS:
        z=np.load(f'{H}/big/P4S/A_{s}.npz'); A[s]={k:z[k] for k in z.files}; fin=np.logical_and.reduce([np.isfinite(v) for v in A[s].values()]); one=np.isfinite(A[s]['l_m15']); n=np.load(f'{T9}/F_{s}.npz')['n'].copy(); [n.__setitem__(np.s_[max(0,(y0-160)//16):(y0+1184)//16,max(0,(x0-160)//16):(x0+1184)//16],0) for q,y0,x0 in LIST_aaf if q==s]; cov=np.zeros(n.shape,bool); [cov.__setitem__(q,ok&JU[s][q]) for q,ok in PM.tiles(np.zeros(n.shape+(0,)),n)]; assert (fin==one).all() and (one==cov).all(),('answers missing, or answers where none should be',s,int((one!=cov).sum()))          # every judged cell, and no other, has all answers
    if mode!='mock':          # what the label reader needs, by names and sizes only: no value is read
        import lab4; assert os.path.exists(f'{LY}/FREEZE.md5') and os.path.isdir(lab4.R)
        for s in SEGS:
            for k in ('inklabels','supervision'): sh=json.load(open(f'{lab4.R}/{s}/ink-labels/2.4um-volume-PLACE/20260918/{k}.zarr/2/zarr.json'))['shape'][-2:]; g=[q*16 for q in NS[s]]; print(s,k,'level 2',sh,'grid of the numbers',g,flush=True); assert all(0<=b-a<1024+128 for a,b in zip(sh,g)),('label store of another size',s,k,sh,g)
    if mode=='check': print('check: every judged cell has every answer; the 16 label stores are there and of the right size; stopped before the labels'); sys.exit()
    if mode=='final':
        with open(OPEN,'x') as h: h.write(f'{time.ctime()}: the ink labels of PHerc Paris 4 are opened now, once, under FILED_P4.md5 {md(H+"/the test page5")}\n')
        LAB={s:lab4.labels(s,*NS[s]) for s in SEGS}
    else:
        LAB={}
        for s in SEGS: big=[np.zeros((NS[s][0]*16,NS[s][1]*16),np.float32)+k for k in (0,1)]; del big; q=np.random.default_rng(int(s[-6:])); f=ndi.gaussian_filter(q.standard_normal(NS[s]),1.6); f/=f.std(); z=np.nan_to_num(A[s]['l_others']); z=z/z.std(); LAB[s]=(((f+.45*z)>1.35)*1.,np.ones(NS[s])); PL=os.environ.get('PLANT',''); nz=q.standard_normal(NS[s]).astype(np.float32); g=(f+.45*z).astype(np.float32); [A[s].__setitem__(k,np.where(np.isfinite(A[s][k]),(1.6*g+nz if PL=='pass' else nz),np.nan)) for k in ('l_m15','n_m15') if PL in ('pass','noise')]; [A[s].__setitem__(k,np.where(np.isfinite(A[s][k]),.6*g+nz,np.nan)) for k in ('l_rough','n_rough') if PL=='rival']
    print(f'labels in hand  {time.time()-t0:.0f}s',flush=True); D=[]
    for s in SEGS:
        X,n=PM.surface(s); I,S=LAB[s]; sd=np.load(f'{H}/big/P4S/G_{FOLD[s]}.npz')['sd']
        for q,ok in PM.tiles(X,n):
            c=ok&JU[s][q]; a,b=c&(I[q]>.6)&(S[q]>.9),c&(S[q]>.9)&(I[q]<.02)
            if a.sum()>=4 and b.sum()>=50: Zu=BE.level(X[q],ok,sd).astype(np.float32); D.append(dict(seg=s,fold=FOLD[s],ok=ok,c=c,a=a,b=b,Zu=Zu,Z=BE.smooth(Zu,ok).astype(np.float32),M={k:v[q] for k,v in A[s].items()}))
        del X
    del A; seg=np.array([d['seg'] for d in D]); den=np.array([d['a'].sum() for d in D],float); n_=len(D); auc=lambda x,y:((np.searchsorted(y,x,'left')+np.searchsorted(y,x,'right'))/2/len(y)).sum(); Q={}; RL={'l_':np.zeros((NL,n_)),'n_':np.zeros((NN_,n_))}; put=lambda k,i,v:Q.setdefault(k,np.zeros(n_)).__setitem__(i,v); print(f'{n_} tiles, {int(den.sum())} inked, {sum(int(d["b"].sum()) for d in D)} bare cells  {time.time()-t0:.0f}s',flush=True)
    for f in range(4):
        tr=[d for d in D if d['fold']!=f]; te=[i for i,d in enumerate(D) if d['fold']==f]; G=np.load(f'{H}/big/P4S/G_{f}.npz')['G']; ia=np.concatenate([np.full(int(d['a'].sum()),j) for j,d in enumerate(tr)]); ib=np.concatenate([np.full(int(d['b'].sum()),j) for j,d in enumerate(tr)]); za=np.concatenate([d['Z'][d['a']]-d['Z'][d['b']].mean(0) for d in tr]); pa=[np.argwhere(d['a']) for d in tr]; pb=[np.argwhere(d['b']) for d in tr]; oa=np.concatenate([[0],np.cumsum([len(p) for p in pa])]); ob=np.concatenate([[0],np.cumsum([len(p) for p in pb])])
        def cells(ix,own,off,pt): o=[]; [o.append(NN.around(tr[j]['Zu'],tr[j]['ok'],(lambda m,p:(m.__setitem__(tuple(p.T),True),m)[1])(np.zeros((64,64),bool),pt[j][ix[own[ix]==j]-off[j]]))) for j in np.unique(own[ix])]; return np.concatenate(o)
        def net(k,s): e=np.random.default_rng([5,f,s]); P=cells(e.permutation(len(ia))[:k],ia,oa,pa); B=cells(e.permutation(len(ib))[:2*len(P)],ib,ob,pb); return [NN.teach(P,B,100*s+u) for u in (0,1)]
        wl=[G@za[r.permutation(len(za))[:5414]].mean(0) for _ in range(NL)]; wa=G@za.mean(0); nl=[net(5414,s) for s in range(NN_)]; na=net(ALL,99); print(f'fold {f}: yardsticks taught, {len(za)} inked cells on {len(tr)} tiles  {time.time()-t0:.0f}s',flush=True)
        for i in te:
            d=D[i]; a,b,c=d['a'],d['b'],d['c']; m=d['M']; x=NN.around(d['Zu'],d['ok'],a|b); w=a[a|b]
            for k in m: put(k,i,auc(m[k][a],np.sort(m[k][b])))
            for l,v in enumerate(wl): z=d['Z']@v; RL['l_'][l,i]=auc(z[a],np.sort(z[b]))
            z=d['Z']@wa; put('l_real, all cells',i,auc(z[a],np.sort(z[b])))
            for l,v in enumerate(nl): z=np.mean([NN.say(e,x) for e in v],0); RL['n_'][l,i]=auc(z[w],np.sort(z[~w]))
            z=np.mean([NN.say(e,x) for e in na],0); put('n_real, 30,000 cells',i,auc(z[w],np.sort(z[~w]))); assert all(np.isfinite(v[c]).all() for v in m.values()),'an answer is missing'; u=lambda k:m[k]/m[k][c].std(); [put('n_others + '+k,i,auc(v[a],np.sort(v[b]))) for k in ('m15','m7','place','rough') for v in [u('n_others')+u('n_'+k)]]; [put(f'l_others + {k} x.5',i,auc(v[a],np.sort(v[b]))) for k in ('m15','m7') for v in [m['l_others']+.5*m['l_'+k]]]
    assert all(np.isfinite(v).all() for v in Q.values()) and all(np.isfinite(v).all() for v in RL.values()),'a count is not a number'
    U=sorted(set(seg)); IX={u:np.flatnonzero(seg==u) for u in U}; JT=[r.integers(0,n_,n_) for _ in range(2000)]; JS=[np.concatenate([IX[u] for u in r.choice(U,len(U))]) for _ in range(2000)]; val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); lines=[f'PHerc PARIS 4, TREATED AS A SCROLL NOBODY HAS LETTERS OF ({mode}{" "+os.environ.get("PLANT","") if mode=="mock" else ""}); {n_} tiles on {len(U)} surfaces, {int(den.sum())} inked and {sum(int(d["b"].sum()) for d in D)} bare cells, every piece of papyrus once']
    for p,nm in (('l_','LINEAR RULE (test D2\'s reader, carries the word of D2)'),('n_','SMALL NET ON THE NUMBERS (its own word)')):
        L=RL[p]; R=L.mean(0); LT=[L[r.integers(0,len(L),len(L))].mean(0) for _ in range(2000)]; yard=val(R); an='all' if p=='l_' else '30,000'; al=Q[p+f'real, {an} cells']; lines.append(f'\n{nm}: yardstick, {len(L)} lots of 5,414 real cells {yard:.4f} (spread of lots {np.std([val(x) for x in L]):.4f}); {an} real cells {val(al):.4f}'); sh=lambda q,j,t:(val(q,j)-.5)/(val(t,j)-.5); E={}
        for k in [k for k in Q if k.startswith(p) and 'real' not in k]: a=np.percentile([sh(Q[k],j,t) for j,t in zip(JT,LT)],(2.5,97.5)); b=np.percentile([sh(Q[k],j,t) for j,t in zip(JS,LT)],(2.5,97.5)); E[k]=(sh(Q[k],slice(None),R),(a[0],a[1],b[0],b[1])); lines.append(f'  {k[2:]:18s} {val(Q[k]):.4f}  {E[k][0]:.3f} of the yardstick; by tiles [{a[0]:.3f}, {a[1]:.3f}], by surfaces [{b[0]:.3f}, {b[1]:.3f}]; {sh(Q[k],slice(None),al):.3f} of {an} real cells')
        dif=lambda x,y:(val(Q[x])-val(Q[y]),*np.percentile([val(Q[x],j)-val(Q[y],j) for j in JT],(2.5,97.5)),*np.percentile([val(Q[x],j)-val(Q[y],j) for j in JS],(2.5,97.5))); show=lambda d:f'{d[0]:+.4f}, by tiles [{d[1]:+.4f}, {d[2]:+.4f}], by surfaces [{d[3]:+.4f}, {d[4]:+.4f}]'
        for m_,riv in (('m15',('place','rough','nophys')+(('hand',) if p=='l_' else ())),('m7',('place','rough')+(('hand',) if p=='l_' else ()))):
            lost=[]
            for q in riv+(('far','nophys') if m_=='m7' else ()): d=dif(p+m_,p+q); lines.append(f'  {m_} less {q}: {show(d)}'+(' (a line, decides nothing)' if q not in riv else '')); lost+=[q] if q in riv and not (d[1]>0 and d[3]>0) else []
            lines.append(f'  WORD, {nm.split(" (")[0].lower()}, '+('recipe of 15:18, MAIN ARM: ' if m_=='m15' else 'recipe of 15:44, second line: ')+word(E[p+m_][0],E[p+m_][1],yard)+('' if not lost else ', BUT NOT SHOWN TO BE THE INK (not above: '+', '.join(lost)+')')+f'; {E[p+m_][0]:.3f} of 5,414 real cells, {(val(Q[p+m_])-.5)/(val(al)-.5):.3f} of {an}; the same film on the far face {E[p+"far"][0]:.3f}')
        if p=='n_':
            for m_ in ('m15','m7'): k='n_others + '+m_; g=dif(k,'n_others'); c=[dif(k,'n_others + '+q) for q in ('place','rough')]; lines+=[f'  the other scrolls\' real ink + {m_}, less theirs alone: {show(g)}']+[f'     less theirs + {q}: {show(x)}' for q,x in zip(('place','rough'),c)]+[f'  WORD, second question, {m_}: '+(('HELPS' if all(x[1]>0 and x[3]>0 for x in c) else 'HELPS, BUT NOT SHOWN TO BE THE INK') if g[1]>0 and g[3]>0 else 'HARMS' if g[2]<0 and g[4]<0 else 'NOT SHOWN')]
        else:
            for m_ in ('m15','m7'): lines.append(f'  the other scrolls\' real ink + {m_} x.5, less theirs alone (no word): {show(dif(f"l_others + {m_} x.5","l_others"))}')
    lines.append('\nsurface by surface (AUC): linear all real, m15, m7, others | net 30,000 real, m15, m7, others, others + m15')
    for u in U: j=IX[u]; lines.append(f'  {u} {int(den[j].sum()):6d} inked: '+' '.join(f'{val(Q["l_"+k],j):.3f}' for k in ('real, all cells','m15','m7','others'))+' | '+' '.join(f'{val(Q["n_"+k],j):.3f}' for k in ('real, 30,000 cells','m15','m7','others','others + m15')))
    out='\n'.join(lines)
    if mode=='final': np.savez(CNT+'.tmp.npz',seg=seg,den=den,lots_l=RL['l_'],lots_n=RL['n_'],**{k.replace(' ','_'):v for k,v in Q.items()}); os.replace(CNT+'.tmp.npz',CNT); open(WORD+'.tmp','w').write(out+'\n'); os.replace(WORD+'.tmp',WORD)
    print(out,f'\n({time.time()-t0:.0f}s)',flush=True)
