"""up_dev5.py: NOT A TEST. The count of final_up.py once more with THE NEW INK (the test page's plates, big/HOST5, nets calc5*) and its three wrong twins beside the older inks: development on labels that were opened for D1b. Old text: TEST D1b, one run, by the test page. Readers taught on the OPEN half of PHerc 0139 (real ink there, or calculated ink on bare papyrus there) are judged on windows of the pack new139up whose labels this lab never opened: open segments only, under a tenth of the area shared with any window of y139a to d. The nets' maps are made from the scan first (up_maps.py). Only counts are stored.   final_up.py [dry]"""
import sys,os,json,hashlib,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,bench as BE,patch as P,feats as FE,numnet as NN; from scipy import ndimage as ndi
H=P.H; md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest(); DRY='dry' in sys.argv; t0=time.time(); out=open(f'{H}/out/D1B_DEV5.txt','w'); UP='DISK/Prizes/atra9/new139up'
def say(*a): print(*a,flush=True); print(*a,file=out,flush=True)
pass
CALC='m10b1'; N0=5414; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,[CALC])]; sd=np.load(f'{H}/out/LOOK_a.npz')['sd']
bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9]))
for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); d['Q']={q:BE.smooth(BE.level(d['Y'][q],d['ok'],sd),d['ok']) for q in d['Y']}
B=[d for d in D if bare(d).sum()>50]; U=[d for d in B if real(d).sum()>8]; qb=np.concatenate([d['Z'][bare(d)] for d in B]); C=np.cov(qb.T); A=C+.05*np.trace(C)/42*np.eye(42); PR=np.concatenate([d['Q'][CALC][made(d,CALC)]-d['Z'][made(d,CALC)] for d in D if CALC in d['Q'] and made(d,CALC).any()]); R={'real, all':[BE.fit(np.concatenate([d['Z'][real(d)] for d in U]),qb[::3])],'real, as many cells':[]}; rng=np.random.default_rng(2026)
for _ in range(20):
    n=0;k=[]
    for j in rng.permutation(len(U)):
        k.append(U[j]); n+=real(U[j]).sum()
        if n>=N0: break
    R['real, as many cells'].append(BE.fit(np.concatenate([d['Z'][real(d)] for d in k]),np.concatenate([d['Z'][bare(d)] for d in k])))
R['calculated 1 (filed film)']=[np.linalg.solve(A,PR.mean(0))]; HM=np.load(f'{H}/out/HOSTMEAN.npz')
def hosts(folder,arm=''):
    HP=[]
    for f_ in sorted(os.listdir(f'{H}/big/{folder}')):
        z=np.load(f'{H}/big/{folder}/{f_}')
        if 'bad' in z.files: continue
        mw=HM[str(int(z['win']))]; g1=np.ones((11,11),bool); Zb_=np.clip((z['X']-mw)/sd,-3,3)
        for v_ in range(3): fu=z[f'm{v_}'].reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0; HP.append((Zb_,np.clip((z[f'Y{arm}{v_}']-mw)/sd,-3,3),fu,g1)) if fu.any() else 0
    return HP
HH={'calculated 2 (skin in the fine scan)':hosts('HOST'),'calculated 3 (film B, measured)':hosts('HOST3'),'NEW INK (plates)':hosts('HOST5','ink'),'plates torn out':hosts('HOST5','torn')}
for q,HP in HH.items(): R[q]=[np.linalg.solve(A,np.concatenate([(BE.smooth(b_,g_)-BE.smooth(a_,g_))[c_] for a_,b_,c_,g_ in HP]).mean(0))]
r3=np.random.default_rng(77)
for d in D:
    Z_=BE.level(d['X'],d['ok'],sd); b_=bare(d); d['B5']=NN.around(Z_,d['ok'],b_&(r3.random(b_.shape)<.12)); d['A5']=NN.around(Z_,d['ok'],real(d))
    if CALC in d['Y']: mm=made(d,CALC); d['P5']=NN.around(BE.level(d['Y'][CALC],d['ok'],sd),d['ok'],mm); d['T5']=NN.around(Z_,d['ok'],mm)
U5=[d for d in D if len(d['A5'])>8 and len(d['B5'])>5]; N3={'real, all':[NN.teach(np.concatenate([d['A5'] for d in U5]),np.concatenate([d['B5'] for d in U5]),s_,ep=6) for s_ in (0,1)],'real, as many cells':[]}
for s_ in range(6):
    n=0;k=[]
    for j in np.random.default_rng(s_).permutation(len(U5)):
        k.append(U5[j]); n+=len(U5[j]['A5'])
        if n>=N0: break
    N3['real, as many cells'].append(NN.teach(np.concatenate([d['A5'] for d in k]),np.concatenate([d['B5'] for d in k]),s_))
tq=[d for d in D if 'P5' in d]; N3['calculated 1 (filed film)']=[NN.teach(np.concatenate([d['P5'] for d in tq]),np.concatenate([d['T5'] for d in tq]),s_) for s_ in range(3)]
for q,HP in HH.items(): N3[q]=[NN.teach(np.concatenate([NN.around(b_,g_,c_) for a_,b_,c_,g_ in HP]),np.concatenate([NN.around(a_,g_,c_) for a_,b_,c_,g_ in HP]),s_) for s_ in range(3)]
say('lessons ready: hosts',{q:(len(v),int(sum(h[2].sum() for h in v))) for q,v in HH.items()},f'{time.time()-t0:.0f}s')
L=json.load(open(f'{H}/out/UP_LIST.json')); ARM={'real':['real_1','real_2','real_3','real_4'],'calculated 1 (filed film)':['calc_1','calc_2'],'calculated 2 (skin in the fine scan)':['calc2_1','calc2_2','calc2_3','calc2_4'],'calculated 3 (film B, measured)':['calc3_1','calc3_2'],'NEW INK (plates)':['calc5_1','calc5_2'],'NEW INK against its twins':['calc5x_1','calc5x_2'],'plates, no matter added':['calc5n_1','calc5n_2'],'plates torn out':['calc5t_1','calc5t_2'],'stroke made even':['calc5e_1','calc5e_2'],'ink on the other face':['calc2f_1'],'shuffled':['shuffled']}; ARM={k:[n for n in v if DRY or os.path.exists(f'{H}/big/N/up_{n}.npy')] for k,v in ARM.items()}; ARM={k:v for k,v in ARM.items() if v}; NET={n:np.load(f'{H}/big/N/up_{n}.npy') if not DRY else np.random.default_rng(i).standard_normal((len(L),64,64)) for i,n in enumerate(sum(ARM.values(),[]))}; assert all(m.shape==(len(L),64,64) and np.isfinite(m).all() for m in NET.values()); say('nets',ARM)
seg=np.array([l[1] for l in L]); b0=np.load(f'{UP}/b0.npy',mmap_mode='r'); S={('lin',k):np.zeros((len(L),2)) for k in R}|{('num',k):np.zeros((len(L),2)) for k in N3}|{('net',n):np.zeros((len(L),2)) for n in NET}
for j,l in enumerate(L):
    z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
    if ok.sum()<200: continue
    if DRY: r=np.random.default_rng(j); I=ndi.gaussian_filter(r.standard_normal((64,64)),3); I=(I>np.quantile(I,.95))*1.; J=1-I
    else: I,J=FE.cells(np.asarray(b0[l[0]]))
    a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    Zu=BE.level(z['X'],ok,sd); Z=BE.smooth(Zu,ok); Ai,Bi=NN.around(Zu,ok,a),NN.around(Zu,ok,b)
    for k,ws in R.items(): S['lin',k][j]=[np.mean([BE.auc_w(Z@w_,a,b).sum() for w_ in ws]),a.sum()]
    for k,ns in N3.items():
        v_=[]
        for n_ in ns: p_,q_=NN.say(n_,Ai),np.sort(NN.say(n_,Bi)); v_.append(((np.searchsorted(q_,p_,'left')+np.searchsorted(q_,p_,'right'))/2/len(q_)).sum())
        S['num',k][j]=[np.mean(v_),a.sum()]
    for n,m in NET.items(): S['net',n][j]=[BE.auc_w(m[j],a,b).sum(),a.sum()]
for k,v in ARM.items(): S['net',k]=np.mean([S['net',n] for n in v],0)
np.savez(f'{H}/out/D1B_DEV5.npz',seg=seg,**{f'{a}__{k}'.replace(' ','_'):v for (a,k),v in S.items()})
def draw(kind,keys,unit):
    use=S[kind,keys[0]][:,1]>0; g=np.arange(len(L)) if not unit else np.unique(seg,return_inverse=True)[1]; ug=np.unique(g[use]); num={k:np.array([S[kind,k][use&(g==u),0].sum() for u in ug]) for k in keys}; den=np.array([S[kind,keys[0]][use&(g==u),1].sum() for u in ug]); jj=np.random.default_rng(1).integers(0,len(ug),(4000,len(ug))); return {k:num[k][jj].sum(1)/den[jj].sum(1) for k in keys},{k:num[k].sum()/den.sum() for k in keys},len(ug),int(den.sum())
BARS={'lin':.6,'num':.6,'net':.55}
for kind,title,ref in (('lin','LINEAR READER','real, as many cells'),('num','SMALL NET ON THE 42 NUMBERS','real, as many cells'),('net','SMALL PIXEL NET','real')):
    keys=[ref]+[k for (a,k) in S if a==kind and k!=ref]; V,m,n,c=draw(kind,keys,0); Vw,_,nw,_=draw(kind,keys,1); say(f'\n{title}: {c} inked cells, {n} windows, {nw} windings')
    for k in keys:
        q=np.percentile(V[k],(2.5,97.5)); r=(V[k]-.5)/(V[ref]-.5); rw=(Vw[k]-.5)/(Vw[ref]-.5); say(f'  {k:38s} {m[k]:.4f} [{q[0]:.4f}, {q[1]:.4f}]  share of "{ref}" {(m[k]-.5)/(m[ref]-.5):.3f}, windows [{np.percentile(r,2.5):.2f}, {np.percentile(r,97.5):.2f}], windings [{np.percentile(rw,2.5):.2f}, {np.percentile(rw,97.5):.2f}]')
    for k in keys:
        if not k.startswith(('calculated','NEW')): continue
        sh=(m[k]-.5)/(m[ref]-.5); lo=min(np.percentile((V[k]-.5)/(V[ref]-.5),2.5),np.percentile((Vw[k]-.5)/(Vw[ref]-.5),2.5)); say(f'development, {title.lower()}, {k}: '+(f'NO WORD (real lesson under {BARS[kind]})' if m[ref]<BARS[kind] else ('PASSED' if sh>=.9 else 'FAILED')+((' FIRMLY' if lo>=.9 else ', NOT FIRM') if sh>=.9 else ''))+f', share {sh:.3f}, lower end {lo:.2f}')
    for k in keys:
        if 'NEW INK (plates)' in keys and k!='NEW INK (plates)' and not k.startswith(('real_','calc')): x=V[k]-V['NEW INK (plates)']; xw=Vw[k]-Vw['NEW INK (plates)']; hi=max(np.percentile(x,97.5),np.percentile(xw,97.5)); say(f'  {k}, less the new ink: {m[k]-m["NEW INK (plates)"]:+.4f} windows [{np.percentile(x,2.5):+.4f}, {np.percentile(x,97.5):+.4f}] windings [{np.percentile(xw,2.5):+.4f}, {np.percentile(xw,97.5):+.4f}]',"worse" if hi<0 else 'not surely worse')
say(f'{time.time()-t0:.0f}s')
