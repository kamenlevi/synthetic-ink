"""final_d1.py: TEST D1, one run, by the test page. Readers are taught on the OPEN half (real ink there, or calculated ink on bare papyrus there), stored maps of the LIST_aaf half come from its scan alone; then the shut half's labels are opened, once, here. Only counts a window are stored, no label."""
import sys,os,json,hashlib,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,bench as BE,habit as HA,patch as P,feats as FE
H=P.H; md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest(); DRY='dry' in sys.argv; t0=time.time(); out=open(f'{H}/out/D1_{"DRY" if DRY else "WORD"}.txt','w')
def say(*a): print(*a,flush=True); print(*a,file=out,flush=True)
if not DRY: import manifest; assert os.path.exists(f'{H}/FILED_D1.md') and md(f'{H}/FILED_D1.md') in open(f'{H}/FILED_D1.md5').read(),'rule not filed'; manifest.check(f'{H}/out/MANIFEST_D1.txt'); assert md(f'{H}/out/MANIFEST_D1.txt') in open(f'{H}/FILED_D1.md5').read()
CALC='m10b1'; CON=['x_thick3b','x_nophase','x_blur2','x_far','x_other','x_noK']; N0=5414; SHARED=[44,69,89,107,139,140,161,178,187,201,205,210,233,277,286,287,323,364,380,387,395,401,413,431]; NETS=['calc_1','calc_2','real_1','real_2','wrong_nophase','shuffled']; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,[CALC]+CON) if os.path.exists(f'{H}/big/G/{d["i"]}.npz')]; sd=np.load(f'{H}/out/LOOK_a.npz')['sd']
bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9]))
for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); d['Q']={q:BE.smooth(BE.level(d['Y'][q],d['ok'],sd),d['ok']) for q in d['Y']}; G=np.load(f'{H}/big/G/{d["i"]}.npz')['G']; d['G']=BE.smooth(G-G[d['ok']].mean(0),d['ok'])[...,HA.USE]
B=[d for d in D if bare(d).sum()>50]; U=[d for d in B if real(d).sum()>8]; qb=np.concatenate([d['Z'][bare(d)] for d in B]); C=np.cov(qb.T); A=C+.05*np.trace(C)/42*np.eye(42); s=np.concatenate([d['G'][bare(d)] for d in B]).std(0); gb=np.concatenate([(d['G'][bare(d)]-d['G'][bare(d)].mean(0))/s for d in B]); tg=np.average([(d['G'][real(d)].mean(0)-d['G'][bare(d)].mean(0))/s for d in U],axis=0,weights=[real(d).sum()**.5 for d in U]); w,_=HA.weights(gb-gb.mean(0),tg); zb=np.concatenate([d['Z'][bare(d)]-d['Z'][bare(d)].mean(0) for d in B]); dh=(w[:,None]*zb).mean(0)-zb.mean(0); PR={q:np.concatenate([d['Q'][q][made(d,q)]-d['Z'][made(d,q)] for d in D if q in d['Q'] and made(d,q).any()]) for q in [CALC]+CON}; n0=N0; assert len(PR[CALC])==N0; R={'real, all':[BE.fit(np.concatenate([d['Z'][real(d)] for d in U]),qb[::3])],'real, as many cells':[]}; rng=np.random.default_rng(2026)
for _ in range(20):
    n=0;k=[]
    for j in rng.permutation(len(U)):
        k.append(U[j]); n+=real(U[j]).sum()
        if n>=n0: break
    R['real, as many cells'].append(BE.fit(np.concatenate([d['Z'][real(d)] for d in k]),np.concatenate([d['Z'][bare(d)] for d in k])))
for nn in (1000,2000,3000,10000,20000):
    k_=f'real, {nn} cells'; R[k_]=[]
    for _ in range(12):
        n=0;k=[]
        for j in rng.permutation(len(U)):
            k.append(U[j]); n+=real(U[j]).sum()
            if n>=nn: break
        R[k_].append(BE.fit(np.concatenate([d['Z'][real(d)] for d in k]),np.concatenate([d['Z'][bare(d)] for d in k])))
R['CALCULATED INK']=[np.linalg.solve(A,PR[CALC].mean(0))]; HM=np.load(f'{H}/out/HOSTMEAN.npz'); HP=[]          # the second generator's lessons: bare host patches with a fine scan (hosts.py)
for f_ in sorted(os.listdir(f'{H}/big/HOST')):
    z=np.load(f'{H}/big/HOST/{f_}')
    if 'bad' in z.files: continue
    mw=HM[str(int(z['win']))]; g1=np.ones((11,11),bool); Zb_=np.clip((z['X']-mw)/sd,-3,3)
    for v_ in range(3): fu=z[f'm{v_}'].reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0; HP.append((Zb_,np.clip((z[f'Y{v_}']-mw)/sd,-3,3),fu,g1)) if fu.any() else 0
P2=np.concatenate([(BE.smooth(b_,g_)-BE.smooth(a_,g_))[c_] for a_,b_,c_,g_ in HP]); R['CALCULATED INK 2']=[np.linalg.solve(A,P2.mean(0))]; R['calculated 2 + habit']=[np.linalg.solve(A,P2.mean(0)+dh)]
R['calculated + habit']=[np.linalg.solve(A,PR[CALC].mean(0)+dh)]; R['habit alone']=[np.linalg.solve(A,dh)]
for q in CON: R[q]=[np.linalg.solve(A,PR[q].mean(0))]
hw=np.zeros(42); hw[[32,33,38,39]]=-1; hw[2]=1; R['hand-written look']=[np.linalg.solve(A,hw)]; CON=CON+['hand-written look']
R['shuffled']=[np.linalg.solve(A,(PR[CALC]*np.where(rng.random(len(PR[CALC]))<.5,-1,1)[:,None]).mean(0)) for _ in range(20)]
say('second generator:',len(P2),'cells of',len(HP),'strokes on',len({id(h[0]) for h in HP}),'host patches'); say('lesson: calculated cells',n0,'from',sum(CALC in d['Q'] and made(d,CALC).any() for d in D),'windows; real inked cells of the open half',sum(real(d).sum() for d in U),'in',len(U),'windows; habit',tg.round(3).tolist())
import numnet as NN; r3=np.random.default_rng(77)          # reader 3, taught before a shut label is opened
for d in D:
    Z_=BE.level(d['X'],d['ok'],sd); b_=bare(d); d['B5']=NN.around(Z_,d['ok'],b_&(r3.random(b_.shape)<.12)); d['A5']=NN.around(Z_,d['ok'],real(d))
    for q in [CALC,'x_nophase','x_noK']:
        if q in d['Y']: mm=made(d,q); d['P5'+q]=NN.around(BE.level(d['Y'][q],d['ok'],sd),d['ok'],mm); d['T5'+q]=NN.around(Z_,d['ok'],mm)
U5=[d for d in D if len(d['A5'])>8 and len(d['B5'])>5]; N3={'num real, all':[NN.teach(np.concatenate([d['A5'] for d in U5]),np.concatenate([d['B5'] for d in U5]),s_,ep=6) for s_ in (0,1)],'num real, as many cells':[],'num CALCULATED INK':[],'num x_nophase':[],'num x_noK':[],'num shuffled':[]}
N3['num CALCULATED INK 2']=[NN.teach(np.concatenate([NN.around(b_,g_,c_) for a_,b_,c_,g_ in HP]),np.concatenate([NN.around(a_,g_,c_) for a_,b_,c_,g_ in HP]),s_) for s_ in range(3)]
for s_ in range(6):
    n=0;k=[]
    for j in np.random.default_rng(s_).permutation(len(U5)):
        k.append(U5[j]); n+=len(U5[j]['A5'])
        if n>=N0: break
    N3['num real, as many cells'].append(NN.teach(np.concatenate([d['A5'] for d in k]),np.concatenate([d['B5'] for d in k]),s_))
for q,nm in ((CALC,'num CALCULATED INK'),('x_nophase','num x_nophase'),('x_noK','num x_noK')):
    tq=[d for d in D if 'P5'+q in d]; P5=np.concatenate([d['P5'+q] for d in tq]); T5=np.concatenate([d['T5'+q] for d in tq]); N3[nm]=[NN.teach(P5,T5,s_) for s_ in range(3)]
    if q==CALC:
        for s_ in range(3): f_=np.random.default_rng(s_).random(len(P5))<.5; N3['num shuffled'].append(NN.teach(np.where(f_[:,None],P5,T5),np.where(f_[:,None],T5,P5),s_))
say('reader 3 taught',f'{time.time()-t0:.0f}s')
L=json.load(open(f'{H}/out/LIST_9c4.json')); from scipy import ndimage as ndi
NW=json.load(open(f'{H}/out/NETWIN.json')); NET={k:np.load(f'{H}/big/N/map_{k}.npy') for k in NETS} if not DRY else {k:np.random.default_rng(i).standard_normal((160,64,64)) for i,k in enumerate(NETS)}; assert all(m.shape==(160,64,64) and np.isfinite(m).all() for m in NET.values())
S={k:np.zeros((len(L),2)) for k in list(R)+['net '+k for k in NET]+list(N3)}; SH=np.zeros((len(L),20)); seg=[l[2] for l in L]; lab={p:np.load(f'{P.A}/y139{p}/b0.npy',mmap_mode='r') for p in 'abcd'}
for j,(p,i,sg,y0,x0) in enumerate(L):
    z=np.load(f'{H}/big/S/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
    if ok.sum()<200: continue
    Z=BE.smooth(BE.level(z['X'],ok,sd),ok)
    if DRY: r=np.random.default_rng(j); I=ndi.gaussian_filter(r.standard_normal((64,64)),3); I=(I>np.quantile(I,.95))*1.; J=1-I          # made-up labels
    else: I,J=FE.cells(np.asarray(lab[p][i]))
    a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    for k,ws in R.items(): S[k][j]=[np.mean([BE.auc_w(Z@w_,a,b).sum() for w_ in ws]),a.sum()]
    Zu=BE.level(z['X'],ok,sd); Ai,Bi=NN.around(Zu,ok,a),NN.around(Zu,ok,b)
    for k,ns in N3.items():
        v_=[]
        for n_ in ns: p_,q_=NN.say(n_,Ai),np.sort(NN.say(n_,Bi)); v_.append(((np.searchsorted(q_,p_,'left')+np.searchsorted(q_,p_,'right'))/2/len(q_)).sum())
        S[k][j]=[np.mean(v_),a.sum()]
    SH[j]=[BE.auc_w(Z@w_,a,b).sum() for w_ in R['shuffled']]
    if j in NW:
        for k,m in NET.items(): q=m[NW.index(j)]; S['net '+k][j]=[BE.auc_w(q,a,b).sum(),a.sum()]
np.savez(f'{H}/out/D1_{"DRY" if DRY else "COUNTS"}.npz',seg=np.array(seg),**{k.replace(' ','_'):v for k,v in S.items()})
def table(keys,ref,unit=None):
    use=S[ref][:,1]>0; g=np.arange(len(L)) if unit is None else np.unique(seg,return_inverse=True)[1]; ug=np.unique(g[use]); num={k:np.array([S[k][use&(g==u),0].sum() for u in ug]) for k in keys}; den=np.array([S[ref][use&(g==u),1].sum() for u in ug]); r=np.random.default_rng(1); jj=r.integers(0,len(ug),(4000,len(ug))); V={k:num[k][jj].sum(1)/den[jj].sum(1) for k in keys}; m={k:num[k].sum()/den.sum() for k in keys}; return V,m,len(ug),int(den.sum())
def word(keys,refs,title,unit=None):
    V,m,n,c=table(keys,refs[0],unit); say(f'\n{title}: {c} inked cells, {n} '+('windows' if unit is None else 'windings')+' drawn again')
    for k in keys:
        q=np.percentile(V[k],(2.5,97.5)); t=f'  {k:24s} {m[k]:.4f} [{q[0]:.4f}, {q[1]:.4f}]'
        for ref in refs: r=(V[k]-.5)/(V[ref]-.5); t+=f'   of "{ref}" {(m[k]-.5)/(m[ref]-.5):+.3f} [{np.percentile(r,2.5):+.3f}, {np.percentile(r,97.5):+.3f}]'
        say(t)
    return V,m
V,m=word([k for k in R],['real, as many cells','real, all'],'LINEAR READER, shut half'); VW,mW=word(['real, all','real, as many cells','CALCULATED INK','CALCULATED INK 2','calculated + habit','calculated 2 + habit','hand-written look'],['real, as many cells','real, all'],'the same, whole windings',1)
dif={k:[round(float(m[k]-m['CALCULATED INK']),4)]+np.percentile(V[k]-V['CALCULATED INK'],(2.5,97.5)).round(4).tolist() for k in CON}; say('\ncontrols, less CALCULATED INK (95 %):'); [say('  ',k,q,'worse' if q[2]<0 else 'NOT WORSE') for k,q in dif.items()]; sh1=SH.sum(0)/S['real, all'][:,1].sum(); say('shuffled, 20 draws: mean %.4f lowest %.4f highest %.4f spread %.4f; calculated ink stands %.1f of these spreads above .50'%(sh1.mean(),sh1.min(),sh1.max(),sh1.std(),(m['CALCULATED INK']-.5)/sh1.std()))
sf=lambda V_,x:(V_['CALCULATED INK']-.5)/(V_[x]-.5); share=(m['CALCULATED INK']-.5)/(m['real, as many cells']-.5); lo=np.percentile(sf(V,'real, as many cells'),2.5); lw=np.percentile(sf(VW,'real, as many cells'),2.5); al=(m['CALCULATED INK']-.5)/(m['real, all']-.5); qa=np.percentile(sf(V,'real, all'),(2.5,97.5)); phys=all(q[2]<0 for q in dif.values()) and abs(sh1.mean()-.5)<.02
cv=[(int(k.split()[1]),m[k]) for k in R if k.startswith('real, ') and k.split()[1].isdigit()]+[(N0,m['real, as many cells']),(sum(real(d).sum() for d in U),m['real, all'])]; cv.sort(); worth=float(np.exp(np.interp(m['CALCULATED INK'],[c for _,c in cv],[np.log(n) for n,_ in cv]))) if m['CALCULATED INK']<max(c for _,c in cv) else np.inf
say('curve, real inked cells -> count:',[(n,round(float(c),4)) for n,c in cv]); word1='NO WORD (real lesson under .60)' if m['real, as many cells']<.6 else ('PASSED' if share>=.9 else 'FAILED')+((' FIRMLY' if min(lo,lw)>=.9 else ', NOT FIRM') if share>=.9 else '')
say(f'\nWORD D1, linear reader: {word1}. Share of what {N0} real cells bring {share:.3f} (lower end {lo:.3f} by windows, {lw:.3f} by windings); of what ALL real ink brings {al:.3f} [{qa[0]:.3f}, {qa[1]:.3f}]; worth about {worth:.0f} real inked cells.'+('' if phys else ' PHYSICS NOT SHOWN: a control did as well.'))
K3=['num real, all','num real, as many cells']+[k for k in N3 if k not in ('num real, all','num real, as many cells')]; V3,m3=word(K3,['num real, as many cells','num real, all'],'READER 3, small net on the 42 numbers with surroundings, shut half'); V3w,_=word(K3[:3]+['num CALCULATED INK 2','num CALCULATED INK'],['num real, as many cells','num real, all'],'reader 3, whole windings',1); c3='num CALCULATED INK'; b3='num real, as many cells'; sh3=(m3[c3]-.5)/(m3[b3]-.5); l3=min(np.percentile((V3[c3]-.5)/(V3[b3]-.5),2.5),np.percentile((V3w[c3]-.5)/(V3w[b3]-.5),2.5)); al3=(m3[c3]-.5)/(m3['num real, all']-.5); qa3=np.percentile((V3[c3]-.5)/(V3['num real, all']-.5),(2.5,97.5)); w3=[np.percentile(V3[k]-V3[c3],97.5)<0 for k in ('num x_nophase','num x_noK')]
say('\nWORD D1, reader 3: '+('NO WORD (real lesson under .60)' if m3[b3]<.6 else ('PASSED' if sh3>=.9 else 'FAILED')+((' FIRMLY' if l3>=.9 else ', NOT FIRM') if sh3>=.9 else ''))+f'. Share of what {N0} real cells bring {sh3:.3f} (lower end {l3:.3f}); of what ALL real ink brings {al3:.3f} [{qa3[0]:.3f}, {qa3[1]:.3f}]'+('' if all(w3) else '. PHYSICS NOT SHOWN: a control did as well.'))
def second(V_,W_,m_,c_,b_,all_,title): x_=(m_[c_]-.5)/(m_[b_]-.5); lo_=min(np.percentile((V_[c_]-.5)/(V_[b_]-.5),2.5),np.percentile((W_[c_]-.5)/(W_[b_]-.5),2.5)); a_=(m_[c_]-.5)/(m_[all_]-.5); q_=np.percentile((V_[c_]-.5)/(V_[all_]-.5),(2.5,97.5)); say(f'WORD D1, SECOND GENERATOR, {title}: '+('NO WORD' if m_[b_]<.6 else ('PASSED' if x_>=.9 else 'FAILED')+((' FIRMLY' if lo_>=.9 else ', NOT FIRM') if x_>=.9 else ''))+f'. Share of what {N0} real cells bring {x_:.3f} (lower end {lo_:.3f}); of ALL real ink {a_:.3f} [{q_[0]:.3f}, {q_[1]:.3f}]')
second(V,VW,m,'CALCULATED INK 2','real, as many cells','real, all','linear reader')
second(V3,V3w,m3,'num CALCULATED INK 2','num real, as many cells','num real, all','reader 3')
keep=np.array([j not in SHARED for j in range(len(L))]); S0={k:v.copy() for k,v in S.items()}; [v.__setitem__(~keep,0) for v in S.values()]; word(['real, all','real, as many cells','CALCULATED INK','hand-written look'],['real, as many cells','real, all'],'without the 24 windows that share papyrus with open ones'); S.update(S0)
names=['net '+k for k in NET]; use=S['net real_1'][:,1]>0
S['nets real']=(S['net real_1']+S['net real_2'])/2; S['nets calculated']=(S['net calc_1']+S['net calc_2'])/2; Vn,mn=word(['nets real','nets calculated']+names,['nets real'],'SMALL NET, shut half, 160 windows by lot'); r=(Vn['nets calculated']-.5)/(Vn['nets real']-.5); s2=(mn['nets calculated']-.5)/(mn['nets real']-.5); VnW,_=word(['nets real','nets calculated'],['nets real'],'small net, whole windings',1); l2=min(np.percentile(r,2.5),np.percentile((VnW['nets calculated']-.5)/(VnW['nets real']-.5),2.5)); say('\nWORD D1, small net: '+('NO WORD (real starts under .55)' if mn['nets real']<.55 else ('PASSED' if s2>=.9 else 'FAILED')+((' FIRMLY' if l2>=.9 else ', NOT FIRM') if s2>=.9 else ''))+f', share {s2:.3f}, lower end {l2:.3f}'); say(f'{time.time()-t0:.0f}s')
