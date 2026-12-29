import sys,os,json,time; sys.path.insert(0,'code'); import numpy as np,bench as BE,numnet as NN
W=json.load(open('out/OPEN_WINDOWS.json')); V=sys.argv[1:]; D=[d for d in BE.load('a',W,V) if os.path.exists(f'big/G/{d["i"]}.npz')]; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9])); sd=np.load('out/LOOK_a.npz')['sd']; grp=np.array([(BE.wind(d['seg'])-23)//4 for d in D]); rng=np.random.default_rng(0); t=time.time()
for d in D:
    Z=BE.level(d['X'],d['ok'],sd); b=bare(d); s=b&(rng.random(b.shape)<.12); d['B']=NN.around(Z,d['ok'],s); d['A']=NN.around(Z,d['ok'],real(d)); d['Zr']=Z; d['Zs']=BE.smooth(Z,d['ok'])
    for q in d['Y']: m=made(d,q); Y=BE.level(d['Y'][q],d['ok'],sd); d['P_'+q]=NN.around(Y,d['ok'],m); d['T_'+q]=NN.around(Z,d['ok'],m); d['D_'+q]=(BE.smooth(Y,d['ok'])-d['Zs'])[m]
print('ready',f'{time.time()-t:.0f}s'); K=['real, same number']+V+['lin '+q for q in V]+['lin real, all']; S={k:np.zeros((len(D),2)) for k in K}
for h in np.unique(grp):
    tr=[d for d,k in zip(D,grp) if k!=h]; U=[d for d in tr if len(d['A'])>8 and len(d['B'])>5]; Qb=np.concatenate([d['B'] for d in U]); nets={'real, same number':[],**{q:[] for q in V}}
    for s in (0,1,2):
        n=0;k=[]
        for j in np.random.default_rng(s).permutation(len(U)):
            k.append(U[j]); n+=len(U[j]['A'])
            if n>=5400: break
        nets['real, same number'].append(NN.teach(np.concatenate([d['A'] for d in k]),np.concatenate([d['B'] for d in k]+[np.zeros((0,1050),np.float32)]),s))
        for q,nm in ((q,q) for q in V): tq=[d for d in tr if 'P_'+q in d]; P=np.concatenate([d['P_'+q] for d in tq]); T=np.concatenate([d['T_'+q] for d in tq]); nets[nm].append(NN.teach(P,T,s))
    Zb=np.concatenate([d['Zs'][bare(d)][::3] for d in tr]); C=np.cov(Zb.T); A_=C+.05*np.trace(C)/42*np.eye(42); lw={'lin '+q:np.linalg.solve(A_,np.concatenate([d['D_'+q] for d in tr if 'D_'+q in d]).mean(0)) for q in V}; lw['lin real, all']=BE.fit(np.concatenate([d['Zs'][real(d)] for d in tr]),Zb)
    for i in np.flatnonzero(grp==h):
        d=D[i]; a,b=real(d),bare(d)
        if a.sum()<4 or b.sum()<50: continue
        A=d['A']; B=NN.around(d['Zr'],d['ok'],b)
        for k,w in lw.items(): S[k][i]=[BE.auc_w(d['Zs']@w,a,b).sum(),a.sum()]
        for k,ns in nets.items():
            v=[]
            for n in ns: p,q=NN.say(n,A),np.sort(NN.say(n,B)); v.append(((np.searchsorted(q,p,'left')+np.searchsorted(q,p,'right'))/2/len(q)).sum())
            S[k][i]=[np.mean(v),a.sum()]
    print(h,f'{time.time()-t:.0f}s',flush=True)
u=S['real, same number'][:,1]>0; r0=BE.boot(S['real, same number'][u,0],S['real, same number'][u,1])
for k in K: m,lo,hi,v=BE.boot(S[k][u,0],S[k][u,1]); r=(v-.5)/(r0[3]-.5); print(f'{k:20s} {m:.4f} [{lo:.4f}, {hi:.4f}]  of the same number of real cells {(m-.5)/(r0[0]-.5):.3f} [{np.percentile(r,2.5):.3f}, {np.percentile(r,97.5):.3f}]')
