import sys,os,json; sys.path.insert(0,'code'); import numpy as np,bench as BE,habit as HA
W=json.load(open('out/OPEN_WINDOWS.json')); V=sys.argv[1:]; D=[d for d in BE.load('a',W,V) if os.path.exists(f'big/G/{d["i"]}.npz')]; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); sd=np.load('out/LOOK_a.npz')['sd']
for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); d['Q']={q:BE.smooth(BE.level(d['Y'][q],d['ok'],sd),d['ok']) for q in d['Y']}; G=np.load(f'big/G/{d["i"]}.npz')['G']; d['G']=BE.smooth(G-G[d['ok']].mean(0),d['ok'])[...,HA.USE]
made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9])); s=np.concatenate([d['G'][bare(d)] for d in D if bare(d).sum()>50]).std(0); grp=np.array([(BE.wind(d['seg'])-23)//4 for d in D]); names=['real','real, as many cells']+[a+q for q in V for a in ('','habit+')]+['habit alone']; S={k:(np.zeros(len(D)),np.zeros(len(D))) for k in names}; rng=np.random.default_rng(0); TG=[]
for h in np.unique(grp):
    tr=[d for d,k in zip(D,grp) if k!=h]; p=np.concatenate([d['Z'][real(d)] for d in tr]); q_=np.concatenate([d['Z'][bare(d)] for d in tr if bare(d).sum()>50]); gb=np.concatenate([(d['G'][bare(d)]-d['G'][bare(d)].mean(0))/s for d in tr if bare(d).sum()>50]); u=[d for d in tr if real(d).sum()>8 and bare(d).sum()>50]; tg=np.average([(d['G'][real(d)].mean(0)-d['G'][bare(d)].mean(0))/s for d in u],axis=0,weights=[real(d).sum()**.5 for d in u]); TG.append(tg); w,l=HA.weights(gb-gb.mean(0),tg); zb=np.concatenate([d['Z'][bare(d)]-d['Z'][bare(d)].mean(0) for d in tr if bare(d).sum()>50]); dh=(w[:,None]*zb).mean(0)-zb.mean(0); C=np.cov(q_.T); A=C+.05*np.trace(C)/42*np.eye(42); ws={'real':BE.fit(p,q_[::3]),'habit alone':np.linalg.solve(A,dh)}
    # as many real cells as calculated ones: whole windows by lot
    n=0; k=[]; 
    for j in rng.permutation(len(u)):
        k.append(u[j]); n+=real(u[j]).sum()
        if n>5400: break
    ws['real, as many cells']=BE.fit(np.concatenate([d['Z'][real(d)] for d in k]),np.concatenate([d['Z'][bare(d)] for d in k]))
    for q in V: tq=[d for d in tr if q in d['Q'] and made(d,q).any()]; df=np.concatenate([d['Q'][q][made(d,q)]-d['Z'][made(d,q)] for d in tq]).mean(0); ws[q]=np.linalg.solve(A,df); ws['habit+'+q]=np.linalg.solve(A,df+dh)
    for i in np.flatnonzero(grp==h):
        a,b=real(D[i]),bare(D[i])
        if a.sum()<4 or b.sum()<50: continue
        for k_,w_ in ws.items(): S[k_][0][i]=BE.auc_w(D[i]['Z']@w_,a,b).sum(); S[k_][1][i]=a.sum()
print('habit: thickness, thin share, mass, holes (spreads of a bare cell)',np.mean(TG,0).round(3)); u=S['real'][1]>0; m0,_,_,v0=BE.boot(S['real'][0][u],S['real'][1][u])
for k in names: m,lo,hi,v=BE.boot(S[k][0][u],S[k][1][u]); r=(v-.5)/(v0-.5); print(f'{k:22s} {m:.4f} [{lo:.4f}, {hi:.4f}]  share of real ink {(m-.5)/(m0-.5):.3f} [{np.percentile(r,2.5):.3f}, {np.percentile(r,97.5):.3f}]')
