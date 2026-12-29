"""test_judge4.py: a KNOWN CASE for judge4.py (0139 lists). Noise = the old net's true inner numbers on bare cells (inked and unsure cells replaced by bare ones of the same crop), so its odd shape is real; planted: real ink = mark u; the net reads u only partly. Case A: every kind of calculated ink = .6 u + .8 of an error of its own, noughts = errors only -> the judge must say PASS or close to it and HELPS. Case B: the four inks are errors only -> FAIL and NOT SHOWN (or HARMS). Files are removed again."""
import numpy as np,os,sys,subprocess,time,glob; H='LABS/inkphysics'; C=f'{H}/big/CARD'; t=time.time(); z=np.load(f'{C}/IN.npz'); y=np.load(f'{C}/IN5.npz'); kind,grp,name,cel=(z[k] for k in ('kind','grp','name','cells')); q=lambda f:int(f.split('_')[-1][:-4]); R0=np.concatenate([np.load(f)['rows'] for f in sorted(glob.glob(f'{C}/OUT_[0-9]*.npz'),key=q)]).astype(np.float32); r=np.random.default_rng(5); sd=np.concatenate([R0[i] for i in np.flatnonzero(name=='twin')]).std(0)+1e-6; n=len(R0); a_=float(os.environ.get('A_','.16')); d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(1360).astype(np.float32)); u=d(); err={k:d() for k in ('film','smooth','light','thick','rough','roll','blur','str','nf','r3','mr7','mr8','US','UM','U1','U2','seam','inkcol','HOST3','sunk','skin')}; net=.55*u+.84*d()
for i in np.flatnonzero(kind=='real'):
    b=np.flatnonzero(cel[i]==2); o=np.flatnonzero(cel[i]!=2); R0[i][o]=R0[i][r.choice(b,len(o))]+r.normal(0,.15,(len(o),1360)).astype(np.float32)*sd
tw={(k,g):i for i,(k,g,m) in enumerate(zip(kind,grp,name)) if m in ('twin','mbare')}
for case in sys.argv[1:] or ('A','B'):
    mk=lambda nm:(err[nm] if case=='B' or nm in ('rough','roll','US','UM','seam','skin') else .6*u+.8*err[nm])
    R=R0.copy()
    for i in range(n):
        on=cel[i]==1
        if kind[i]=='real': R[i][on]+=a_*u*sd
        elif name[i] in err and (kind[i],grp[i]) in tw: R[i]=R0[tw[kind[i],grp[i]]]; R[i][on]+=a_*mk(name[i])*sd
    s5=y['sc']=='0139'; R5=np.zeros((len(s5),36,1360),np.float32)
    for i in np.flatnonzero(s5): R5[i]=R0[tw['made',y['grp'][i]]]; on=y['cells'][i]==1; R5[i][on]+=a_*mk(str(y['name'][i]))*sd
    lo=lambda Q:(Q/sd)@(net/1360).astype(np.float32)*20
    for a in range(0,n,100): np.savez(f'{C}/OUTfake{case}_{a//100}.npz',rows=R[a:a+100].astype(np.float16),logit=lo(R[a:a+100]))
    for a in range(0,len(R5),100): np.savez(f'{C}/OUT5fake{case}_{a//100}.npz',rows=R5[a:a+100].astype(np.float16),logit=lo(R5[a:a+100]))
    if os.environ.get('WHICH')=='NN':          # countNN_e9.py dry: bare papyrus everywhere, the mark planted where its made-up labels say ink
        w6=np.load(f'{C}/IN6.npz')['win']; r2=np.random.default_rng(1); lab=(r2.random(len(w6)*36)<.12).reshape(-1,36); T=np.flatnonzero(name=='twin'); R6=R0[T[np.arange(len(w6))%len(T)]].copy(); R6[lab]+=a_*u*sd
        for a in range(0,len(R6),100): np.savez(f'{C}/OUT6fake{case}_{a//100}.npz',rows=R6[a:a+100].astype(np.float16),logit=lo(R6[a:a+100]))
        del R,R5,R6,T
        p=subprocess.run([sys.executable,'-W','ignore','-B',f'{H}/code/countNN_e9.py','dry',f'fake{case}'],capture_output=True,text=True)
    else: p=subprocess.run([sys.executable,'-W','ignore','-B',f'{H}/code/judge4.py','0139',f'fake{case}'],capture_output=True,text=True)
    print('===== CASE',case,'\n',p.stdout[-5500:],p.stderr[-900:],f'{time.time()-t:.0f}s',flush=True); [os.remove(f) for f in glob.glob(f'{C}/OUT*fake{case}_*.npz')+glob.glob(f'{H}/out/JUDGE4_0139fake{case}.npz')]
