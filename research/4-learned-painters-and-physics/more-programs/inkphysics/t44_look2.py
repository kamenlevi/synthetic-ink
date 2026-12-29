"""The second generator's look in the coarse scan (42 numbers, made less untouched, bare cells of the fine patches) and what it teaches the linear rule on the open half's real ink (windings left out for the real lesson only; the made lesson holds no real ink).  t44_look2.py SPEC.json"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,patch as P,feats as FE,bench as BE; from scipy import ndimage as ndi
H=P.H; CA='TMP'; S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}')]; sp=json.load(open(sys.argv[1])); sd=np.load(f'{H}/out/LOOK_a.npz')['sd']; O={q:[] for q in sp}; N=[]; os.makedirs(f'{H}/big/LOOK2',exist_ok=True); t=time.time()
for j,l in enumerate(S):
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); C=d['C'][6:23]; lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; core=ndi.binary_erosion(lab==0,iterations=2); c=core.reshape(11,16,11,16).mean((1,3))>.95; c[[0,-1]]=0; c[:,[0,-1]]=0; F=RHO=None
    if c.sum()<4: continue
    X,_=FE.raw(C); N.append(c.sum())
    for q,par in sp.items():
        f=f'{H}/big/LOOK2/{q}_{j}.npy'
        if not os.path.exists(f):
            if F is None: F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w]; mask=np.kron(z['lab']==0,np.ones((2,2)))[:h,:w]; RHO=FI.matter2(F)[0]
            D,_=FI.change(F,bot,mask,par,7,RHO); dC=FI.to_coarse(D,d['at'],d['F2at'],z['sh'][:3]); Y,_=FE.raw(np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.uint8)); np.save(f,((Y-X)/sd)[c])
        O[q].append(np.load(f))
    print(j,f'{time.time()-t:.0f}s',file=sys.stderr,flush=True)
left=np.load(f'{H}/out/LEFT.npy'); whole=np.load(f'{H}/out/LOOK_a.npz')['real']; s=lambda m:' | '.join(' '.join(f'{x:+.2f}' for x in m[6*i:6*i+6]) for i in range(7)); print(sum(N),'cells in',len(N),'patches; grey | w3 | w6 | w12 | w24 | like6 | like12'); print(f'{"real, whole":14s}',s(whole)); print(f'{"real less shape":14s}',s(left)); LK={}
for q in sp: m=np.concatenate(O[q]).mean(0); LK[q]=m; print(f'{q:14s}',s(m),f'  likeness to real less shape {m@left/np.sqrt((m@m)*(left@left)):+.2f}, to whole {m@whole/np.sqrt((m@m)*(whole@whole)):+.2f}, size {np.sqrt((m@m)/(whole@whole)):.2f}')
W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,['m10b1'])]; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); [d.update(Z=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok'])) for d in D]; Zb=np.concatenate([d['Z'][bare(d)][::3] for d in D]); A=np.cov(Zb.T); A=A+.05*np.trace(A)/42*np.eye(42); made=lambda d:d['ok']&(d['full']>.9); m1=np.concatenate([(BE.smooth(BE.level(d['Y']['m10b1'],d['ok'],sd),d['ok'])-d['Z'])[made(d)] for d in D if 'm10b1' in d['Y']]).mean(0); LK['first generator']=m1
for q in LK:
    w=np.linalg.solve(A,LK[q]); n=[];k=[]
    for d in D:
        a,b=real(d),bare(d)
        if a.sum()<4 or b.sum()<50: continue
        n.append(BE.auc_w(d['Z']@w,a,b).sum()); k.append(a.sum())
    m,lo,hi,_=BE.boot(np.array(n),np.array(k)); print(f'teaches the linear rule: {q:18s} {m:.4f} [{lo:.4f}, {hi:.4f}]')
