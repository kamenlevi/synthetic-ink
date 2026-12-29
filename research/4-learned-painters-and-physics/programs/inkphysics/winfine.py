"""winfine.py SPEC.json N: the winner's net on the REAL coarse stack of the fine patches, with ink calculated in the 2.4 um papyrus (fineink.py) added on the bare part; log odds on that part, made less untouched; and the same net on the real ink of the same crop."""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,mach as M,patch as P,fineink as FI,bench as BE; from scipy import ndimage as ndi
H=P.H; CA='TMP'; L_={16,17,28,29,35,39,40,41,43,44,45,46}; S_=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}') and BE.wind(l[0]) not in L_ and int(l[2])+int(l[4])<5300]; S=SU.weights('cpu',torch.float32); sp=json.load(open(sys.argv[1])); out=f'{H}/big/WINFINE'; os.makedirs(out,exist_ok=True); t=time.time()
def ask(V):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,24:152,24:152]).astype(np.float32)[None]).clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
for j,l in enumerate(S_[:int(sys.argv[2])]):
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); C=d['C'][6:23]; lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; L=lab[40:136,40:136]; f=f'{out}/bare_{j}.npz'; F=RHO=None
    if not os.path.exists(f): np.savez(f,p=ask(C),lab=L)
    b=np.load(f)['p']; core=ndi.binary_erosion(lab==0,iterations=4)[40:136,40:136]; s=[f'real ink {b[L==1].mean():+.2f} bare {b[core].mean():+.2f}']
    for nm,par in sp.items():
        f=f'{out}/{nm}_{j}.npz'
        if not os.path.exists(f):
            if F is None: F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w]; mask=np.kron(z['lab']==0,np.ones((2,2)))[:h,:w]; RHO=FI.matter2(F)[0]
            q=dict(par); of,nk=q.pop('otherface',0),q.pop('nophase',0)
            if of: tp=F.shape[0]-1-np.kron(z['top'],np.ones((2,2)))[:h,:w]; D,_=FI.change(F[::-1],tp,mask,q,7,RHO[::-1]); D=D[::-1].copy()
            else: D,_=FI.change(F,bot,mask,q,7,RHO)
            K0=FI.KE.Kc
            if nk: FI.KE.Kc=lambda r,_k=K0,**a:_k(r,**dict(a,true=0.))
            dC=FI.to_coarse(D,d['at'],d['F2at'],z['sh'][:3]); FI.KE.Kc=K0; np.savez(f,p=ask(np.where(C>0,np.clip(np.rint(C+dC),1,255),0)),d=dC[:,24:152,24:152][:, ::4, ::4])
        s.append(f'{nm} {np.load(f)["p"][core].mean()-b[core].mean():+.2f}')
    print(j,l[0],' | '.join(s),f'{time.time()-t:.0f}s',flush=True)
