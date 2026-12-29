"""winband.py N: WHICH WAVES does the winner's net use for real ink, and are they the same for made ink? On the nine crops of winfine.py one band of waves is taken out of every layer (real stack, and the same stack with calculated ink on its bare part); how far does 'ink less bare' fall? Also by depth: the layers above, at and under the written face made flat (each layer's fine part under 24 px removed). -> big/WINBAND/*.npz"""
import sys; exec(open('LABS/inkphysics/code/winfine.py').read().split("for j,l in enumerate(S_[:int(sys.argv[2])]):")[0].replace("sp=json.load(open(sys.argv[1]))","sp={}")); out2=f'{H}/big/WINBAND'; os.makedirs(out2,exist_ok=True)
BANDS={'2-3':(2,3),'3-4.5':(3,4.5),'4.5-6.5':(4.5,6.5),'6.5-10':(6.5,10),'10-16':(10,16),'16-32':(16,32)}
R=np.sqrt(np.fft.fftfreq(176)[:,None]**2+np.fft.rfftfreq(176)[None,:]**2)
def notch(V,a,b):
    lo=1/(1+(R*b)**12) if b else 0; hi=1/(1+(R*a)**12) if a else 1; w=np.clip(hi-lo,0,1); X=V.astype(np.float32); return np.clip(X-np.fft.irfft2(np.fft.rfft2(X)*w,s=(176,176)).astype(np.float32),1,255)
def flat(V,face,u0,u1):
    X=V.astype(np.float32); sm=np.stack([ndi.gaussian_filter(q,8.) for q in X]); u=face[None]-np.arange(17)[:,None,None]; w=((u>=u0)&(u<u1)).astype(np.float32); return X*(1-w)+sm*w
for j,l in enumerate(S_[:int(sys.argv[1])]):
    d=np.load(M.pf(l)); C=d['C'][6:23].astype(np.float32); lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; L=lab[40:136,40:136]; core=ndi.binary_erosion(lab==0,iterations=4)[40:136,40:136]; b=np.load(f'{out}/bare_{j}.npz')['p']; full=np.load(f'{out}/full_{j}.npz')['p']; f=f'{out2}/{j}.npz'
    if not os.path.exists(f):
        # the calculated change is not kept at full size: lay it again
        z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w]; mask=np.kron(z['lab']==0,np.ones((2,2)))[:h,:w]; D,_=FI.change(F,bot,mask,{},7,FI.matter2(F)[0]); dC=FI.to_coarse(D,d['at'],d['F2at'],z['sh'][:3]); E=np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.float32); import ink; fc=ink.face(C); ok=np.isfinite(fc); fc=np.where(ok,fc,ndi.gaussian_filter(np.where(ok,fc,0),4)/(ndi.gaussian_filter(ok*1.,4)+1e-3)); o={}
        for nm,(a,c) in BANDS.items():
            for k,V in (('real',C),('made',E)): o[f'{k}_{nm}']=ask(notch(V,a,c))
        for nm,(a,c) in {'air':(-9.,-1.),'face':(-1.,2.),'deep':(2.,20.)}.items():
            for k,V in (('real',C),('made',E)): o[f'{k}_{nm}']=ask(flat(V,fc,a,c))
        np.savez(f,**o)
    o=np.load(f); s=[f'{j} whole: real {b[L==1].mean()-b[core].mean():+.2f} made {full[core].mean()-b[core].mean():+.2f}']
    for nm in list(BANDS)+['air','face','deep']: r,m=o[f'real_{nm}'],o[f'made_{nm}']; s.append(f'{nm}: {r[L==1].mean()-r[core].mean():+.2f} {m[core].mean()-r[core].mean():+.2f}')
    print(' | '.join(s),f'{time.time()-t:.0f}s',flush=True)
