"""winpred.py: does the winner's net see ink in the coarse scan PREDICTED from the fine scans as it does in the real one? The 28 patches, inner 128 px; real coarse layers 6-21, and the prediction from the 2.4 um scan (filter from other patches), and that prediction with the coarse scan's own missing part's strength added as noise."""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,mach as M,patch as P; from scipy import ndimage as ndi
S_=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(M.pf(l))]; CA='TMP'; D=[]
for l in S_: z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); D.append((l,z['C'].astype(np.float32),z['B'],M.normal(z['B'],z['C'].astype(np.float32)),int(l[2])+int(l[4])))
S=SU.weights('cpu',torch.float32); os.makedirs('big/WINPRED',exist_ok=True); t=time.time()
def ask(V):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,24:152,24:152])[None]).float().clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
O=[]
for i,(l,C,B,N,x) in enumerate(D):
    f=f'big/WINPRED/{i}.npz'
    if not os.path.exists(f):
        lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152][40:136,40:136]; a=M.solve([q[3] for j,q in enumerate(D) if j!=i and q[4]<5300],1e-8); Q=np.clip(np.rint(M.predict(B,a)),1,255); r=np.random.default_rng(i); n=r.standard_normal(Q.shape); n=ndi.gaussian_filter(n,(.7,.9,.9)); n*=4.0/n.std(); np.savez(f,lab=lab,C=ask(C),P=ask(Q),PN=ask(np.clip(np.rint(M.predict(B,a)+n),1,255)),x=x,seg=l[0])
    z=np.load(f); L=z['lab']; m=lambda k:(z[k][L==1].mean() if (L==1).sum()>300 else np.nan,z[k][L==0].mean() if (L==0).sum()>300 else np.nan); print(i,l[0],'x',x,'real ink %.2f bare %.2f | predicted ink %.2f bare %.2f | predicted + noise ink %.2f bare %.2f'%(*m('C'),*m('P'),*m('PN')),'px alike %.2f'%np.corrcoef(z['C'].ravel(),z['P'].ravel())[0,1],f'{time.time()-t:.0f}s',flush=True)
