"""T4: does the window's own scale (median, IQR) change what the reader says? Made-up CT, the real reader and the real tiling; no letter. (a) other scale / offset for the same window; (b) a neighbour quarter of the window with a hole (value 0): do the readings elsewhere move?"""
import os; [os.environ.__setitem__(v,'1') for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, numpy as np, cv2
sys.path.insert(0,'LABS/fasteval/code'); import probe as Q
R2,px,a2,torch=Q.frozen(); torch.set_num_threads(1); n=Q.reader(511,px,a2,torch); r=np.random.default_rng(0)
v=np.stack([cv2.GaussianBlur(r.standard_normal((256,256)).astype(np.float32),(0,0),2.5) for _ in range(17)]); v=np.clip(110+np.linspace(-15,15,17)[:,None,None]+v/v.std()*22,1,255).round()
def go(x,m,q):
    with torch.no_grad(): return n(torch.from_numpy(((x-m)/q).astype(np.float32)[None]))[0].numpy()
rk=lambda a: a.ravel().argsort().argsort()/a.size
A=go(v,110,30)[24:-24,24:-24]
for m,q in ((110,33),(110,40),(116,30),(125,30),(110,20)):
    B=go(v,m,q)[24:-24,24:-24]; print(f'scale median {m}, IQR {q} against 110 / 30: logit sd {A.std():.3f}, mean shift {np.mean(B-A):+.4f}, sd of the change {np.std(B-A):.4f}, rank corr {np.corrcoef(rk(A),rk(B))[0,1]:.4f}')
for f in (.1,.25,.5):
    w=v.copy(); w[:,:, :int(256*f)]=0; B=go(w,110,30)[24:-24,200:-8]; A2=go(v,110,30)[24:-24,200:-8]; print(f'{f:.0%} of the tile empty (0): far from the hole the logit moves {np.mean(B-A2):+.3f} (sd of the map {A2.std():.3f}), rank corr {np.corrcoef(rk(A2),rk(B))[0,1]:.3f}')
