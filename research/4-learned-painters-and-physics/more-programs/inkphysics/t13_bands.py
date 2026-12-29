"""TEST A by band: what is left (real less predicted) in tiles of 24 px of one layer that hold only papyrus without mineral grains, against tiles that hold only air (there the coarse scan has nothing but noise). Filter fitted on the other patches."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,mach as M,os,pickle; from scipy import ndimage as ndi
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))]; t=time.time(); D=[]; CA='TMP'; os.makedirs(CA,exist_ok=True)
def load(l):
    f=f'{CA}/{os.path.basename(M.pf(l))}'
    if os.path.exists(f): z=np.load(f); return {k:z[k] for k in z.files}
    d=np.load(M.pf(l)); o={'C':d['C'].astype(np.float32)[list(M.LAY)]}
    for k in ('F2','F1'): sh,r,_=M.rough(d,k,(0,0,0) if k=='F2' else (0,-8.73,-8.73)); o[k]=M.basis(d,k,sh); o[k+'sh']=np.append(sh,r)
    np.savez(f,**o); return o
def tiles(n=24,step=12,N=176,e=10): return [(l,y,x) for l in range(22) for y in range(e,N-e-n+1,step) for x in range(e,N-e-n+1,step)]
def masks(o):
    g=o['F2'][2]; mat=g>62; far=ndi.distance_transform_edt(~mat)>2.; deep=o['F2'][5]>66; gr=ndi.binary_dilation((o['F2'][0]>215)|(o['F1'][0]>235),iterations=3); return far,deep&~gr
B24=[(n,a,b) for n,a,b in M.BANDS[:4]]
def tp(x,T,m,n=24):
    w=np.hanning(n+2)[1:-1]; w=np.outer(w,w); w/=np.sqrt((w**2).mean()); f=np.fft.fftfreq(n); r=np.hypot(f[:,None],f[None]); Q=np.array([x[l,y:y+n,k:k+n] for l,y,k in T if m[l,y:y+n,k:k+n].all()]); 
    if len(Q)<3: return np.full(4,np.nan),len(Q)
    gy,gx=np.meshgrid(np.arange(n)-n/2,np.arange(n)-n/2,indexing='ij'); Q=Q-Q.mean((1,2),keepdims=True); q=np.abs(np.fft.fft2(Q*w))**2/n**2; q=q.mean(0); return np.array([(q*((r>=a)&(r<b))).sum()/n**2 for _,a,b in B24]),len(Q)
if __name__=='__main__':
    for l in S: o=load(l); o['l']=l; D.append(o); print(l[0],o['F2sh'].round(3),o['F1sh'].round(3),f'{time.time()-t:.0f}s',flush=True)
    T=tiles(); R={}
    for mode in ('F2','F1','both'):
        X=lambda o:np.concatenate([o['F2'],o['F1']]) if mode=='both' else o[mode]
        N=[M.normal(X(o),o['C']) for o in D]; W=[]
        for i,o in enumerate(D):
            a=M.solve([q for j,q in enumerate(N) if j!=i],1e-8); L=o['C']-M.predict(X(o),a); far,deep=masks(o); A_,na=tp(L,T,far); P_,np_=tp(L,T,deep); C_,_=tp(o['C'],T,deep); W.append((A_,P_,C_,na,np_))
        R[mode]=W; w=np.array([q[3] for q in W],float),np.array([q[4] for q in W],float); mean=lambda k,v:np.nansum([q[k]*n for q,n in zip(W,v) if np.isfinite(q[k]).all()],0)/sum(n for q,n in zip(W,v) if np.isfinite(q[k]).all())
        a_,p_,c_=mean(0,w[0]),mean(1,w[1]),mean(2,w[1]); print(f'{mode}: tiles air {int(w[0].sum())} papyrus {int(w[1].sum())}'); print('   band                       ',*[f'{b[0]:>8s}' for b in B24]); print('   coarse, papyrus (grey^2)   ',*[f'{v:8.2f}' for v in c_]); print('   left, papyrus              ',*[f'{v:8.2f}' for v in p_]); print('   left, air = noise          ',*[f'{v:8.2f}' for v in a_]); print('   left papyrus / air         ',*[f'{v:8.2f}' for v in p_/a_]); print('   share of papyrus pattern explained',*[f'{v:8.3f}' for v in 1-p_/c_],' ceiling',*[f'{v:8.3f}' for v in 1-a_/c_])
        print('   by patch, papyrus / air    ',[[None if not np.isfinite(q[0]).all() or not np.isfinite(q[1]).all() else np.round(q[1]/q[0],2).tolist()] for q in W],flush=True)
    pickle.dump(R,open('out/T13.pkl','wb')); print(f'{time.time()-t:.0f}s')
