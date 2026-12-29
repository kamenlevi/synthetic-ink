"""What is left between predicted and real coarse scan inside papyrus? Try: affine lie, both fine scans together, direction-dependent blur, leaving out bright grains."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,mach as M,reg as G,os,patch as P; from scipy import ndimage as ndi
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))][:int(sys.argv[1])]; t=time.time(); D=[]
def affine(d,k,sh,it=4,lay=range(4,24)):
    """12 numbers: shift + linear change along z,y,x (per 64 px), Gauss-Newton on the band-passed grey with all bases of the current filter -> positions"""
    pass
for l in S:
    d=np.load(M.pf(l)); o={'l':l,'C':d['C'].astype(np.float32)[list(M.LAY)]}
    for k in ('F2','F1'): sh,r,_=M.rough(d,k,(0,0,0) if k=='F2' else (0,-8.73,-8.73)); o[k]=M.basis(d,k,sh); o[k+'sh']=sh
    D.append(o); print(l[0],o['F2sh'].round(2),o['F1sh'].round(2),f'{time.time()-t:.0f}s',flush=True)
def lap(B,ax):          # second difference along an axis: lets the blur differ by direction
    return np.gradient(np.gradient(B,axis=ax),axis=ax)
def feats(o,mode):
    if mode in ('F2','F1'): return o[mode]
    if mode=='both': return np.concatenate([o['F2'],o['F1']])
    if mode=='both+dir': X=[o['F2'],o['F1']]+[lap(o[k][[2,4]],ax) for k in ('F2','F1') for ax in (1,2)]; return np.concatenate(X)
    if mode=='F2+grad': X=[o['F2']]+[np.gradient(o['F2'][[1,3]],axis=ax) for ax in (1,2,3)]; return np.concatenate(X)
    if mode=='both+dir+grad': X=[feats(o,'both+dir')]+[np.gradient(o[k][[1,3]],axis=ax) for k in ('F2','F1') for ax in (1,2,3)]; return np.concatenate(X)
rows=[]
for mode in ('F2','F1','both','both+dir','F2+grad','both+dir+grad'):
    N=[M.normal(feats(o,mode),o['C']) for o in D]; pr=[]; tot=[]
    for i,o in enumerate(D):
        a=M.solve([q for j,q in enumerate(N) if j!=i],1e-8); X=feats(o,mode); R=o['C']-M.predict(X,a); g=o['F2'][2]; mat=g>62; far=ndi.distance_transform_edt(~mat)>2.5; deep=ndi.distance_transform_edt(mat)>1.5; gr=ndi.binary_dilation(o['F2'][0]>150,iterations=3); I=M.inner; tot.append((np.corrcoef(I(o['C']).ravel(),(I(o['C'])-I(R)).ravel())[0,1],I(R)[I(far)].std(),I(R)[I(deep)].std(),I(R)[I(deep&~gr)].std(),I(gr).mean())); pr.append(M.power(I(R)).sum(0)/M.power(I(o['C'])).sum(0))
    m=np.mean(tot,0); print(f'{mode:15s} likeness {m[0]:.4f} left: air {m[1]:.2f} papyrus {m[2]:.2f} papyrus without bright grains {m[3]:.2f} (grains {m[4]:.3f} of the room) | left/coarse by band',np.mean(pr,0).round(3),flush=True)
print(f'{time.time()-t:.0f}s')
