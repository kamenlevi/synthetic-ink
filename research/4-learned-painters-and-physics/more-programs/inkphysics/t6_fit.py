import sys,time; sys.path.insert(0,'code'); import json,numpy as np,mach as M,reg as G,os
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))]; kinds=('F2','F1'); D=[]; t=time.time()
for l in S:
    d=np.load(M.pf(l)); o={'l':l}; C=d['C'].astype(np.float32)
    for k in kinds: st=(0,0,0) if k=='F2' else (0,-8.73,-8.73); sh,r,h=G.find(d['C'],G.spline(G.lowpass(d[k],k,6.)),d['at'],d[k+'at'],k,start=st); B=M.basis(d,k,sh); o[k]=dict(sh=sh,B=B,N=M.normal(B,C[list(M.LAY)])); print(l[0],k,'shift',sh.round(2),'%.3f'%r,f'{time.time()-t:.0f}s',flush=True)
    o['C']=C[list(M.LAY)]; D.append(o)
import pickle; pickle.dump(D,open('TMP','wb'))
from scipy import ndimage as ndi
for k in kinds:
    for i,o in enumerate(D):
        a=M.solve([q[k]['N'] for j,q in enumerate(D) if j!=i]); P=M.predict(o[k]['B'],a); C=o['C']; R=C-P; ci,pi,ri=(M.inner(x) for x in (C,P,R))
        air=(M.predict(o[k]['B'][[3]]*0+o[k]['B'][[3]],np.array([1.,0.]))); mat=o[k]['B'][2]>(62 if k=='F2' else 58); far=ndi.distance_transform_edt(~mat)>2.5; deep=ndi.distance_transform_edt(mat)>1.5; far,deep=M.inner(far),M.inner(deep)
        print(f"{k} judged on {o['l'][0]} (fitted on the others): likeness {np.corrcoef(ci.ravel(),pi.ravel())[0,1]:.4f}; swing of coarse {ci.std():.2f}, of what is left {ri.std():.2f}; in air {ri[far].std():.2f} (n {far.sum()}), in papyrus {ri[deep].std():.2f} (n {deep.sum()}); coarse itself in air {ci[far].std():.2f}")
        pw,rw,cr=M.power(ci),M.power(ri),M.cross(ci,pi); pp=M.power(pi); print('    band          ',*[f'{b[0]:>8s}' for b in M.BANDS]); print('    left / coarse ',*[f'{v:8.3f}' for v in rw.sum(0)/pw.sum(0)]); print('    likeness      ',*[f'{v:8.3f}' for v in cr.sum(0)/np.sqrt(pw.sum(0)*pp.sum(0))]); print('    coarse power  ',*[f'{v:8.2f}' for v in pw.mean(0)],'\n    left power    ',*[f'{v:8.2f}' for v in rw.mean(0)])
    a=M.solve([q[k]['N'] for q in D]); f=np.array([0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5]); print(k,'filter by wave (cycles a coarse px)',dict(zip(f.tolist(),M.gain(a,f).round(3).tolist())),'const',a[-1].round(1))
print(f'{time.time()-t:.0f}s')
