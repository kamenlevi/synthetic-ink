import sys,time,json,importlib.util; H='LABS/inkphysics'; sys.path.insert(0,H+'/plates'); import numpy as np
def load(n): s=importlib.util.spec_from_file_location(n,f'{H}/plates/{n}.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O,Q=load('plates'),load('plates_new'); L=json.load(open(f'{H}/out/BARE92.json')); z=np.load(f'{H}/big/FORM3_IN.npz'); Ms=z['m']; big=[k for k in range(len(Ms)) if Ms[k].sum()>=1500]
for j,o in ((14,3),(48,7)):
    l=L[j]; V=np.load(f'{H}/big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_128.npz')['C'][6:23][:,8:168,8:168].copy(); J=Ms[big[o]]; t=time.process_time(); G0=O.ground(V); t0=time.process_time()-t; t=time.process_time(); G=Q.ground(V,mid=7.5); G9=Q.ground(V); t1=(time.process_time()-t)/2; print(f'patch {j}: ground {t0:.2f}s, {t1:.2f}s; faces with mid 7.5 and 9.5 the same on {(np.abs(G["fs"]-G9["fs"])<.3).mean():.3f}',flush=True)
    # one full plate over the whole outline, seen through the old and the new box: any difference is the box's
    r=[]
    for M in (O,Q):
        M.FORM=dict(M.FORM,share=(1.,1.),tex=0.); M.patches=lambda sh,P,share,rng,m:np.ones(sh,np.float32); M.cracks=lambda sh,L,rng:np.full(sh,99.,np.float32); t=time.process_time(); b,g,s,c=M.change(G,J&G['good'],np.random.default_rng(1)); r.append((b,s,c,time.process_time()-t))
    print(f'   change {r[0][3]:.2f}s, {r[1][3]:.2f}s; largest difference of a full plate {np.abs(r[0][1]-r[1][1]).max():.4f} of {r[0][1].max():.3f}, of the cover {np.abs(r[0][2]-r[1][2]).max():.3f}, in grey at density 100: {np.abs(100*(r[0][1]-r[1][1])+r[0][0]-r[1][0]).max():.2f}',flush=True)
