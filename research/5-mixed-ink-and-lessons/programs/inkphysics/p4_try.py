"""p4_try.py SPEC.json NBLOCKS: DEVELOPMENT on Paris 4: other faces and films, 1 or more blocks a surface, same strokes; share of what its own real ink teaches the linear rule. SPEC: {name: [recipe changes to SPEC_R7, {kind: raw|half, drop, shift}]}"""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,ink,strokes as SK,face2 as F2,bench as BE,p4s_maps as PM,p4_learn as PL; import feat4 as F4; H=PM.H; sp=json.load(open(sys.argv[1])); nb=int(sys.argv[2]); base=json.load(open(f'{H}/out/SPEC_R7.json'))['stranger'][0]; tup=lambda p:{k:tuple(x) if isinstance(x,list) else x for k,x in p.items()}; t=time.time(); J=[j for s in range(8) for j in range(8*s,8*s+nb)]; B=[]
for j in J:
    z=np.load(f'{H}/big/D2/R7_P4_{j}.npz'); s=str(z['seg']); y,x=z['yx']; V=F4.block(F4.Cache(s,130),int(y),int(x))[:,32:-32,32:-32]; m,_=SK.lay(V.min(0)>0,np.random.default_rng([6,j]),want=.08*1024*1024); ok=PM.er(z['n']); c=ok&(z['full']>.9); c[:4]=c[-4:]=False; c[:,:4]=c[:,-4:]=False; B.append((j,V,m,ok,c,BE.smooth(BE.level(z['X'],ok,PL.s['sd']),ok)))
fc={}
def face(j,V,k):
    q=(j,k.get('kind','half'),k.get('drop',6.))
    if q not in fc: fc[q]=ink.face(V,70.) if q[1]=='raw' else F2.half(V,70.,drop=q[2])[0]
    return (fc[q]+k.get('shift',0.)).astype(np.float32)
for nm,(ch,k) in sp.items():
    d=[];h=[]
    for j,V,m,ok,c,Z in B:
        if not c.any(): continue
        f=face(j,V,k); h.append(np.nanmedian(f)); e,_,_=ink.change(V,m,tup(dict(base,thr=70.,K='p4',air=42.,**ch)),seed=j,f=f); Y,_=FE.raw(np.where(V>0,np.clip(V+e,1,255),0).astype(np.float32)); d.append((BE.smooth(BE.level(Y,ok,PL.s['sd']),ok)-Z)[c])
    v=np.concatenate(d).mean(0); print(f'{nm:34s} face at {np.mean(h):.1f}  teaches {PL.sh(v):.2f} of real | w3 {" ".join(f"{x:+.2f}" for x in v[6:12])} | like12 {" ".join(f"{x:+.2f}" for x in v[36:42])}  {time.time()-t:.0f}s',flush=True)
