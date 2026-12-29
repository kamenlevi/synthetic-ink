"""under11.py PART OF : two things about real ink, measured without any net on the 887 crops. (1) DOES THE PAPYRUS RUN ON UNDER THE INK? Fibres cross a stroke's edge: how alike are the fine patterns of an ink px and a bare px 14 to 24 px apart along a fibre direction, against two ink px and two bare px at the same distance? share = c(ink, bare) / root(c(ink, ink) c(bare, bare)), by layer: 1 = the papyrus's own pattern runs on whole, 0 = ink's pattern has nothing of it. (2) THE EDGE: ink's grey by depth, projected on its own depth shape, by distance from the mark's edge (1 = as deep inside). Sums only."""
import sys; part,of=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']; sys.path[:0]=['LABS/painter11']; import paint11 as PA,shape11 as SH,numpy as np,cv2; f4=np.float32; S=PA.Styles(None); A={}; T=np.arange(-14,40,3); E={}; ks=np.arange(len(S.at))[part::of]
for k in ks:
    k=int(k); i=int(S.z['row'][k]); X=np.asarray(S.V[i]); R=np.asarray(S.R[i]); f=S.f[i]; full=(X>0).all(0)&(f>1); ff=PA.HO.full(np.where(full,f,0),full,5.); F=PA.S_.slid(np.where(full[None],X,X.mean((1,2),keepdims=True)).astype(f4),(PA.Z0-ff).astype(f4)); ink=(R==1)&full; bare=(R==2)&full; fine=F-np.stack([PA.G(a,PA.SIG) for a in F]); fine=np.clip(fine,-60,60); fi=np.where(ink,fine-fine[:,ink].mean(1)[:,None,None],0); fb=np.where(bare,fine-fine[:,bare].mean(1)[:,None,None],0); ro=S.ro[k]; q=A.setdefault(ro,np.zeros((4,17,2)))
    for d in (14,17,20,24):
        for ax in (1,2):
            a=[slice(None)]*3; b=[slice(None)]*3; a[ax]=slice(0,-d); b[ax]=slice(d,None); a,b=tuple(a),tuple(b); I0,I1,B0,B1=ink[a[1:]],ink[b[1:]],bare[a[1:]],bare[b[1:]]
            for n,(u,v,m) in enumerate(((fi[a],fi[b],I0&I1),(fb[a],fb[b],B0&B1),(fi[a],fb[b],I0&B1),(fb[a],fi[b],B0&I1))): q[n,:,0]+=(u*v*m).sum((1,2)); q[n,:,1]+=m.sum()
    t=np.where(ink,-PA.dt(ink),PA.dt(~ink)); far=bare&(t>34)
    if far.sum()>400 and (t<-8).sum()>200:
        b0=F[:,far].mean(1); s=F[:,t<-8].mean(1)-b0; n=(s*s).sum()
        if n>30: e=E.setdefault(ro,[]); e.append([float(((F[:,(t>=u)&(t<u+3)&full].mean(1)-b0)*s).sum()/n) if ((t>=u)&(t<u+3)&full).sum()>40 else np.nan for u in T])
np.savez(f'{PA.ST}under_{part}.npz',**{f'A_{r}':v for r,v in A.items()},**{f'E_{r}':np.array(v) for r,v in E.items()}); print(part,len(ks),'crops',flush=True)
