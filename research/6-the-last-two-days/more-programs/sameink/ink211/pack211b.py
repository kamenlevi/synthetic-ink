"""pack211b.py NAME PLACE TAG [RING] : as pack211.py made, with the BARE HALF of the mend (the test rules point 3 b; the judge 19:14:44): in the same window a second outline keeps the main piece's OWN BARE columns of the teaching place untouched where they lie at home, joined to the fitted ground by the very cut that joins the ink, label 0. So 'untouched scan of this place' stands for ink and for bare alike."""
import sys,glob; sys.path[:0]=['LABS/sameink/ink211']; import lay3n as L,numpy as np,cv2; K,G,f4,EL=L.K,L.G,np.float32,L.EL; O='LABS/sameink/run/'; nm,p,tags=sys.argv[1:4]; ring=int(sys.argv[4]) if len(sys.argv)>4 else 20; D=L.Donors(p); r=np.random.default_rng(77); c=np.s_[16:144,16:144]; X=[];Y=[];P=[];A=[]
dt=lambda m:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
for t in tags.split('+'):
    for f in sorted(glob.glob(f'{L.B}{t}_[0-9].npz')):
        z=np.load(f); assert all(str(q).startswith(p) for q in z['place']),(f,set(z['place']))
        for k in range(len(z['mask'])):
            j=int(z['info'][k][0]); m=z['mask'][k]; V=z['ours'][k]; ok=(V>0).all(0); Xj,Rj,fj=D.get(j)[:3]; di,do=dt(m),dt(~m); y=np.where(di>=2,1,np.where(do<=ring,255,np.where(z['lab'][k]==0,0,255) if 'lab' in z.files else 0)); free=K.whole((Rj[c]==2)&(do>ring+4)&ok&(Xj[:,16:144,16:144]>0).all(0),350); a=0
            if free.sum()>=500:
                b=None
                for _ in range(12):          # a second outline: a smooth shape by lot, cut to where bare papyrus lies at home
                    q=G(r.normal(size=m.shape).astype(f4),float(r.uniform(7,12))); q=K.whole((q>np.quantile(q[free],r.uniform(.25,.6)))&free,350)
                    if 450<=q.sum()<=3500: b=q; break
                if b is not None:
                    ff=np.where(fj[c]>1,fj[c],fj[c][fj[c]>1].mean()).astype(f4); P0=np.concatenate([V,V[-1:]]).astype(f4); w,_=L.edge(Xj[(slice(None),)+c].astype(f4),(Xj[(slice(None),)+c]>0).all(0)&(dt(~b)<=8),P0,b,ff); V=np.where(ok[None],L.u8(w)[:16],0).astype(np.uint8); e=np.where(b,dt(b),dt(~b)); y=np.where((e<=2)&(y!=1),255,y); a=int(b.sum())
            X.append(V); Y.append(np.where((V>0).all(0),y,255).astype(np.uint8)); P.append(z['piece'][k]); A.append(a)
Y=np.stack(Y); np.savez(O+f'R211_{nm}.npz',x=np.stack(X),y=Y,piece=np.array(P),bare_kept=np.array(A)); A=np.array(A); print(nm,len(X),'windows, ink',round(float((Y==1).mean()),3),'bare',round(float((Y==0).mean()),3),'| with bare scan of this place kept:',int((A>0).sum()),'windows,',int(A[A>0].mean()) if (A>0).any() else 0,'px each')
