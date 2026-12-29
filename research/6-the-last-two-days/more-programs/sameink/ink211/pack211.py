"""pack211.py own | made NAME PLACE TAG[+TAG] [RING] : food files run/R211_*.npz for reader211.py. own = the real strokes at home of PLACE_A, PLACE_A_1 (line 1), PLACE_A_3 (line 3), PLACE_B, labelled as the packs label them.
made = windows of rows TAG_*.npz of ONE place: ink 2 px or more inside the outline (lay9: only sure ink lies there), RING px round it open, papyrus beyond bare. No window without ink."""
import sys,glob; sys.path[:0]=['LABS/sameink/ink211']; import lay3n as L,numpy as np,cv2; O='LABS/sameink/run/'; c=np.s_[16:144,16:144]
if sys.argv[1]=='own':
    for p in ('PLACE_A','PLACE_A_1','PLACE_A_3','PLACE_B'):
        D=L.Donors(p); X=np.stack([np.asarray(D.V[i])[:16][(slice(None),)+c] for i in D.who]); R=np.stack([np.asarray(D.R[i])[c] for i in D.who]); np.savez(O+f'R211_own_{p}.npz',x=X,y=np.where(R==1,1,np.where(R==2,0,255)).astype(np.uint8),piece=D.z['piece'][D.who]); print('own',p,len(X),'crops',len(set(D.z['piece'][D.who])),'pieces, ink',round(float((R==1).mean()),3),'bare',round(float((R==2).mean()),3))
else:
    nm,p,tags=sys.argv[2:5]; ring=int(sys.argv[5]) if len(sys.argv)>5 else 20; X=[];Y=[];P=[]
    for t in tags.split('+'):
        for f in sorted(glob.glob(f'{L.B}{t}_[0-9].npz')):
            z=np.load(f); assert all(str(q).startswith(p) for q in z['place']),(f,set(z['place']))
            for k in range(len(z['mask'])): m=z['mask'][k]; V=z['ours'][k]; di,do=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); y=np.where(di>=2,1,np.where(do<=ring,255,0)); X.append(V); Y.append(np.where((V>0).all(0),y,255).astype(np.uint8)); P.append(z['piece'][k])
    np.savez(O+f'R211_{nm}.npz',x=np.stack(X),y=np.stack(Y),piece=np.array(P)); Y=np.stack(Y); print(nm,len(X),'windows, ink',round(float((Y==1).mean()),3),'bare',round(float((Y==0).mean()),3),'windows without bare px',int(((Y==0).sum((1,2))<200).sum()))
