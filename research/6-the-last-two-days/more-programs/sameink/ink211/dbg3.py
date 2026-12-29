import sys; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,tell3 as T,numpy as np,cv2; K,HO,S=L.K,L.HO,L.S; f4=np.float32; D=L.Donors('PLACE_A'); z=np.load(L.B+'t2_0.npz'); gz=np.load(L.B+'GROUND3.npz'); gr={k:gz[k] for k in gz.files}; r=[]; ro=lambda V,m:(lambda q:(q[0]))(rough(V,m))
def rough(V,m):
    V=V[:16]; V=np.concatenate([V,V[-1:]]); f=T.Q.face(V); F,g,ok=T.Q.planes(V,f); fz=np.where(ok,f,g); h=fz-L.G(fz,4.); return h[m&ok].std(),ok[m].mean()
for n in range(0,88,6):
    i,j=int(z['info'][n,0]),int(z['info'][n,1]); m=z['mask'][n]; ring=(cv2.dilate(m.astype(np.uint8),L.EL(20))>0)&~(cv2.dilate(m.astype(np.uint8),L.EL(6))>0); H,fh,ok=L.place(gr,j); c=np.s_[:,16:144,16:144]; A,ff,ok=L.prepared(gr,j,i,D); f0=HO.full(np.where(ok,fh,0),ok,9.); B=L.bend(H,f0,ok,ff)
    r.append([rough(z['real'][n],ring)[0],rough(H[c],ring)[0],rough(np.clip(B,1,255)[c],ring)[0],rough(np.clip(A,1,255)[c],ring)[0],rough(z['ours'][n],ring)[0],rough(z['real'][n],ring)[1],rough(H[c],ring)[1],rough(np.clip(A,1,255)[c],ring)[1]])
print('face roughness in the ring: real at home, host untouched, host bent, host refitted, final | share of face found real, host, refitted'); print(np.round(np.mean(r,0),2).tolist())
