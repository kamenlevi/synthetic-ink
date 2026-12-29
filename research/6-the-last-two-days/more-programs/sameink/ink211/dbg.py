import sys; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,numpy as np,cv2; K=L.K
z=np.load(L.B+'t1_0.npz'); D=L.Donors('PLACE_A'); r=[]
def en(V,f,m):
    P=K.sheet(np.concatenate([V,V[-1:]]) if len(V)==16 else V,f); b,_=L.bands(P); return np.array([[np.log((a[d][m]**2).mean()+.05) for d in (2,4,6,8,10)] for a in b])
for n in range(0,45,5):
    i=int(z['info'][n,0]); f=D.z['f'][i][16:144,16:144]; m=z['mask'][n]; inn=cv2.erode(m.astype(np.uint8),L.EL(4))>0; ring=(cv2.dilate(m.astype(np.uint8),L.EL(18))>0)&~(cv2.dilate(m.astype(np.uint8),L.EL(6))>0); bare=np.asarray(D.R[i])[16:144,16:144]==2; q={}
    for k,c in (('real',ring&bare),('ours',ring),('prep',ring)): c=c&(z[k][n]>0).all(0); q[k]=(en(z[k][n],f,inn),en(z[k][n],f,c))
    r.append([q['real'][0],q['real'][1],q['ours'][0],q['ours'][1],q['prep'][0],q['prep'][1]])
r=np.mean(r,0)
for nm,a in zip(('real in','real ring','ours in','ours ring','prep in','prep ring'),r): print(f'{nm:10s}',' | '.join(' '.join(f'{v:5.2f}' for v in b) for b in a))
i=int(z['info'][0,0]); print('E of the frame at depths -2,0,2,4,6',np.round(D.get(i)[4][:,[2,4,6,8,10]],2).tolist())
