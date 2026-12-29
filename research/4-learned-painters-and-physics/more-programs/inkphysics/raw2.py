import sys; sys.path.insert(0,'code'); import pub,numpy as np
D='PHerc0139/projections/PLACE/HA/SCROLLS_HEL_4.681um_113keV_1.2m_binmean_2_PHerc_0139_HA_0001'
h=pub.web(f'{D}/scan0003/det3_0000.h5','39000-9999999'); a=np.frombuffer(h[:len(h)//2*2],np.uint16)
W=2208
# start: first long run of non-small values; check line period by likeness of neighbouring rows
z=np.flatnonzero(a[:4000]>50); print('first big values at byte',39000+2*z[:5],a[z[0]-4:z[0]+8]); 
for w in (2208,1104):
    b=a[z[0]:z[0]+w*400].reshape(400,w).astype(float); print(w,'row to row likeness',np.corrcoef(b[100],b[101])[0,1].round(3),'far rows',np.corrcoef(b[100],b[300])[0,1].round(3), 'mean',b.mean().round(1),'std',b.std().round(1))
print(pub.flush())
