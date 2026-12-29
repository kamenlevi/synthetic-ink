"""raw1.py: what do the raw frames of 0139 look like (HDF5 without a library: find the frame data by the file's size; frames are plain uint16 2208 x 1104)."""
import sys; sys.path.insert(0,'code'); import pub,numpy as np
D='PHerc0139/projections/PLACE/HA/SCROLLS_HEL_4.681um_113keV_1.2m_binmean_2_PHerc_0139_HA_0001'
for f in ('scan0003/det3_0000.h5','scan0004/det3_0040.h5'):
    h=pub.web(f'{D}/{f}','0-65535'); print(f,h[:8],len(h)); fr=2208*1104*2; print('header bytes if the frames close the file', 487573424-100*fr)
    a=np.frombuffer(h[:65536],np.uint16); nz=np.flatnonzero(a); print('first',a[:16],'offset where values look like pixels:',next((i*2 for i in range(0,len(a)-512,8) if a[i:i+512].min()>50),None))
print(pub.flush())
