import sys; sys.path.insert(0,'code'); import json,numpy as np,reg as G,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open('out/FIRST12.json'))[:2]; G.STEP['F1']=2.258; SH={'PLACE':{'F2':(.032,.509,.357),'F1':(.088,-8.732,-8.733)},'PLACE':{'F2':(-.21,.413,.408),'F1':(-.049,-8.713,-8.769)}}
fig,ax=plt.subplots(4,3,figsize=(21,16))
for i,l in enumerate(S):
    d=np.load(f'big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_128.npz'); C=d['C'].astype(np.float32); r=88; lay=np.arange(0,28,.25)
    from scipy import ndimage as ndi
    ax[2*i,0].imshow(ndi.map_coordinates(C,np.meshgrid(lay,[r],np.arange(20,150,.25),indexing='ij'),order=1)[:,0],cmap='gray',aspect='auto'); ax[2*i,0].set_title('C 9.36')
    ax[2*i+1,0].imshow(C[13,40:140,40:140],cmap='gray'); ax[2*i+1,0].set_title('C layer 13')
    for j,k in enumerate(('F2','F1')):
        s=G.spline(d[k].astype(np.float32)); at=d['at']; p,q,mid=G.P.PX[k]; sh=SH[l[0]][k]; z=(lay-13.5+sh[0])*9.362/G.STEP[k]+mid; y=G.P.c2f(np.array([r])+at[0]+sh[1],k)-d[k+'at'][0]; x=G.P.c2f(np.arange(20,150,.25)+at[1]+sh[2],k)-d[k+'at'][1]
        ax[2*i,1+j].imshow(G.read(s,z,y,x)[:,0],cmap='gray',aspect='auto'); ax[2*i,1+j].set_title(k); z=(np.array([13.])-13.5+sh[0])*9.362/G.STEP[k]+mid; y=G.P.c2f(np.arange(40,140,.25)+at[0]+sh[1],k)-d[k+'at'][0]; x=G.P.c2f(np.arange(40,140,.25)+at[1]+sh[2],k)-d[k+'at'][1]; ax[2*i+1,1+j].imshow(G.read(s,z,y,x)[0],cmap='gray'); ax[2*i+1,1+j].set_title(k+' at layer 13')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig('out/view2.png',dpi=48)
