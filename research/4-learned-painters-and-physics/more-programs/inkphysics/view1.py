import sys; sys.path.insert(0,'code'); import json,numpy as np,patch as P,os,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open('out/FIRST12.json'))[:int(sys.argv[1])]; n=len(S); fig,ax=plt.subplots(n,7,figsize=(28,4.1*n),squeeze=False)
for i,l in enumerate(S):
    f=f'big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_128.npz'
    if not os.path.exists(f): continue
    d=np.load(f); a,b,N,m=d['at']; C=d['C'].astype(float); lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-m:int(l[3])-m+N,int(l[4])-m:int(l[4])-m+N]
    def show(A,im,t,**k): A.imshow(im,cmap='gray',**k); A.set_title(t,fontsize=9); A.axis('off')
    show(ax[i,0],C[12:14].mean(0),f'C layers 12-13  {l[0]} {a},{b}'); show(ax[i,1],np.where(lab==255,.5,lab),'label (white ink, black bare)')
    F2,F1=d['F2'].astype(float),d['F1'].astype(float); show(ax[i,2],F2[48:61].mean(0),'F2 2.4um layers 48-60 mean'); show(ax[i,3],F1[51:65].mean(0),'F1 1.13um(L1) layers 51-64 mean')
    y=N//2; show(ax[i,4],np.kron(C[:,y-1:y+1].mean(1),np.ones((3,1))),f'C cross-section at row {y}',aspect='auto'); yy=F2.shape[1]//2; show(ax[i,5],F2[:,yy-2:yy+2].mean(1),'F2 cross-section',aspect='auto'); yy=F1.shape[1]//2; show(ax[i,6],F1[:,yy-2:yy+2].mean(1),'F1 cross-section',aspect='auto')
plt.tight_layout(); plt.savefig('out/view1.png',dpi=60)
