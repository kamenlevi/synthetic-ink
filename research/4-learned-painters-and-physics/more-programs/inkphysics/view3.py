import sys; sys.path.insert(0,'code'); import pickle,numpy as np,mach as M,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=pickle.load(open('TMP','rb')); N=[M.normal(o['X'],o['C']) for o in D]; fig,ax=plt.subplots(len(D)*2,4,figsize=(20,5*len(D)*1.5),gridspec_kw={'height_ratios':[3,1]*len(D)})
for i,o in enumerate(D):
    a=M.solve([q for j,q in enumerate(N) if j!=i],1e-8); Pm=M.predict(o['X'],a); C=o['C']; R=C-Pm; l=10; r=88
    for j,(im,t,v) in enumerate(((C,'real coarse',(20,200)),(Pm,'predicted from the fine scans',(20,200)),(R,'left (+-25 grey)',(-25,25)),(o['F2'][0],'fine scan at 3 um blur',(0,200)))):
        ax[2*i,j].imshow(M.inner(im)[l],cmap='gray',vmin=v[0],vmax=v[1],interpolation='nearest'); ax[2*i,j].set_title(f"{t}, layer {l+3} {o['l'][0]}",fontsize=9); ax[2*i+1,j].imshow(im[:,r,10:-10],cmap='gray',vmin=v[0],vmax=v[1],aspect='auto',interpolation='nearest')
for q in ax.ravel(): q.axis('off')
plt.tight_layout(); plt.savefig('out/view3.png',dpi=50)
