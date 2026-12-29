"""bankcheck.py: every donor px against lab copy's masks and the packs, by its own reading of the names; a planted fault must be seen"""
import numpy as np, json; B='LABS/copy/BIG'; N='DISK/Prizes/OWNINK/BANK7'; D=np.load(f'{N}/D.npz'); V=np.load(f'{N}/V.npy',mmap_mode='r'); R=np.load(f'{N}/R.npy'); m={t:np.load(f'{B}/{f}.npz') for t,f in (('teach','DONOR'),('kept','KEPTDONOR'))}; m={t:{k:z[k] for k in z.files} for t,z in m.items()}; bad=0; out=0; lk={k:set(v) for k,v in json.load(open(f'{B}/BASE/LOOK_WINDOWS.json')).items()}; P={}
def cells(t,p,w,y,x): c=m[t][p][w]; return c[np.ix_(np.arange(y,y+160)//16, np.arange(x,x+160)//16)]
for i,(q,t) in enumerate(zip(D['win'],D['bank'])):
    p,w,y,x=q.split('|'); w,y,x=int(w),int(y),int(x); k=cells(t,p,w,y,x); v=np.asarray(V[i]); out+=int((v.any(0)&~k).sum()); assert not ((R[i]>0)&~v.all(0)).any()
    if i%60==0: g=np.load(f'DISK/Prizes/atra9/{p}/v.npy',mmap_mode='r')[w,:,y:y+160,x:x+160]; bad+=int((v[:,k]!=g[:,k]).sum()); l=np.load(f'DISK/Prizes/OURREADER_W/labels/{p}_b.npy',mmap_mode='r')[w,y:y+160,x:x+160]; bad+=int((l[R[i]==1]!=1).sum()+(l[R[i]==2]!=0).sum())
    P.setdefault(t,set()).add((p,w))
z=cells(*(lambda t,q:(t,q[0],int(q[1]),int(q[2]),int(q[3])))(str(D['bank'][0]),D['win'][0].split('|'))).copy(); z[:80]=False; print('planted: half a mask closed, px seen outside:', int((np.asarray(V[0]).any(0)&~z).sum())>0)
print(len(D['win']),'donors; px outside the allowed cells',out,'; wrong greys or labels in every 60th',bad,'; ink px a donor',np.percentile((R==1).sum((1,2)),[5,50,95]),'; both banks share windows',len(P['teach']&P['kept'])); 
