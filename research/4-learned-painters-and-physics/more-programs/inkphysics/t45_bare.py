"""bare hosts for the second generator: patches of the open half that the labels call bare over 97 % and more, whole sheet, no black px, no real ink; fine scan 2.4 um with them"""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,pub,ink
W=json.load(open('out/OPEN_WINDOWS.json')); rng=np.random.default_rng(45); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; L=[]; cnt={}; o=rng.permutation(len(W))
for i in o:
    r=W[i]
    if cnt.get(r[0],0)>=9 or r[4]>5000: continue
    b=np.asarray(P.label(r[5],r[6])); V=v[r[5]][r[6]]; bl=np.asarray(V[8]==0); c=[]
    for y in range(24,1024-152+1,64):
        for x in range(24,1024-152+1,64):
            q=b[y-24:y+152,x-24:x+152]
            if (q==0).mean()>.97 and (q==1).sum()==0 and not bl[y-24:y+152,x-24:x+152].any(): c.append((y,x))
    rng.shuffle(c); k=0
    for y,x in c:
        f=ink.face(np.asarray(V[:,y:y+128,x:x+128]).astype(np.float32))
        if np.isfinite(f).mean()>.85: L.append((r[0],r[3],r[4],int(y),int(x),r[5],r[6],0.,1.,0.)); cnt[r[0]]=cnt.get(r[0],0)+1; k+=1
        if k==2: break
    if len(L)>=92: break
json.dump(L,open('out/BARE92.json','w')); t=time.time(); print(len(L),'patches from',len(cnt),'windings',flush=True)
for n,l in enumerate(L):
    P.get(l[0],int(l[1]),int(l[2]),int(l[3]),int(l[4]),kinds=('F2',))
    if n%5==0: print(n,l[0],f'{time.time()-t:.0f}s {pub.flush():.2f} GB',flush=True)
print('DONE')
