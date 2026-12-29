import sys; sys.path.insert(0,'code'); import json,numpy as np,patch as P
R=json.load(open('out/OPEN_WINDOWS.json')); C=json.load(open('out/COVER_F1.json')); L=[]
v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}
for r,c in zip(R,C):
    if c<.99: continue
    b=np.asarray(P.label(r[5],r[6])); black=np.asarray(v[r[5]][r[6]][8]==0)
    for y in range(24,1024-128-24+1,64):
        for x in range(24,1024-128-24+1,64):
            q=b[y:y+128,x:x+128]; w=black[y-24:y+152,x-24:x+152].mean(); L.append((r[0],r[3],r[4],y,x,r[5],r[6],float((q==1).mean()),float((q==0).mean()),float(w)))
json.dump(L,open('out/PATCHES.json','w')); a=np.array([l[7:] for l in L]); print(len(L),'patches; ink>.25 & bare>.3 & no black:',int(((a[:,0]>.25)&(a[:,1]>.3)&(a[:,2]==0)).sum()))
