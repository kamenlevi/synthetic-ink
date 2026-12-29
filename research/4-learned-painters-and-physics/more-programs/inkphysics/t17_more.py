import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,pub
W=json.load(open('out/OPEN_WINDOWS.json')); used={(r[0],int(r[1]),int(r[2])) for r in json.load(open('out/FIRST12.json'))}; rng=np.random.default_rng(21); rng.shuffle(W); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; L=[]; cnt={}
for r in W:
    if r[7]<.03 or (r[0],r[3],r[4]) in used or cnt.get(r[0],0)>=1: continue
    b=np.asarray(P.label(r[5],r[6])); bl=np.asarray(v[r[5]][r[6]][8]==0); c=[]
    for y in range(24,1024-152+1,32):
        for x in range(24,1024-152+1,32):
            q=b[y:y+128,x:x+128]; a,e=(q==1).mean(),(q==0).mean()
            if .22<a<.5 and e>.3 and not bl[y-24:y+152,x-24:x+152].any(): c.append((r[0],r[3],r[4],y,x,r[5],r[6],float(a),float(e),0.))
    if c: L.append(c[int(rng.integers(len(c)))]); cnt[r[0]]=cnt.get(r[0],0)+1
    if len(L)==16: break
json.dump(L,open('out/MORE16.json','w')); t=time.time(); print(len(L),'patches')
for l in L: P.get(l[0],int(l[1]),int(l[2]),int(l[3]),int(l[4]),kinds=('F2',)); print(l[:5],f'{time.time()-t:.0f}s {pub.flush():.2f} GB',flush=True)
