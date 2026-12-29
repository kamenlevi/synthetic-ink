"""form4_scan.py: bare papyrus of PHerc 0139 for ONE reading by the winner's FINAL net on the engine, to find its false friends (bare places it takes for ink). Open windows of the windings it was never taught (23, 34, 47, 51, 53); inner 96 px wholly labelled bare, 8 px and more off any ink, no hole; NOT in any square of Friday's filed test (the test page, big/LAY/IN_MARKS.npz); by lot, not overlapping, at most 12 a window. -> big/SCAN4_PACK.npz (v [n,16,128,128], scroll), big/SCAN4_AT.npz (winding, window in OPEN_WINDOWS.json, y, x of the 128 px crop)"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,hashlib,time,patch as P; from scipy import ndimage as ndi
H=P.H; WD=json.load(open(f'{H}/out/WIND.json')); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; z=np.load(f'{H}/big/LAY/IN_MARKS.npz',mmap_mode='r'); sq,win,yx=np.array(z['sq']),np.array(z['win']),np.array(z['yx']); box={}
for n in range(len(yx)): box.setdefault(str(win[np.flatnonzero(sq==n)[0]]),[]).append(yx[n]*16)
r=np.random.default_rng(4040); V=[];AT=[]; t=time.time()
for i in [i for i,w in enumerate(O) if WD.get(w[0]) in {23,34,47,51,53}]:
    w=O[i]; L=np.asarray(P.label(w[5],w[6])); bad=(L!=0)|(ndi.distance_transform_edt(L!=1)<8)
    for y,x in box.get(f'y139{w[5]}_{w[6]}',[]): bad[max(y,0):y+288,max(x,0):x+288]=True
    c=np.pad(np.cumsum(np.cumsum(bad.astype(np.int32),0),1),((1,0),(1,0))); s=c[96:,96:]-c[:-96,96:]-c[96:,:-96]+c[:-96,:-96]; Y,X=np.nonzero(s==0); k=(Y>=32)&(X>=32)&(Y<=1024-128)&(X<=1024-128); Y,X=Y[k],X[k]
    if not len(Y): continue
    got=[]; S=None
    for j in r.permutation(len(Y))[:4000]:
        y,x=int(Y[j]),int(X[j])
        if len(got)>=12: break
        if any(abs(y-a)<96 and abs(x-b)<96 for a,b in got): continue
        if S is None: S=np.asarray(v[w[5]][w[6]])
        q=S[:16,y-16:y+112,x-16:x+112]
        if (S[:,y-32:y+128,x-32:x+128].min(0)==0).any(): continue
        got.append((y,x)); V.append(q.copy()); AT.append((WD[w[0]],i,y-16,x-16))
V=np.array(V,np.uint8); AT=np.array(AT); f=f'{H}/big/SCAN4_PACK.npz'; np.savez(f,v=V,scroll=np.array('PHerc 0139')); np.savez(f'{H}/big/SCAN4_AT.npz',at=AT); print(V.shape,'windows',len(set(AT[:,1])),{int(a):int((AT[:,0]==a).sum()) for a in np.unique(AT[:,0])},f'{time.time()-t:.0f}s'); print(hashlib.md5(open(f,'rb').read()).hexdigest())
