"""overlapNN.py: papyrus shared between the NN shut windows of new139up and every place the lessons come from (open windows of y139a to d; the 93 host patches), from the public meshes only (no scan value, no label). Same papyrus = the two sheets' faces within 3 voxels of each other. After the first skeptic's sk3.py. -> out/OVERLAPNN.json"""
import json,glob,os,sys,numpy as np,tifffile; from scipy.spatial import cKDTree
H='LABS/inkphysics'; M='DISK/LAB_SHEETS/dl0139/raw'; Q=json.load(open(f'{H}/out/UP_PLACES.json'))['shut']; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); B=json.load(open(f'{H}/out/BARE92.json')); wi={os.path.basename(f).split('_')[1]:int(os.path.basename(f).split('_')[0][1:]) for f in glob.glob(f'{M}/w*_*_x.tif')}
def mesh(seg):
    f=glob.glob(f'{M}/w*_{seg}_x.tif')[0]; X=np.stack([tifffile.imread(f.replace('_x.tif',f'_{c}.tif')).astype(np.float32) for c in 'xyz'],-1); ok=(X[...,0]>0)&(X[...,2]>0); n=np.cross(np.gradient(X,axis=1),np.gradient(X,axis=0)); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; e=ok.copy(); e[1:]&=ok[:-1]; e[:-1]&=ok[1:]; e[:,1:]&=ok[:,:-1]; e[:,:-1]&=ok[:,1:]; return X,n,e
need={wi[q[1]] for q in Q}; T={}
for s in sorted({w[0] for w in W}|{b[0] for b in B}):
    if min(abs(wi[s]-k) for k in need)>3: continue
    X,n,e=mesh(s); own=np.zeros(X.shape[:2],np.int8)
    for w in W:
        if w[0]==s: own[w[1]//20:(w[1]+1024)//20,w[2]//20:(w[2]+1024)//20]|=1
    for b in B:
        if b[0]==s: y,x=b[1]+b[3],b[2]+b[4]; own[(y-24)//20:(y+152)//20+1,(x-24)//20:(x+152)//20+1]|=2
    i=np.argwhere(e&(own>0)); T[s]=(cKDTree(X[i[:,0],i[:,1]]),X[i[:,0],i[:,1]],n[i[:,0],i[:,1]],own[i[:,0],i[:,1]]) if len(i) else None
out=[]; mem={}
for q in Q:
    s=q[1]
    if s not in mem: mem.clear(); mem[s]=mesh(s)
    X,n,e=mem[s]; sl=np.s_[q[3]//20:(q[3]+1024)//20,q[4]//20:(q[4]+1024)//20]; P=X[sl][e[sl]]; a=np.zeros(len(P),bool); h2=np.zeros(len(P),bool)
    for o,t in T.items():
        if t is None or abs(wi[o]-wi[s])>3 or not len(P): continue
        d,i=t[0].query(P,distance_upper_bound=40); g=np.isfinite(d); v=P[g]-t[1][i[g]]; h=np.abs((v*t[2][i[g]]).sum(-1)); lat=np.sqrt(np.maximum(d[g]**2-h**2,0)); k=np.zeros(len(P),bool); k[g]=(h<3)&(lat<20); w=np.zeros(len(P),np.int8); w[g]=t[3][i[g]]; a|=k&((w&1)>0); h2|=k&((w&2)>0)
    out.append([q[0],s,q[2],round(float(a.mean()),3) if len(P) else 0.,round(float(h2.mean()),3) if len(P) else 0.,q[5]])
json.dump(out,open(f'{H}/out/OVERLAPNN.json','w')); S=np.array([o[3:] for o in out]); print(len(out),'windows; with over .1 of their papyrus in an open labelled window:',int((S[:,0]>.1).sum()),' over .01:',int((S[:,0]>.01).sum()),'; in a host patch over .01:',int((S[:,1]>.01).sum()),'; over .1 of the canvas shared with a y139 window of the shut half:',int((S[:,2]>=.1).sum())); print([o for o in out if o[3]>.01 or o[4]>.01])
