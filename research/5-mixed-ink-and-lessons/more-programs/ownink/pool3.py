"""pool3.py: which windows of 0139 lie on sheets the winner's net never learned, what they hold, how near they lie to each other and to the 29 judge windows of NT2. Names, meshes and the open packs' label files (OURREADER_W/labels); nothing is judged here"""
import json, os, numpy as np; from scipy.spatial import cKDTree as T
A='DISK/Prizes/atra9'; L='DISK/Prizes/OURREADER_W/labels'; GEO='LABS/TUNERS/data/geom'; C={'PLACE':23,'PLACE':24,'PLACE':34,'PLACE':36,'PLACE':37,'PLACE':38,'PLACE':47,'PLACE':49,'PLACE':51,'PLACE':53}
M={}; g=np.arange(16,1024,32); yy,xx=(a.ravel() for a in np.meshgrid(g,g,indexing='ij'))
def pts(n):
    s=n['seg']
    if s not in M: z=np.load(f'{GEO}/PHerc0139_{s}.npz'); M[s]=z['X'].astype('f4'),[int(v) for v in z['canvas']]
    X,c=M[s]; i=np.clip(((n['y0']+yy)*X.shape[0]/c[0]).astype(int),0,X.shape[0]-1); j=np.clip(((n['x0']+xx)*X.shape[1]/c[1]).astype(int),0,X.shape[1]-1); q=X[i,j]; return q[(q>0).all(-1)]
S=json.load(open('nt2/sides2.json')); J={tuple(q) for q in S['judge']}; LE={k:[tuple(q) for q in v if isinstance(q,list)] for k,v in S['learn'].items()}; te={q for v in LE.values() for q in v}; print({k:len(v) for k,v in LE.items()})
O={('y139'+w[5],w[6]) for w in json.load(open('calc/OPEN_WINDOWS.json'))}; allseg=sorted({n['seg'] for p in ('y139a','y139b','y139c','y139d') for n in json.load(open(f'{A}/{p}/names.json'))}); even={s for i,s in enumerate(allseg) if i%2==0}; R=[]; P=[]
for p in ('y139a','y139b','y139c','y139d','new139up'):
    N=json.load(open(f'{A}/{p}/names.json')); B=np.load(f'{L}/{p}_b.npy',mmap_mode='r'); z=np.load(f'{L}/{p}_p.npz'); m=np.bincount(z['mark_window'],minlength=len(N))
    for i,n in enumerate(N):
        if n['seg'] not in C: continue
        q=pts(n); b=np.asarray(B[i]); R.append(dict(p=p,i=i,seg=n['seg'],w=C[n['seg']],y0=n['y0'],x0=n['x0'],marks=int(m[i]),ink=int((b==1).sum()),bare=int((b==0).sum()),z=[int(q[:,2].min()),int(q[:,2].max())] if len(q) else None,judge=(p,i) in J,teach=(p,i) in te,even=n['seg'] in even,open=(p,i) in O)); P.append(q)
json.dump(R,open('pool3.json','w'))
def tab(t,f): r=[x for x in R if f(x)]; print(f'{t:44s} {len(r):4d} windows, marks {sum(x["marks"] for x in r):4d}, ink px {sum(x["ink"] for x in r)/1e6:.2f} M, windings',sorted({x['w'] for x in r}))
tab('all on the ten sheets',lambda x:1); [tab(p,lambda x,p=p:x['p']==p) for p in ('y139a','y139b','y139c','y139d','new139up')]; tab('old judge',lambda x:x['judge']); tab('old teaching',lambda x:x['teach']); tab('neither',lambda x:not x['judge'] and not x['teach']); tab('neither, some ink',lambda x:not x['judge'] and not x['teach'] and x['ink']>3000); tab('not old judge, some ink',lambda x:not x['judge'] and x['ink']>3000); tab('  of these on even sheets',lambda x:not x['judge'] and x['ink']>3000 and x['even'])
Jt=T(np.concatenate([P[k] for k,x in enumerate(R) if x['judge']])); d=[]
for k,x in enumerate(R):
    x['near']=float((Jt.query(P[k])[0]<12).mean()) if len(P[k]) else 1.; x['mind']=float(Jt.query(P[k])[0].min()) if len(P[k]) else 0.
json.dump(R,open('pool3.json','w')); tab('not judge, ink, under .05 on judge papyrus',lambda x:not x['judge'] and x['ink']>3000 and x['near']<.05); tab('  and 190 voxels off',lambda x:not x['judge'] and x['ink']>3000 and x['mind']>190); print('heights of old judge',min(x['z'][0] for x in R if x['judge']),'to',max(x['z'][1] for x in R if x['judge']))
