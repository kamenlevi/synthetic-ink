# copy of the checker's rows/base_check.py; it also writes BAD_ROWS.npy beside the plan
"""the checker: the test rules, point 5: every row of the known rolls by points: base_check.py PLAN.npy LIST.json [LOOK.npy ..]. 0139 against LIST_81a (teaching=True, 24) and 160 voxels off the twin's 24 squares by lot and T's eleven. Sums alone."""
import sys,json,os,numpy as np;sys.dont_write_bytecode=True;sys.path[:0]=['LABS/night/up/layered','LABS/night/up','LABS/lot/code','LABS/checks/work/ext2c/shut2'];import layered_b as B,cut,draw_tv as D;from near import far;from scipy import ndimage as ndi;from scipy.spatial import cKDTree
P=np.load(sys.argv[1]);J=json.load(open(sys.argv[2]));pools=J['pools'];R='DISK/Prizes/LOT/right/nets/0139_%s.npz'
S=json.load(open('LABS/lot/right/out/STEP_0139_1.json'))['counted'];S=[q if isinstance(q,str) else q['place'] for q in S];tw=[np.load(R%(s[5:] if s[:5]=='0139_' else s))['X'].reshape(-1,3) for s in S];tw=np.concatenate([x[np.isfinite(x).all(1)] for x in tw])
te=[]
for p in json.load(open('LABS/lot/in/PLACES_T.json'))['places']:
    if p['number'] in {f'T{i:02d}' for i in(*range(1,10),11,12)}: X,ok=D.load(p['mesh']);Y,_=cut.mesh_nodes(X,ok,float(p['row']),float(p['col']));Y=np.asarray(Y).reshape(-1,3);te.append(Y[np.isfinite(Y).all(1)])
print('twin squares',len(S),'T squares',len(te));TW,TE=cKDTree(tw),cKDTree(np.concatenate(te));g=np.unique(np.r_[0:128:16,127]);M={};BAD=[]
def rows(A,name):
    for j,p in enumerate(pools):
        a=A[A[:,0]==j];
        if not len(a): continue
        if '0139' not in p['roll']: print(name,p['name'],p['roll'],len(a),'rows: no closed set of this roll');continue
        N=json.load(open(os.path.dirname(p['v'])+'/names.json'));o=dict(rows=len(a),not_placed=0,windows_not_placed=set(),closed=0,twin=0,T=0,off_mesh=0);near=[]
        for w in np.unique(a[:,1]):
            q=N[w];b=a[a[:,1]==w]
            if q['seg'] not in M:
                try: M[q['seg']]=B.mesh('0139',q['seg'])
                except Exception as e: M[q['seg']]=None
            if M[q['seg']] is None: o['not_placed']+=len(b);o['windows_not_placed'].add(int(w));continue
            X,ok,u=M[q['seg']];u=np.broadcast_to(u,2);r=((q['y0']+b[:,2,None]+g)*u[0])/20;c=((q['x0']+b[:,3,None]+g)*u[1])/20;I=np.broadcast_to(r[:,:,None],(len(b),len(g),len(g)));K=np.broadcast_to(c[:,None,:],I.shape);k=(I>=0)&(K>=0)&(I<=ok.shape[0]-1)&(K<=ok.shape[1]-1);ii,kk=np.clip(np.rint(I).astype(int),0,ok.shape[0]-1),np.clip(np.rint(K).astype(int),0,ok.shape[1]-1);k=k&ok[ii,kk];G=np.stack([ndi.map_coordinates(np.where(ok,X[...,t],0),[I.ravel(),K.ravel()],order=0,mode='nearest') for t in range(3)],-1);kr=k.ravel();d=np.full(len(G),999.);G2=G[kr].astype(float)
            if len(G2): d[kr]=far(G2,'0139',teaching=True)[0]
            sh=(d.reshape(I.shape)<24).any((1,2));t1=np.full(len(G),999.);t2=t1.copy();t1[kr]=TW.query(G2,distance_upper_bound=200)[0];t2[kr]=TE.query(G2,distance_upper_bound=200)[0];o['closed']+=int(sh.sum());o['twin']+=int((t1.reshape(I.shape)<160).any((1,2)).sum());o['T']+=int((t2.reshape(I.shape)<160).any((1,2)).sum());o['off_mesh']+=int((k.mean((1,2))<.5).sum());BAD.extend(np.flatnonzero(A[:,0]==j)[a[:,1]==w][sh|(t1.reshape(I.shape)<160).any((1,2))|(t2.reshape(I.shape)<160).any((1,2))|(k.mean((1,2))<.5)].tolist())
        o['windows_not_placed']=len(o['windows_not_placed']);print(name,p['name'],o,flush=True)
rows(P,'PLAN');np.save(os.path.dirname(sys.argv[1])+'/BAD_ROWS.npy',np.array(sorted(BAD)));print('bad rows',len(BAD))
for f in sys.argv[3:]: rows(np.load(f),os.path.basename(f))
