"""place_part.py: how much of a real-taught pixel net's answer to REAL ink is the PLACE (shape of the sheet: thickness, relief, mass, holes, height)? On bare cells of 60 open windows its log odds are predicted from the 9 shape numbers of the cell and of its 3 x 3 surroundings (window means taken off, squares too); that rule, learned on bare cells of other windows, is then applied to inked cells."""
import sys; src=open('LABS/inkphysics/code/net_open.py').read().split("for name in sys.argv[1:]:")[0]; exec(src); from scipy import ndimage as ndi
D=[]
for q,i in enumerate(idx):
    f=f'{H}/big/G/{i}.npz'
    if not os.path.exists(f): continue
    g=np.load(f)['G'].astype(np.float64); a,b=Z[i]; ok=np.isfinite(g).all(-1); g=np.where(ok[...,None],g,0); w=ndi.uniform_filter(ok*1.,3)+1e-6; s=np.stack([ndi.uniform_filter(g[...,k],3)/w for k in range(g.shape[-1])],-1); X=np.concatenate([g,s],-1); a,b=a&ok,b&ok
    if a.sum()<20 or b.sum()<100: continue
    X=X-X[b].mean(0); D.append((q,X,a,b))
sd=np.concatenate([X[b] for _,X,a,b in D]).std(0)+1e-9; ex=lambda X:np.concatenate([np.clip(X/sd,-4,4),np.clip(X/sd,-4,4)**2],-1); print(len(D),'windows; shape of the sheet, ink less bare (spreads):',np.mean([(X[a]/sd).mean(0)[:9] for _,X,a,b in D],0).round(2).tolist())
for name in ('real_1','real_2','calc2_1','calc2_2'):
    M=np.load(f'{H}/big/N/open_{name}.npy'); T=[];Pp=[];r2=[]
    for k in range(5):
        tr=[d for j,d in enumerate(D) if j%5!=k]; te=[d for j,d in enumerate(D) if j%5==k]; A=np.concatenate([ex(X[b]) for _,X,a,b in tr]); y=np.concatenate([M[q][b]-M[q][b].mean() for q,X,a,b in tr]); mu=A.mean(0); w_=np.linalg.solve((A-mu).T@(A-mu)+300*np.eye(A.shape[1]),(A-mu).T@y)
        for q,X,a,b in te: pa,pb=ex(X[a])@w_,ex(X[b])@w_; T.append(M[q][a].mean()-M[q][b].mean()); Pp.append(pa.mean()-pb.mean()); r2.append(np.corrcoef(pb,M[q][b])[0,1])
    T,Pp=np.array(T),np.array(Pp); rng=np.random.default_rng(0); bs=[(lambda i:Pp[i].mean())(rng.integers(0,len(T),len(T))) for _ in range(2000)]; print(f'{name}: answer to real ink {T.mean():+.2f}; of it by the shape of the sheet {Pp.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}] = {Pp.mean()/T.mean():.0%}; the shape rule follows the net on bare papyrus with likeness {np.mean(r2):.2f}')
