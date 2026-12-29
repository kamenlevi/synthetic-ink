""""""
import sys,os,json,time,hashlib; mode=sys.argv[1]; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,coarse24 as C,choose10 as C0,form3 as F,fineink as FI; from scipy import ndimage as ndi
H=C.H; D=f'{H}/big/SKIN27'; os.makedirs(D,exist_ok=True); say=lambda *a:print(*a,flush=True); f4=np.float32; gs=ndi.gaussian_filter
JS=[0,3,7,8,21,22,23,24,25,26,32,33,34,35,42,43,44,45,49,50,51,52,57,58,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,NN,80,82,83,84,85,86,88]
OUT=(8,51,66,67,69,86)          # the checker, 27 Dec 15:58:17: 2 to 22 voxels from 0139's six windings that stay out; their sums were made, but aren't used
def pair(j,LB):
    h=C0.Host(LB,j,np.ones((160,160),bool)); fs,good,_,_,_=h.f0; b=h.b; ok=np.isfinite(h.face); f=np.where(ok,h.face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/C.LP).astype(f4); kn=(gs(ok*1.,1.5)>.5)[None]; z=np.arange(h.RHO.shape[0],dtype=f4)[:,None,None]; top=C.FZ['top']/C.PX; a=C.X.slab(z,(lv+top-8/C.PX)[None],(lv+top)[None]); S=C.rail(h,a*(h.RHO-C.AIR)*kn,b)[:,8:168,8:168]; W=C.rail(h,a*kn,b)[:,8:168,8:168]; y,x=C.coarse_of(h,b); iy,ix=(np.clip(np.searchsorted(c,np.arange(8,168)),1,len(c)-1) for c in (y,x)); q=(gs(np.where(ok,lv,0),1.)/np.maximum(gs(ok*1.,1.),1e-3)+b[0]-54.)/C.LAY+13.5-6-h.sh[0]; Y=np.concatenate([C.planes(S,fs,C.UY),(q[np.ix_(iy,ix)]-fs)[None]]); full=np.abs(C.planes(W,fs,C.UY)).max(0); k=good&(full>.6*np.median(full[good]))&(np.abs(Y[-1])<2); k[:6]=k[-6:]=0; k[:,:6]=k[:,-6:]=0; return C.features(h.C[:,8:168,8:168],fs),Y.astype(f4),k
if mode=='part':
    LB=json.load(open(f'{H}/out/BARE92.json')); z=np.load(f'{H}/out/CLEAR0139.npz'); near=z['near_open']; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); at={(w[5],int(w[6])):i for i,w in enumerate(W)}; host=json.load(open(f'{H}/out/F20_hosts.json')); t=time.time()
    for j in JS:
        l=LB[j]; i=at[(l[5],int(l[6]))]; w=W[i]; y,x=int(l[1])+int(l[3])-int(w[3]),int(l[2])+int(l[4])-int(w[4]); assert near[i][max(y-24,0)//16:(y+200)//16+1,max(x-24,0)//16:(x+200)//16+1].sum()==0 and j not in host['choose']+host['test'],j
        if os.path.exists(f'{D}/{j}.npz'): continue
        try: x_,y_,ok=pair(j,LB)
        except Exception as e: say(f'patch {j} left out: {type(e).__name__} {str(e)[:80]}'); continue
        if ok.mean()<.4: say(f'patch {j} left out: face known on {ok.mean():.2f}'); continue
        i=np.flatnonzero(ok.ravel())[::2]; X=x_[i].astype(np.float64); Y=y_.reshape(len(y_),-1).T[i].astype(np.float64); np.savez(f'{D}/tmp.npz',XX=X.T@X,XY=X.T@Y,n=len(i),x=X[::9].astype(f4),y=Y[::9].astype(f4),w=str(F.WD.get(l[0]))); os.replace(f'{D}/tmp.npz',f'{D}/{j}.npz'); say(f'patch {j}  {time.time()-t:.0f}s, {time.process_time():.0f}s of processor')
    say('all patches')
if mode=='solve':
    old=np.load(f'{H}/out/COARSE24.npz'); lam=float(old['lam']); Z={j:dict(np.load(f'{D}/{j}.npz')) for j in JS if j not in OUT and os.path.exists(f'{D}/{j}.npz')}; ws=sorted({str(z['w']) for z in Z.values()}); XX=sum(z['XX'] for z in Z.values()); XY=sum(z['XY'] for z in Z.values()); E=[];T=[];EO=[]; Bo=np.concatenate([old['B'][:,:C.NY],old['B'][:,-2:-1]],1)
    for w in ws:
        o=[z for z in Z.values() if str(z['w'])==w]; B=C.solve(XX-sum(z['XX'] for z in o),XY-sum(z['XY'] for z in o),lam)
        for z in o: E.append(z['y']-z['x']@B); EO.append(z['y']-z['x']@Bo); T.append(z['y']-z['y'].mean(0))
    r=lambda e:1-(np.concatenate(e)**2).mean(0)/(np.concatenate(T)**2).mean(0); a=r(E); say(f'{len(Z)} clean patches, {len(ws)} windings, {sum(int(z["n"]) for z in Z.values())} px, held back {lam:g}. SHARE OF THE SKIN EXPLAINED ON WINDINGS LEFT OUT, depth -3 to 6: '+' '.join(f'{v:.2f}' for v in a[:C.NY])+f'; -2 to 3 together {a[1:7].mean():.3f} (the old rule on the same px, which it partly learned from: {r(EO)[1:7].mean():.3f}); level {a[-1]:.2f}, error {np.concatenate(E)[:,-1].std()*9.362:.1f} um'); B=C.solve(XX,XY,lam); f=f'{H}/plates/SKIN27.npz'; np.savez(f,B=B.astype(f4),lam=lam,patches=np.array(sorted(Z)),clean=True); say('md5',hashlib.md5(open(f,'rb').read()).hexdigest())
