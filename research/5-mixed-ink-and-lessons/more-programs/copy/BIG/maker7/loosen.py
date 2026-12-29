"""loosen.py: WET PAPYRUS, MEASURED. Under real ink of PHerc 0139 the surface's fine height follows the fibres 2 and 3 px beneath it only .68 [.56, .80] as closely as on bare papyrus, while its roughness stays (lab mark, 453 strokes, recounted by the checker; mark/level.py, couple.py). Ink's water let go of the fibres that shaped the surface. Here that is done to bare papyrus: the height that the fibres beneath ask for is forecast (by wave and direction, weights learned on bare papyrus) and the share 'take' of it is slid away, column by column, inside the stroke. No matter is added or lost. take = .738 brings the coupling to .68.
  forecast(V, f, ok) -> layers, waves under about 24 px;  slid(V, D);  loosen(V, f, soft outline, take) -> new stack, new face"""
import os,numpy as np,cv2; cv2.setNumThreads(1); H=os.path.dirname(os.path.abspath(__file__)); CUTS=(16,11,7.5,5,3.5); SEC=2; SLOW=5.; TAKE=.738; _w=None; _b={}; g=lambda x,s:cv2.GaussianBlur(x.astype(np.float32),(0,0),s)
def weights():
    """[12 bands, 2 depths]: from lab mark's stored links of 74 bare pieces (read once, kept in out/LOOSE_W.npy)"""
    global _w
    if _w is None:
        F=f'{H}/LOOSE_W.npy'
        if not os.path.exists(F): Q=np.load('LABS/mark/LEVEL_fields.npz')['X'][:,0].mean(0); s=np.array([4,5]); np.save(F,np.stack([np.linalg.solve(q[np.ix_(s,s)]+1e-3*np.trace(q[np.ix_(s,s)])*np.eye(2),q[s,6]) for q in Q]))
        _w=np.load(F)
    return _w
def bins(h,w):
    if (h,w) not in _b: fy,fx=np.fft.fftfreq(h)[:,None],np.fft.rfftfreq(w)[None]; _b[h,w]=np.digitize(np.hypot(fy,fx),1/np.array(CUTS))*SEC+np.minimum((np.arctan2(np.abs(fx),np.abs(fy))/(np.pi/2)*SEC).astype(int),SEC-1)
    return _b[h,w]
def whole(f):
    """the face with its gaps filled from what lies around"""
    ok=np.isfinite(f); o=ok.astype(np.float32); return np.where(ok,np.nan_to_num(f),g(np.where(ok,np.nan_to_num(f),0),4.)/(g(o,4.)+1e-3)).astype(np.float32)
def forecast(V,f,side=1):
    f=whole(f); X=V.astype(np.float32); y,x=np.indices(f.shape); S=[]
    for u in (2.,3.): z=np.clip(f-side*u,0,len(V)-1.001); k=z.astype(int); a=z-k; p=(X[k,y,x]*(1-a)+X[k+1,y,x]*a).astype(np.float32); S.append(p-g(p,SLOW))
    h,w=f.shape; B=bins(h,w); W=weights(); q=np.fft.rfft2(np.stack(S)); return side*(np.fft.irfft2(q[0]*W[B,0]+q[1]*W[B,1],s=(h,w))/20).astype(np.float32)
def slid(V,D):
    """every column moved by D [y, x] layers (up = to higher layers), cubic between layers, ends held; px without data stay without"""
    X=V.astype(np.float32); n=len(V); z=np.arange(n,dtype=np.float32)[:,None,None]-D[None]; k=np.floor(z).astype(int); t=(z-k).astype(np.float32); y,x=np.indices(D.shape); a,b,c,d=(X[np.clip(k+i,0,n-1),y[None],x[None]] for i in (-1,0,1,2)); o=b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a))); hole=X[np.clip(np.rint(z).astype(int),0,n-1),y[None],x[None]]==0; return np.where(hole,0,np.clip(o,1,255)).astype(np.float32)
def loosen(V,f,o,take=TAKE,side=1,roll=None):
    """roll (dy, dx): CONTROL, the forecast moved aside, so that the slide is as strong but follows nothing"""
    p=np.clip(forecast(V,f,side),-1.5,1.5); p=np.roll(p,roll,(0,1)) if roll is not None else p; D=-take*np.clip(o,0,1)*p; D=np.where(np.abs(D)<1e-3,0,D).astype(np.float32); W=slid(V,D); return np.where(D[None]==0,V,W).astype(np.float32),f+D
