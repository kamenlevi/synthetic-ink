"""skin.py: THE LEARNED SKIN. What does ink do to the outer 20 um of papyrus, given the sheet beneath? Nothing about its form is guessed: a small net learns, from the 2.4 um scan of inked and bare places of the open half of PHerc 0139, to DRAW the skin (9 layers of 4.8 um, 19 um outside to 24 um inside the smooth face, px of 9.6 um: all the coarse scan can show) from the layers 23 to 55 um deep, which ink doesn't reach, a map 'ink here or not', and chance. Taught with the energy score (the drawn skins must be spread as the real ones are, tile by tile, at three sizes), no opponent net. The same chance and the same sheet with and without 'ink' = a stroke and its bare twin.
 skin.py data              stacks in smooth-face coordinates -> big/SKIN/d_<i>.npz (inked patches, and bare host patches)
 skin.py teach SEED MIN    -> big/SKIN/net_<seed>.pt (MIN minutes of processor time; goes on from a stored state)
 import: draw(net, deep, ink, seed) -> skin"""
import sys,os,json,time,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; from scipy import ndimage as ndi
H='LABS/inkphysics'; CA='TMP'; PX=2.399; US=np.arange(8,-10,-1); UD=-np.arange(11,25); NS,ND=len(US)//2,len(UD)//2          # layers from the smooth face, + = outside: skin +8..-9 (19 um out to 22 um in), sheet -11..-24 (26 to 58 um in); layers and px are then taken two by two
def two(a): a=(a[::2]+a[1::2])/2; h,w=a.shape[1]//2*2,a.shape[2]//2*2; return (a[:,:h:2,:w:2]+a[:,1:h:2,:w:2]+a[:,:h:2,1:w:2]+a[:,1:h:2,1:w:2])/4
def two2(m): h,w=m.shape[0]//2*2,m.shape[1]//2*2; return m[:h,:w].reshape(h//2,2,w//2,2).mean((1,3))
SM,SS=60.,45.
def smoothface(bot,ok): w=ndi.gaussian_filter(ok*1.,60)+1e-3; return ndi.gaussian_filter(np.where(ok,bot,0),60)/w
def read(V,fs,U):
    L=len(V); y,x=np.indices(fs.shape); o=np.zeros((len(U),)+fs.shape,np.float32)
    for i,u in enumerate(U): z=np.clip(fs+u,0,L-1.001); k=z.astype(int); o[i]=V[k,y,x]*(1-z+k)+V[k+1,y,x]*(z-k)
    return o
class Net(nn.Module):
    """deep 7 + ink 1 + chance 12 -> 36 channels, nine 3 x 3 steps (reach about 17 px = 160 um each way)"""
    def __init__(s,w=36,nz=12):
        super().__init__(); s.nz=nz; s.i=nn.Conv2d(ND+1+nz,w,3,padding=1); s.m=nn.ModuleList([nn.Conv2d(w+nz//3,w,3,padding=d,dilation=d) for d in (1,2,3,4,3,2,1)]); s.o=nn.Conv2d(w,NS,3,padding=1)
    def forward(s,deep,ink,z):
        x=s.i(torch.cat([deep,ink,z],1))
        for k,m in enumerate(s.m): x=x+m(torch.cat([F.silu(x),z[:,(4*k)%s.nz:(4*k)%s.nz+s.nz//3]],1))
        return s.o(F.silu(x))
def chance(n,h,w,nz=12,g=None):
    """a third each: white, 3 px, 10 px smooth"""
    z=torch.randn(n,nz,h,w,generator=g); q=nz//3
    for a,b,k in ((q,2*q,3),(2*q,3*q,10)): s=F.interpolate(torch.randn(n,b-a,h//k+3,w//k+3,generator=g),scale_factor=k,mode='bicubic')[:,:,:h,:w]; z[:,a:b]=s/s.std()
    return z
def score(y,a,b,ok):
    """energy score over tiles of 5 px at three sizes; ok = share of real papyrus"""
    L=0.
    for s,w in ((1,1.),(2,.8),(5,.6)):
        p=lambda t:F.avg_pool2d(t,s) if s>1 else t; Y,A,B,O=p(y),p(a),p(b),p(ok); k=5 if s<5 else 3; t=lambda u:F.avg_pool2d((u*u).sum(1,keepdim=True)*O,k,stride=k//2)/(F.avg_pool2d(O,k,stride=k//2)+1e-3); q=(F.avg_pool2d(O,k,stride=k//2)>.8).float(); r=lambda u:(torch.sqrt(t(u)+1e-4)*q).sum()/(q.sum()+1); L=L+w*(.5*r(Y-A)+.5*r(Y-B)-.5*r(A-B))
    return L
def lay(S,fs2,Lz):
    """a skin (or a change of one) [9,h,w] back on the 2.4 um layers of the scan: [Lz,h,w], px of 9.6 um; fades to nothing at both ends"""
    z=np.arange(Lz)[:,None,None]; q=(7.5-(z-fs2[None]))/2; a=np.clip(q,0,NS-1.001); k=a.astype(int); y,x=np.indices(fs2.shape); v=S[k,y[None],x[None]]*(1-a+k)+S[np.minimum(k+1,NS-1),y[None],x[None]]*(a-k); return (v*np.clip(q+1.2,0,1)*np.clip(NS-q+.2,0,1)).astype(np.float32)
def coarse(dF,at,fat,sh,N=176,layers=range(6,23)):
    """change of the 2.4 um scan's grey on that grid (its own sharpening taken back) -> change of the coarse stack"""
    from scipy import fft as sf; import kernel as KE,reg as G; q=8; D=np.pad(dF,((24,24),(q,q),(q,q))); s=[sf.next_fast_len(k,real=True) for k in D.shape]; f=[np.fft.fftfreq(s[0]),np.fft.fftfreq(s[1])/4,np.fft.rfftfreq(s[2])/4]; R=np.sqrt(f[0][:,None,None]**2+f[1][None,:,None]**2+f[2][None,None,:]**2).astype(np.float32); K=KE.unsharp(R)*KE.phase(R,2.399e-6,78.,.2197,1000.,KE.DB78)*np.exp(-2*np.pi**2*1.15**2*R*R); k=R*(9.362/PX); m=lambda v:np.sinc(np.minimum(np.abs(v)*4,.6)); T=np.where(k<.75,KE.Kc(k),0)/np.maximum(K,.25)/(m(f[1])[None,:,None]*m(f[2])[None,None,:]); Y=sf.irfftn(sf.rfftn(D,s,workers=1)*T.astype(np.float32),s,workers=1)[:D.shape[0],:D.shape[1],:D.shape[2]].astype(np.float32); z,y,x=G.coords(at,fat,'F2',sh,layers); iy=np.flatnonzero((y>-8)&(y<dF.shape[1]*4+7)); ix=np.flatnonzero((x>-8)&(x<dF.shape[2]*4+7)); out=np.zeros((len(list(layers)),N,N),np.float32); out[np.ix_(range(out.shape[0]),iy,ix)]=.944*G.read(G.spline(Y),z+24,(y[iy]-1.5)/4+q,(x[ix]-1.5)/4+q); return out
def data():
    os.makedirs(f'{H}/big/SKIN',exist_ok=True)
    for i,f in enumerate(sorted(glob.glob(f'{CA}/*.npz'))):
        g=f'{H}/big/SKIN/d_{i:02d}.npz'
        if os.path.exists(g): continue
        z=np.load(f); V=z['V'].astype(np.float32)/2; ok=np.isfinite(z['bot'])&(z['bot']<V.shape[0]-10)&(z['top']>4); fs=smoothface(z['bot'],ok); np.savez(g,S=((two(read(V,fs,US))-SM)/SS).astype(np.float16),D=((two(read(V,fs,UD))-SM)/SS).astype(np.float16),ok=two2(ok*1.)>.7,lab=np.where(two2((z['lab']==1)*1.)>.5,1,np.where(two2((z['lab']==0)*1.)>.9,0,2)).astype(np.int8),name=os.path.basename(f)); print(i,os.path.basename(f),'inked px',int((z['lab']==1).sum()),flush=True)
def teach(seed,minutes,hold=()):
    torch.manual_seed(seed); torch.set_num_threads(1); r=np.random.default_rng(seed); n=Net(); o=torch.optim.Adam(n.parameters(),lr=2e-3); st=f'{H}/big/SKIN/net_{seed}.pt'; it=0; Z=[np.load(f) for f in sorted(glob.glob(f'{H}/big/SKIN/d_*.npz'))]; Z=[{k:z[k] for k in ('S','D','ok','lab')} for i,z in enumerate(Z) if i not in hold]; t=time.process_time(); a=[]
    if os.path.exists(st): q=torch.load(st,weights_only=False); n.load_state_dict(q['n']); o.load_state_dict(q['o']); it=q['it']; r=np.random.default_rng([seed,it])
    P=[(np.argwhere(ndi.uniform_filter((z['lab']==1)*z['ok']*1.,30)>.45),np.argwhere(ndi.uniform_filter((z['lab']==0)*z['ok']*1.,30)>.7)) for z in Z]; w=np.array([[len(p) for p in q] for q in P],float); w=np.sqrt(w)/np.sqrt(w).sum(0); N=40
    while time.process_time()-t<60*minutes:
        X=[[],[],[],[]]
        for k in (0,0,0,1,1,1):
            i=r.choice(len(Z),p=w[:,k]); z=Z[i]; c=P[i][k][r.integers(len(P[i][k]))]; y,x=[int(np.clip(v-N//2,0,s-N)) for v,s in zip(c,z['ok'].shape)]; q=[z['S'][:,y:y+N,x:x+N],z['D'][:,y:y+N,x:x+N],(z['lab'][None,y:y+N,x:x+N]==1),(z['ok']&(z['lab']<2))[None,y:y+N,x:x+N]]; fl,fu=r.random(2)<.5; q=[v[:,::-1] if fu else v for v in q]; q=[v[:,:,::-1] if fl else v for v in q]; [X[j].append(np.asarray(v,np.float32)) for j,v in enumerate(q)]
        S,D,I,O=[torch.from_numpy(np.stack(v).copy()) for v in X]; A,B=n(D,I,chance(len(S),N,N)),n(D,I,chance(len(S),N,N)); L=score(S,A,B,O); o.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(n.parameters(),1.); o.step(); a.append(float(L)); it+=1
        for g in o.param_groups: g['lr']=2e-3*min(1,it/50)*(1. if it<2500 else .3 if it<5000 else .1)
        if it%250==0: print(it,'score %.4f'%np.mean(a[-250:]),f'{time.process_time()-t:.0f}s',flush=True); torch.save(dict(n=n.state_dict(),o=o.state_dict(),it=it),st)
    torch.save(dict(n=n.state_dict(),o=o.state_dict(),it=it),st); print('stored at',it)
def draw(n,D,ink,seed):
    """D [7,h,w] scaled sheet layers, ink [h,w] 0..1 -> skin [9,h,w] in grey, 9.6 um px, layers of 4.8 um from 18 um outside to 21 um inside the smooth face"""
    g=torch.Generator().manual_seed(seed); h,w=ink.shape
    with torch.inference_mode(): return n(torch.from_numpy(D[None].astype(np.float32)),torch.from_numpy(ink[None,None].astype(np.float32)),chance(1,h,w,g=g))[0].numpy()*SS+SM
if __name__=='__main__': data() if sys.argv[1]=='data' else teach(int(sys.argv[2]),float(sys.argv[3]))
