"""trait7.py cut | bet | (more follows) : WHAT DO THE NET'S FALSE FRIENDS HAVE IN COMMON? (PHerc 0139, windings the winner's FINAL net was never taught.) SPOTS, all inside the inner 96 px and of like size: FRIENDS (45, out/FALSE_FRIENDS_45.npz), STROKES (19, form3), QUIET bare papyrus (every other piece of big/SCAN4 whose answer stays under -.6 log odds everywhere, in a friend's outline by lot). Windows are split by lot into an OPEN and a LIST_aaf half before anything is measured; the shut half is not computed at all until a trait has a name.
cut   the fine pattern p [14 depths, 160, 160] (form3.flat: face half-way between the sheet's own peak and the dip beside it, so brightness can't move it; smoothed over 6 px) of every spot of the OPEN half -> big/TRAIT_open.npz
bet   the lead's bet: the net looks for papyrus that isn't there, a cover that hides the fibres beneath. FOUND AGAIN = how much of what the planes 3 to 6 px deep (28 to 56 um) foretell of the skin (planes -1 to 1) is really there: <skin, foretold> / <foretold, foretold>; foretold = the best linear guess wave by wave, learned on bare papyrus of 14 other windings (big/FORM3_S.npz). Bare papyrus gives 1; a cover gives less."""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,form4 as A,patch as P; from scipy import ndimage as ndi,fft as sf
H=F.H; f4=np.float32; say=F.say; N=F.N; U=F.U; SK=[int(np.flatnonzero(U==u)[0]) for u in (-1,0,1)]; BO=[int(np.flatnonzero(U==u)[0]) for u in (3,4,5,6)]
def spots():
    """-> list of (kind, window, y, x of the 160 px crop, outline [160,160]), kinds 0 quiet, 1 friend, 2 stroke; windows of the open half"""
    p=np.load(f'{H}/big/SCAN4_ANE.npz')['p']; at=np.load(f'{H}/big/SCAN4_AT.npz')['at']; g=A.lo(p); Q=np.load(f'{H}/out/FALSE_FRIENDS_45.npz'); fr={(int(a[1]),int(a[2]),int(a[3])):o for a,o in zip(Q['at'],Q['outline'])}; r=np.random.default_rng(60); lot=r.integers(0,len(Q['at']),len(at)); S=[]
    for i,a in enumerate(at):
        k=(int(a[1]),int(a[2]),int(a[3])); m=fr.get(k)
        if m is None:
            if ndi.gaussian_filter(g[i],1.5).max()>-.6: continue
            m=Q['outline'][lot[i]]; kind=0
        else: kind=1
        J=np.zeros((N,N),bool); J[32:128,32:128]=m; S.append((kind,int(a[1]),int(a[2])-16,int(a[3])-16,J))
    z=np.load(F.FI_)
    for a,m in zip(z['at'],z['m']): S.append((2,int(a[1]),int(a[2]),int(a[3]),m&A.BOX))
    w=sorted({s[1] for s in S}); rr=np.random.default_rng(71225); has=lambda k:[x for x in w if any(s[1]==x and s[0]==k for s in S)]; op=set()
    for grp in (has(1),[x for x in has(2) if x not in has(1)],[x for x in w if x not in has(1) and x not in has(2)]): g_=list(rr.permutation(grp)); op|=set(int(x) for x in g_[:(len(g_)+1)//2])
    return S,op
def cut(shut=False):
    S,op=spots(); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; t=time.time(); O=[];K=[];J=[]; use=[s for s in S if (s[1] in op)!=shut]; say(f'spots {[sum(s[0]==k for s in S) for k in (0,1,2)]} (quiet, friends, strokes); in this half {[sum(s[0]==k for s in use) for k in (0,1,2)]}, windows {len({s[1] for s in use})}')
    for kind,w,y,x,m in use:
        if min(y,x)<0 or max(y,x)>1024-N: continue
        V=np.asarray(v[W[w][5]][W[w][6]][:,y:y+N,x:x+N]); fs,g,p,s,odd=F.flat(V)
        m0=m; m=m&g          # only where the face is known; half of the spot and 500 px at least
        if m.sum()<max(500,.5*m0.sum()): continue
        O.append(np.where(g,p,0).astype(np.float16)); K.append((kind,w,y,x,int(m.sum()),int(m0.sum()))); J.append(m)
    f=f'{H}/big/TRAIT_{"shut" if shut else "open"}.npz'; np.savez(f,p=np.array(O),k=np.array(K),m=np.array(J)); say(f'{f}: {len(O)} spots, {[int((np.array(K)[:,0]==k).sum()) for k in (0,1,2)]}  {time.time()-t:.0f}s')
def guess():
    """the linear guess skin from body, wave by wave, from bare papyrus of 14 other windings -> K [N, N/2+1, 3, 4], share of the skin's power it explains there"""
    C=np.load(F.FS)['bare']; S=F.spec(C); a=S[...,SK,:][...,:,BO]; b=S[...,BO,:][...,:,BO]; tr=np.einsum('yxkk->yx',b).real/len(BO); K_=a@np.linalg.inv(b+(.02*tr.mean()+.02*tr)[...,None,None]*np.eye(len(BO))); ex=np.einsum('yxab,yxab->yx',K_,a.conj()).real; tot=np.einsum('yxkk->yx',S[...,SK,:][...,:,SK]).real; w=np.where(F.RR>=F.KMIN,1.,0); return np.where((F.RR>=F.KMIN)[...,None,None],K_,0),float((ex*w).sum()/(tot*w).sum())
def found(p,m,K_):
    B=sf.rfft2(p[BO].astype(f4)); hat=sf.irfft2(np.einsum('yxab,byx->ayx',K_,B),s=(N,N)); s=p[SK].astype(f4); i=F.er(m); a,b=hat[:,i],s[:,i]; return float((a*b).sum()/(a*a).sum()),float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
def auc(x,y): return float((np.asarray(x)[:,None]<np.asarray(y)[None]).mean()+.5*(np.asarray(x)[:,None]==np.asarray(y)[None]).mean())
def compare(v,k,w,nm,reps=4000):
    """friends and strokes against quiet spots: means, share of pairs in which the QUIET spot is higher; windows drawn again"""
    r=np.random.default_rng(1); ok=np.isfinite(v); v,k,w=v[ok],k[ok],w[ok]; u=np.unique(w); by=[np.flatnonzero(w==x) for x in u]; J=[np.concatenate([by[i] for i in r.integers(0,len(u),len(u))]) for _ in range(reps)]; o=[]; sd=v[k==0].std(ddof=1); t=f'{nm:34s} quiet {v[k==0].mean():+.3f} (spread {sd:.3f})'
    for c,cn in ((1,'friends'),(2,'strokes')):
        f=lambda j:((v[j][k[j]==c].mean()-v[j][k[j]==0].mean())/sd if (k[j]==c).any() and (k[j]==0).any() else np.nan); q=np.nanpercentile([f(j) for j in J],(2.5,97.5)); d=f(np.arange(len(v))); o.append((d,*q,auc(v[k==c],v[k==0]))); t+=f' | {cn} {v[k==c].mean():+.3f}: {d:+.2f} spreads [{q[0]:+.2f}, {q[1]:+.2f}], quiet higher in {o[-1][3]:.2f} of pairs'
    say(t); return o
def bet(half='open'):
    z=np.load(f'{H}/big/TRAIT_{half}.npz'); K_,ex=guess(); p,k,m=z['p'],z['k'],z['m']; R=np.array([found(p[i],m[i],K_) for i in range(len(p))]); say(f'the planes 3 to 6 px deep foretell {ex:.2f} of the skin\'s power on bare papyrus of other windings; spots quiet, friends, strokes: {[int((k[:,0]==c).sum()) for c in (0,1,2)]}'); compare(R[:,0],k[:,0],k[:,1],'FOUND AGAIN (bare papyrus: 1)'); compare(R[:,1],k[:,0],k[:,1],'likeness of skin and foretold')
if __name__=='__main__': dict(cut=cut,bet=bet)[sys.argv[1]]()
