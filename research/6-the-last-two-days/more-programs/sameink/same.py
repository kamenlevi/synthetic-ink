"""same.py: synthetic ink = REAL INK'S WHOLE COLUMNS laid into other bare papyrus, plus what is still missing. One bench for all recipes: real stroke in place, synthetic, paste without ink, and the untouched place."""
import os,sys,json,time; os.environ['OMP_NUM_THREADS']='1'; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); f4=np.float32; S='LABS/sameink'; sys.path[:0]=[S,'LABS/copy/BIG/maker7']; import measure as Q, maker7 as K
BP=os.environ.get('BASE','base'); BANK='DISK/Prizes/SAMEINK/BANK_CLEAN'; B=Q.B; POOL=['y139a','new139up','new0841a','new0009b','new0009b2']; ROLL=['0139','0139','0841','0009B','0009B']; N=160
G=lambda a,s:cv2.GaussianBlur(a.astype(f4),(0,0),s,borderType=cv2.BORDER_REFLECT)
def hosts(per=None,seed=0):
    """the stored bare places (mkhosts.py)"""
    z=np.load(S+'/run/hosts.npz'); V,W,R=z['V'],z['where'],z['roll']; return {k:[(V[i],str(W[i])) for i in np.flatnonzero(R==k)] for k in ('0139','0841','0009B')}
def slid(V,D,a=4):
    """every column moved up by D layers, with a long (Lanczos) kernel: keeps the fine skin sharp where a short one blurs it"""
    X=V.astype(f4); n=len(V); z=np.arange(n,dtype=f4)[:,None,None]-D[None]; k=np.floor(z).astype(int); t=(z-k).astype(f4); y,x=np.indices(D.shape); o=np.zeros_like(z); w=np.zeros_like(z)
    for i in range(1-a,a+1): u=t-i; c=np.sinc(u)*np.sinc(u/a); q=k+i; q=np.where(q<0,-q-1,q); q=np.where(q>=n,2*n-1-q,q); o+=c*X[np.clip(q,0,n-1),y[None],x[None]]; w+=c
    return o/w
def lay(H,X,fd,Rb,m,gain=1.,soft=1.6,shift=0.,lev='near'):
    """H host, X donor (17 layers), fd donor's smoothed face, Rb donor's bare px, m outline [h,w] -> the donor's whole columns under m, moved along the face, greys put right depth by depth from bare papyrus to bare papyrus"""
    f0,k0=K.face(H); fh=K.smooth(f0,k0); T=slid(X,(fh-fd+shift).astype(f4)); z=np.arange(17,dtype=f4)[:,None,None]; u=np.rint(fh[None]-z).astype(int)          # u > 0 below the face
    ring=(cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)); rh=(ring>4)&(ring<=40)&k0 if lev=='ring' else ring<=25; ud=np.rint(fd[None]-shift-z).astype(int); out=T.copy(); hv=H.astype(f4); dv=X.astype(f4)
    lh,ld={}, {}
    for d in range(-8,15):
        a=(u==d)&rh[None]; c=(ud==d)&Rb[None]
        if a.sum()>300: lh[d]=hv[a].mean()
        if c.sum()>300: ld[d]=dv[c].mean()
    ks=sorted(set(lh)&set(ld)); D=np.interp(np.clip(fh[None]-z,ks[0],ks[-1]),ks,[lh[d] for d in ks]).astype(f4); E=np.interp(np.clip(fh[None]-z,ks[0],ks[-1]),ks,[ld[d] for d in ks]).astype(f4)
    out=(T-E)*gain+D; v=np.clip(G(m,soft),0,1)[None]; v=np.where(v<.02,0,v); far=ring>10; v=np.where(far[None],0,v); W=v*out+(1-v)*hv; lo=np.stack([G(q,5.) for q in W]); W=np.where((v>.02)&(v<.98),W+(1/np.sqrt(v*v+(1-v)**2)-1)*(W-lo),W)
    return np.where(H>0,np.clip(np.rint(W),1,255),0).astype(np.uint8)
def rows(V,m,noring=None):
    r,_,_=Q.strokes(V,m,np.zeros_like(m) if noring is None else noring,(V>0).all(0)); return r
def props(r):
    D=Q.D; d=r[:,4:17]-r[:,17:30]; g=lambda a,b:np.nanmean(d[:,(D>=a)&(D<=b)],1); t=[np.log2(r[:,30+2*k]/r[:,31+2*k]) for k in range(4)]; return np.stack([g(1,3),g(-2,-1),g(-5,-3),g(-7,-6)]+t+[r[:,38]-r[:,39],r[:,40]*9.36,np.log2(r[:,41]/r[:,42]),r[:,3]*.00936],1)
NAMES=['above','under','deep','deepest','t1','t2','t3','t4','like','lift','rough','width']
def nature(V,k=None,f=None):
    """what a place is like: depth of the sheet, greys by depth, grain, run of the fibres"""
    if f is None: f0,k=K.face(V); f=K.smooth(f0,k)
    P=K.sheet(V,f); lv,sd=K.numbers(P,k); return np.r_[f[48:112,48:112].mean()/.8,lv/14./len(lv)**.5*1.,np.log(sd)/.2,K.fibres(P,k)/.2]
def base(roll,per,seed=1):
    """the places once and for all: donor stroke, bare place, a second bare place for the paste without ink; real and none are measured here"""
    f=f'{S}/run/{BP}-{roll}'; Z=np.load(BANK+'/D.npz'); z={k:Z[k] for k in Z.files}; V=np.load(BANK+'/V.npy',mmap_mode='r'); R=np.load(BANK+'/R.npy',mmap_mode='r'); Hs=hosts()[roll]; r=np.random.default_rng([seed,int(roll[:4])]); c=np.flatnonzero((z['bank']=='teach')&(z['roll']==roll)); r.shuffle(c); NH=np.stack([nature(h[0]) for h in Hs]) if BP!='base' else None; used={}; o={k:[] for k in ('real','none')}; A={k:[] for k in o}; J=[]; M=[]
    for i in np.tile(c,6):
        if len(J)>=per: break
        X=np.asarray(V[i]); a=np.asarray(R[i]); m=K.whole(a==1,600); m[:22]=m[-22:]=False; m[:,:22]=m[:,-22:]=False; m=K.whole(m,600); m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
        if m.sum()<900: continue
        pw='|'.join(z['win'][i].split('|')[:2])+'|'; hs=[k for k,h in enumerate(Hs) if not h[1].startswith(pw)]; h,p=(int(v) for v in r.choice(hs,2,False))
        if NH is not None: d=((NH[hs]-nature(X,a==2,z['f'][i]))**2).sum(1)+np.array([2.*used.get(k,0) for k in hs]); e=np.argsort(d); h=int(hs[e[0]]); p=int(hs[e[1]]); used[h]=used.get(h,0)+1
        H=Hs[h][0]; q=[rows(X,m,(a!=2)&~m),rows(H,m)]
        if any(v is None for v in q): continue
        for k,v,W in zip(o,q,(X,H)): o[k].append(np.c_[np.full(len(v),len(J)),v]); A[k].append(W[:16,16:144,16:144])
        J.append((int(i),h,p)); M.append(m)
    np.savez(f+'.npz',J=np.array(J),mask=np.stack(M),**{k:np.concatenate(v) for k,v in o.items()}); np.save(f+'_win.t.npy',np.concatenate([np.stack(A[k]) for k in o])); os.replace(f+'_win.t.npy',f+'_win.npy'); print('base',roll,len(J),flush=True)
def bench(tag,make,roll,part=0,parts=1):
    t0=time.time(); q=np.load(f'{S}/run/{BP}-{roll}.npz'); J,M=q['J'],q['mask']; Z=np.load(BANK+'/D.npz'); fz=Z['f']; V=np.load(BANK+'/V.npy',mmap_mode='r'); R=np.load(BANK+'/R.npy',mmap_mode='r'); Hs=hosts()[roll]; o={k:[] for k in ('synth','paste')}; A={k:[] for k in o}
    for n,((i,h,p),m) in enumerate(zip(J,M)):
        H,P=Hs[h][0],Hs[p][0]; X=np.asarray(V[i]); a=np.asarray(R[i]); fp,kp=K.face(P); r_=np.random.default_rng([9,n]); W=make(H,X,fz[i],a==2,(m,a),a==2,r_); T=make(H,P,K.smooth(fp,kp),kp,(m,None),np.ones_like(m),np.random.default_rng([8,n])) if not tag.startswith('q') else None
        for k,w in (('synth',W),('paste',T)) if not tag.startswith('q') else (('synth',W),):
            v=rows(w,m); 
            if v is not None: o[k].append(np.c_[np.full(len(v),n),v])
            A[k].append(w[:16,16:144,16:144])
    f=f'{S}/run/{tag}-{roll}'; np.savez(f+'.npz',**{k:np.concatenate(v) for k,v in o.items() if v}); np.save(f+'_win.t.npy',np.concatenate([np.stack(A[k]) for k in o if A[k]])); os.replace(f+'_win.t.npy',f+'_win.npy'); print(tag,roll,len(J),'places',round(time.time()-t0),'s',flush=True)
def score(tag):
    zs=[]; ys=[]; off=0; rl=[]
    def wait(f):
        t0=time.time()
        while not (os.path.exists(f+'_out.npy') and os.path.getmtime(f+'_out.npy')>os.path.getmtime(f+'_win.npy')) and time.time()-t0<100: time.sleep(1)
        return np.load(f+'_out.npy')
    for q in ('0139','0841','0009B'):
        w={}; b0=np.load(f'{S}/run/{BP}-{q}.npz'); t=np.load(f'{S}/run/{tag}-{q}.npz'); n=len(b0['mask']); w['mask']=b0['mask'][:,16:144,16:144]
        for k,a in (('real',b0),('none',b0),('synth',t),('paste',t if 'paste' in t.files else None)): w[k]=(a[k] if a is not None else t['synth']).copy(); w[k][:,0]+=off
        off+=n; rl+=[q]*n; zs.append(w); y0=wait(f'{S}/run/{BP}-{q}').reshape(2,n,96,96); y1=wait(f'{S}/run/{tag}-{q}').reshape(-1,n,96,96); ys.append(np.stack([y0[0],y1[0],y1[-1],y0[1]]))
    z={k:np.concatenate([w[k] for w in zs]) for k in zs[0]}; Y=np.concatenate(ys,1); n=len(z['mask']); z['roll']=np.array(rl); rl=z['roll']; c={k:props(z[k][:,1:]) for k in ('real','synth','paste','none')}; w={k:rl[z[k][:,0].astype(int)] for k in c}; print(f'{tag}: {n} places'); base={s:np.nanmean(c['none'][w['none']==s],0) for s in ('0139','0841','0009B')}
    E={k:np.array([np.nanmean(c[k][w[k]==s],0)-(base[s]*(np.arange(12)<11)) for s in base]) for k in ('real','synth','paste')}; print(' '*9,*(f'{a:>8s}' for a in NAMES))
    for k in E: print(f'{k:9s}',*(f'{v:8.2f}' for v in E[k].mean(0)))
    print('real, each scroll'); [print('   ',s,*(f'{v:8.2f}' for v in E['real'][j]),'| synth',*(f'{v:7.2f}' for v in E['synth'][j])) for j,s in enumerate(base)]
    m=z['mask'][:,16:112,16:112]; core=np.stack([cv2.erode(a.astype(np.uint8),np.ones((5,5),np.uint8))>0 for a in m]); from scipy.stats import rankdata
    def auc(a,b): a,b=a[np.isfinite(a)][::7],b[np.isfinite(b)][::7]; q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
    for s in ('all','0139','0841','0009B'):
        k=(rl==s) if s!='all' else np.ones(n,bool); q=core[k]; print('model',s,{a:round(float(auc(Y[j][k][q],Y[3][k][q])),3) for j,a in enumerate(('real','synth','paste'))},'middle answer on ink',{a:round(float(np.nanmedian(Y[j][k][q])),3) for j,a in enumerate(('real','synth','paste','none'))})
if __name__=='__main__':
    sys.modules['same']=sys.modules['__main__']
    if sys.argv[1]=='score': score(sys.argv[2])
    elif sys.argv[1]=='base': base(sys.argv[2],int(sys.argv[3]))
    else: import recipes; bench(sys.argv[1],recipes.R[sys.argv[2]],sys.argv[3])
