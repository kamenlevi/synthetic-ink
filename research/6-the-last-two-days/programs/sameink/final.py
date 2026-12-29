"""final.py make ROLL TAG BANKPART SEED PER | final.py score TAG
One frozen recipe (home.py: papyrus fitted to the ink, ink untouched with its halo, joined without a seam). Arms: real at home, ours, bare papyrus laid the same way, the prepared place without ink, the untouched place."""
import sys,os,time; A_=sys.argv; sys.argv=['x']; import same as S,numpy as np,cv2,fit as F,home as HO; K,Q=S.K,S.Q; ARMS=('real','ours','paste','prep','none'); u8=lambda a:np.clip(np.rint(a),1,255).astype(np.uint8)
def halo(n,a,X,far=14): return n|((cv2.distanceTransform((~n).astype(np.uint8),cv2.DIST_L2,5)<=far)&(a!=2)&(X>0).all(0))
E=os.environ; FAR,LO,HI=int(E.get('FAR',14)),int(E.get('LO',3)),int(E.get('HI',10))
def ours(H,X,f,a,m): P0,ff=HO.bring(H,X,f,a==2); return u8(HO.join(P0,X,halo(F.allink(m,a),a,X,FAR),lo=LO,hi=HI,f=ff)[0]),P0,ff
def make(roll,tag,part,seed,per):
    t0=time.time(); Z=np.load(S.BANK+'/D.npz'); z={k:Z[k] for k in ('bank','roll','win','f')}; V=np.load(S.BANK+'/V.npy',mmap_mode='r'); R=np.load(S.BANK+'/R.npy',mmap_mode='r'); Hs=S.hosts()[roll]; r=np.random.default_rng([seed,int(roll[:4])]); c=np.flatnonzero((z['bank']==part)&(z['roll']==roll)); r.shuffle(c); W={k:[] for k in ARMS}; O={k:[] for k in ARMS}; M=[]; I=[]
    for i in np.tile(c,3 if len(c)<per*2 else 1):
        if len(M)>=per: break
        X=np.asarray(V[i]); a=np.asarray(R[i]); m=K.whole(a==1,600); m[:22]=m[-22:]=False; m[:,:22]=m[:,-22:]=False; m=K.whole(m,600); m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
        if m.sum()<900: continue
        pw='|'.join(z['win'][i].split('|')[:2])+'|'; hs=[k for k,h in enumerate(Hs) if not h[1].startswith(pw)]; h,p=(int(v) for v in r.choice(hs,2,False)); H=Hs[h][0]; w,P0,ff=ours(H,X,z['f'][i],a,m); P1,_=HO.bring(Hs[p][0],X,z['f'][i],a==2); pa=u8(HO.join(P0,u8(P1),halo(F.allink(m,a),a,X),f=ff)[0]); q=dict(real=X,ours=w,paste=pa,prep=u8(P0),none=H); rr={k:S.rows(v,m,(a!=2)&~m if k=='real' else None) for k,v in q.items()}
        if any(v is None for v in rr.values()): continue
        for k in ARMS: W[k].append(q[k][:16,16:144,16:144]); O[k].append(S.props(rr[k]).mean(0))
        M.append(m[16:144,16:144]); I.append((int(i),h,p))
    f=f'{S.S}/run/{tag}-{roll}'; np.savez(f+'.npz',mask=np.stack(M),info=np.array(I),**{k:np.stack(v) for k,v in O.items()}); np.save(f+'_win.t.npy',np.concatenate([np.stack(W[k]) for k in ARMS])); os.replace(f+'_win.t.npy',f+'_win.npy'); print(tag,roll,len(M),'places',round(time.time()-t0),'s',flush=True)
def score(tag):
    from scipy.stats import rankdata
    def auc(a,b): a,b=a[::5],b[::5]; q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
    Y={k:[] for k in ARMS}; O={k:[] for k in ARMS}; C=[]; rl=[]
    for q in ('0139','0841','0009B'):
        f=f'{S.S}/run/{tag}-{q}'; t=time.time()
        while not (os.path.exists(f+'_out.npy') and os.path.exists(f+'_win.npy') and os.path.getmtime(f+'_out.npy')>os.path.getmtime(f+'_win.npy')) and time.time()-t<110: time.sleep(1)
        z=np.load(f+'.npz'); n=len(z['mask']); y=np.load(f+'_out.npy').reshape(5,n,96,96); m=z['mask'][:,16:112,16:112]; C+=[cv2.erode(v.astype(np.uint8),np.ones((5,5),np.uint8))>0 for v in m]; rl+=[q]*n
        for j,k in enumerate(ARMS): Y[k]+=list(y[j]); O[k].append(z[k])
    rl=np.array(rl); n=len(rl); O={k:np.concatenate(v) for k,v in O.items()}; P={k:[y[c] for y,c in zip(Y[k],C)] for k in ARMS}; cat=lambda k,i:np.concatenate([P[k][j] for j in i]); r=np.random.default_rng(0); print(f'{tag}: {n} places')
    for ctl in ('none','prep'):
        for s in ('all','0139','0841','0009B'):
            i=np.arange(n) if s=='all' else np.flatnonzero(rl==s); v={k:auc(cat(k,i),cat(ctl,i)) for k in ('real','ours','paste')}; t=''
            if s=='all': b=[(lambda j:(auc(cat('real',j)[::4],cat(ctl,j)[::4]),auc(cat('ours',j)[::4],cat(ctl,j)[::4])))(r.choice(i,len(i))) for _ in range(120)]; b=np.array(b); d=b[:,1]-b[:,0]; t=f"  ours less real {v['ours']-v['real']:+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]"
            print('against the','untouched place ' if ctl=='none' else 'prepared place  ',f'{s:6s}',{k:round(float(x),3) for k,x in v.items()},t)
    print('middle answer',{k:round(float(np.median(cat(k,range(n)))),3) for k in ARMS}); g=np.arange(12)<11; print(' '*22,*(f'{a:>8s}' for a in S.NAMES))
    for nm,a,c in (('real - untouched','real','none'),('ours - prepared','ours','prep'),('laid bare - prepared','paste','prep')): d=np.stack([np.nanmean((O[a]-O[c]*g)[rl==s],0) for s in ('0139','0841','0009B')]).mean(0); e=np.nanstd(O[a]-O[c]*g,0)/n**.5; print(f'{nm:22s}',*(f'{v:8.2f}' for v in d)); print(f'{"   +-":22s}',*(f'{v:8.2f}' for v in e))
def quick(roll,tag,like):
    """only ours, on the places of an earlier test"""
    z=np.load(f'{S.S}/run/{like}-{roll}.npz'); f_=np.load(S.BANK+'/D.npz')['f']; V=np.load(S.BANK+'/V.npy',mmap_mode='r'); R=np.load(S.BANK+'/R.npy',mmap_mode='r'); Hs=S.hosts()[roll]; W=[]
    for (i,h,p) in z['info']:
        X=np.asarray(V[i]); a=np.asarray(R[i]); m=K.whole(a==1,600); m[:22]=m[-22:]=False; m[:,:22]=m[:,-22:]=False; m=K.whole(m,600); m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0; W.append(ours(Hs[h][0],X,f_[i],a,m)[0][:16,16:144,16:144])
    f=f'{S.S}/run/{tag}-{roll}'; np.save(f+'_win.t.npy',np.stack(W)); os.replace(f+'_win.t.npy',f+'_win.npy'); print(tag,roll,len(W),flush=True)
def qscore(tag,like):
    from scipy.stats import rankdata
    def auc(a,b): a,b=a[::5],b[::5]; q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
    A={k:[] for k in ('real','was','now','none')}; L=[]
    for q in ('0139','0841','0009B'):
        f=f'{S.S}/run/{tag}-{q}'; t=time.time()
        while not (os.path.exists(f+'_out.npy') and os.path.exists(f+'_win.npy') and os.path.getmtime(f+'_out.npy')>os.path.getmtime(f+'_win.npy')) and time.time()-t<110: time.sleep(1)
        z=np.load(f'{S.S}/run/{like}-{q}.npz'); n=len(z['mask']); c=np.stack([cv2.erode(v.astype(np.uint8),np.ones((5,5),np.uint8))>0 for v in z['mask'][:,16:112,16:112]]); y=np.load(f'{S.S}/run/{like}-{q}_out.npy').reshape(5,n,96,96); w=np.load(f+'_out.npy'); L.append({k:v[c] for k,v in dict(real=y[0],was=y[1],now=w,none=y[4]).items()})
    N=np.concatenate([l['none'] for l in L]); print(tag,{k:(round(float(auc(np.concatenate([l[k] for l in L]),N)),3),*(round(float(auc(l[k],l['none'])),3) for l in L),round(float(np.median(np.concatenate([l[k] for l in L]))),3)) for k in ('real','was','now')})
if __name__=='__main__' and A_[1]=='quick': quick(A_[2],A_[3],A_[4])
elif __name__=='__main__' and A_[1]=='qscore': qscore(A_[2],A_[3])
elif __name__=='__main__': make(A_[2],A_[3],A_[4],int(A_[5]),int(A_[6])) if A_[1]=='make' else score(A_[2])
