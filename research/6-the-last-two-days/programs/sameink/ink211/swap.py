""""""
import sys,os,time; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/sameink/ink211']; import lay11 as M,numpy as np,cv2; S_=M.S; L,M5,K,HO,dil,f4=M.L,M.M5,M.K,M.HO,M.dil,np.float32; M5.HR=0; B=os.environ.get('BANK',L.B); L.B=B; c=np.s_[16:144,16:144]; SH=(160,160); GAP=32; RING=12; GREYS=int(os.environ.get('GREYS',0)); PER=int(os.environ.get('PER',1)); dt=lambda m:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
PK={'PLACE_A_1':'PLACE_A_1','PLACE_A_3':'PLACE_A_3','PLACE_A':'PLACE_A','PLACE_B':'PLACE_B','PLACE_C':'line2judge','PLACE_D':'PLACE_Djudge'}
def ground(pl): z=np.load('DISK/Prizes/SAMEINK/B211/GROUND_'+PK[pl]+'.npz'); g={k:z[k] for k in z.files}; p=PK[pl].partition('_')[0]; g['V']=np.load(M.E0+p+'/v.npy',mmap_mode='r'); g['L']=np.load(M.E0+p+'/b0.npy',mmap_mode='r'); return g
def frames(pl,lo=.08,hi=.45):
    """every 160 px frame of the packs of place X that holds lo to hi ink (8 to 45 % for the pieces): (window, y, x) by 8 px"""
    p,_,ln=PK[pl].partition('_'); b=np.load(M.E0+p+'/b0.npy',mmap_mode='r'); nm=M.json.load(open(M.E0+p+'/names.json')); o=[]
    for w in range(len(b)):
        if ln and str(nm[w]['line'])!=ln: continue
        q=np.asarray(b[w]); f=lambda m:(lambda I:(I[160:,160:]-I[:-160,160:]-I[160:,:-160]+I[:-160,:-160])[::8,::8]/25600.)(np.pad(m.astype(np.float64).cumsum(0).cumsum(1),((1,0),(1,0)))); i=f(q==1); z=f(q==0); o+=[(w,8*int(y),8*int(x)) for y,x in np.argwhere((i>lo)&(i<hi)&(z>.25))]
    return np.array(o)
def put(A,v,dy,dx): return K.put(K.turn(A,v),dy,dx,SH,0)
def lay(b,v,dy,dx,m,W,ff,l0,E0):
    """piece b = (scan, its face, levels and grain of its bare papyrus) under outline m joined into W; ink and bare go through this one function"""
    X,f,lb,Eb=b; XX=put(X,v,dy,dx).astype(f4); fp=put(f,v,dy,dx); ok=(XX>0).all(0)&(fp>1); fp=HO.full(np.where(ok,fp,0),ok,5.); A=S_.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); A=L.refit(A,ff,lb,Eb,l0,E0) if GREYS else A; got=dil(m,RING+L.OUT+3)&ok; return L.edge(np.where(got[None],A,0).astype(f4),got,W,dil(m,RING)&ok,ff)
def make(tag,part,of,seed,pairs):
    t0=time.time(); D=L.Donors(None); pl=D.z['place'].astype(str); pc=D.z['piece'].astype(str); par=D.z['par']; r=np.random.default_rng([seed,part]); O={k:[] for k in ('ours','y','home','piece','info')}; miss=0
    for pr in pairs:
        X,Y=pr.split(':'); g=ground(Y); gx=ground(X); used={}; ub={}; fr_=frames(X); hf=frames(Y,.04,.25); hf0=frames(Y,-1.,.04); who=np.flatnonzero(np.char.startswith(pl,X)); R=np.stack([np.asarray(D.R[i]) for i in who])
        for n,j in [(n,int(j)) for _ in range(PER) for n,j in enumerate(who)]:
            if n%of!=part: continue
            Rj=R[n]; q=D.get(j)[5]; h=(Rj[c]==1).sum(); best=None
            w0=int(D.z['win'][j].split('|')[1]); own=np.flatnonzero(fr_[:,0]==w0); own=own if len(own)>20 else np.arange(len(fr_))
            for t in range(160):
                v=int(r.integers(4)); lim=16+t//4; dy,dx=(int(a) for a in r.integers(-lim,lim+1,2)); I=put((Rj==1).astype(np.uint8),v,dy,dx)>0
                if I[c].sum()<max(500,(.6 if t<100 else .4)*h): continue
                k3=int(r.integers(len(who))); s=put((R[k3]==1).astype(np.uint8),int(r.integers(4)),*(int(a) for a in r.integers(-60,61,2)))>0; s&=dt(~I)>=GAP; s[:14]=s[-14:]=False; s[:,:14]=s[:,-14:]=False; s=K.whole(s,500)
                if s[c].sum()<600: continue
                for u in range(16):          # a frame of the ink piece's own window first, later of any window of X; the least used blocks first
                    pool=own if u<10 else np.arange(len(fr_)); e=pool[r.integers(len(pool),size=8)]; key=lambda k:(int(fr_[k][0]),int(fr_[k][1])//64,int(fr_[k][2])//64); i2=int(e[int(np.argmin([ub.get(key(k),0) for k in e]))]); v2=int(r.integers(4)); w2,y2,x2=(int(k) for k in fr_[i2]); q2=np.asarray(gx['L'][w2][y2:y2+160,x2:x2+160]); H2=np.asarray(gx['V'][w2][:,y2:y2+160,x2:x2+160]); ok2=(H2>0).all(0); b2=(q2==0)&ok2&(dt(q2!=1)>8)
                    if K.turn(b2.astype(np.uint8),v2)[s].mean()<.97: continue
                    fr,kf=K.face(H2,8.)
                    if kf[b2].mean()<.5: continue
                    f2=K.smooth(fr,kf); lv2,E2=L.about(K.sheet(H2,f2),b2&kf); ub[key(i2)]=ub.get(key(i2),0)+1; best=(v,dy,dx,I,s,(np.asarray(H2),f2,lv2,E2),v2,(w2,y2,x2),b2); break
                if best: break
            if best is None: miss+=1; continue
            v,dy,dx,I,s,b2,v2,at2,ok_b=best; both=dil(I|s,RING+4); done=False
            lp=float(np.asarray(D.V[j])[4:10][:,Rj==2].mean()); cand=[]
            for t in range(700):          # a frame of Y whose bare papyrus lies under both pieces; of four such the one nearest in brightness, the less used blocks first
                h_=hf if t<450 and len(hf) else hf0; w,yy,xx=(int(q) for q in h_[int(r.integers(len(h_)))]);          # no room beside its own ink: a frame with hardly any
                lb=np.asarray(g['L'][w][yy:yy+160,xx:xx+160]); ok=np.asarray(g['ok'][w][yy:yy+160,xx:xx+160])
                if (lb[both]==1).any() or (lb[both]==0).mean()<.9 or (ok|~both).mean()<.999: continue
                H=np.asarray(g['V'][w][:,yy:yy+160,xx:xx+160]); fh=np.asarray(g['f'][w][yy:yy+160,xx:xx+160]); cand.append((abs(float(H[4:10][:,(lb==0)&ok].mean())-lp)+4.*used.get((w,yy//64,xx//64),0),len(cand),H,fh,ok,lb,w,yy,xx))
                if len(cand)>=4: break
            if cand: _,_,H,fh,ok,lb,w,yy,xx=min(cand); used[(w,yy//64,xx//64)]=used.get((w,yy//64,xx//64),0)+1; done=True
            if not done: miss+=1; continue
            ff=HO.full(np.where(ok&(fh>1),fh,0),ok&(fh>1),9.); P=K.sheet(H,ff); kk=ok&(lb==0); l0,E0=L.about(P,kk); W=np.where(ok[None],H,H[:,ok].mean(1)[:,None,None]).astype(f4); Xj,_,fj,lj,Ej,_=D.get(j); jobs=[((np.asarray(Xj),fj,lj,Ej),v,dy,dx,I),(b2,v2,0,0,s)]; qs=[None,None]
            for k in (0,1) if r.random()<.5 else (1,0): b,vv,d1,d2,m=jobs[k]; W,qs[k]=lay(b,vv,d1,d2,m,W,ff,l0,E0)
            y=np.full(SH,255,np.uint8); y[s&K.turn(ok_b.astype(np.uint8),v2).astype(bool)&(cv2.erode(qs[1].astype(np.uint8),M.EL(2))>0)]=0; y[I&(cv2.erode(qs[0].astype(np.uint8),M.EL(2))>0)]=1; y[~ok]=255; V=np.where(ok[None],np.clip(np.rint(W),1,255),0).astype(np.uint8)
            O['ours'].append(V[(slice(0,16),)+c]); O['y'].append(y[c]); O['piece'].append(pc[j]); O['info'].append((j,v,dy,dx,*at2,v2,w,yy,xx))
    np.savez(f'{B}{tag}_{part}.npz',ours=np.stack(O['ours']),y=np.stack(O['y']),piece=np.array(O['piece']),info=np.array(O['info'])); y=np.stack(O['y']); print(tag,part,len(y),'windows,',miss,'missed | ink',round(float((y==1).mean()),3),'bare',round(float((y==0).mean()),3),'| hosts',len(set(tuple(a[8:]) for a in O['info'])),'bare places',len(set(tuple(a[4:7]) for a in O['info'])),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': make(a_[1],int(a_[2]),int(a_[3]),int(a_[4]),a_[5:])
