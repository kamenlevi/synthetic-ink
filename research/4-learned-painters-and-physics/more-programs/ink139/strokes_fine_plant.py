"""lab ink139 strokes_fine.py (the test page, C): go K N -> out/SF_K.npz; also the share of label px still on the label after the move"""
import sys,json; sys.path[:0]=['LABS/ink139/code','LABS/fine/code','LABS/learned/code']; import crops as Q, scroll as S; from prep import sdist; import numpy as np, cv2; from scipy import ndimage as ndi, fft as F; cv2.setNumThreads(1)
H=Q.HERE; ED=np.array([-99,-22,-16,-13,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,15,20,26,34]); NB=len(ED)-1; WC=(5,10,16,999); R=24; LG=((8,13),(4,10)); VER=Q.VER; NR=4
def bg(x,m,s=5):
    """bare-only background, sigma 40 px, on a grid 8 times coarser"""
    a=cv2.resize((x*m).astype(np.float32),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA); b=cv2.resize(m.astype(np.float32),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA); g=lambda z: cv2.GaussianBlur(z,(0,0),float(s)); return cv2.resize(g(a)/np.maximum(g(b),1e-3),x.shape[::-1],interpolation=cv2.INTER_LINEAR)
def cls(T,sd):
    """local half-width of the stroke at each px near it: the largest inside distance within reach"""
    d=np.where(T,-sd,0).astype(np.float32); hw=cv2.dilate(d,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))); _,lb=cv2.distanceTransformWithLabels((~T).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)          # each px takes the half-width of the label px nearest to it
    if not T.any(): return np.full(T.shape,-1)
    lut=np.zeros(lb.max()+1,np.float32); lut[lb[T]]=hw[T]; return np.digitize(lut[lb],WC)-1            # 0,1,2; -1 = thinner than 5
def strips(ms):
    """the 128 px strips closed in the pack's manifest: used nowhere (as in the painter lab's px.py)"""
    m=np.zeros((1024,1024),bool)
    for s in ms: m[slice(None,128) if 'N' in s else slice(-128,None) if 'S' in s else slice(None),slice(None,128) if 'W' in s else slice(-128,None) if 'E' in s else slice(None)]=True
    return m
def corr(X,T): return F.irfft2(F.rfft2(T,s=(1080,1080),workers=1)*np.conj(X),s=(1080,1080),workers=1)      # sum_p T(p+d) x(p): label moved by -d meets the matter
def scan(x,ok,T,near):
    """score[dy+R, dx+R]: label moved UP dy and LEFT dx"""
    X,O=F.rfft2(x*ok,s=(1080,1080)),F.rfft2(ok.astype(np.float32),s=(1080,1080)); r=[]
    for M in (T,near): a,b=corr(X,M.astype(np.float32)),corr(O,M.astype(np.float32)); i=np.arange(-R,R+1)%1080; r+=[a[np.ix_(i,i)],b[np.ix_(i,i)]]
    return np.array(r,np.float32)
def go(K,N):
    sh=Q.shifts(); MA={w['win']:w for w in json.load(open(f'{S.PK}/MANIFEST_V5.json'))['windows']}; SJ=json.load(open(f'{S.PK}/STORES.json'))['stores']; S.windows(); st={w:SJ[w] for w in sh}; L=sorted(st)[K::N]; O=[]
    for w in L:
        s=st[w]; v=S.rows(f'{S.PK}/sv_{s[0]}.npy')(s[1]); t,Pp=S.tp(s); ok=Pp&(v>0).all(0)&~strips(MA[w]['mask']); d=dict(LIE=(0,0),MOVED=tuple(sh[w]['move']),M88=(8,8)); d['WRONG']=(-d['MOVED'][0],-d['MOVED'][1]); g=np.random.default_rng([911391,sorted(st).index(w)]); T={k:Q.mv(t,*q,100) for k,q in d.items()}
        for j in range(NR): T[f'R{j}']=np.roll(T['MOVED'],tuple(int(g.choice([-1,1])*g.integers(150,400)) for _ in range(2)),(0,1))
        soft=np.any([T[k]>=64 for k in VER],0); bare=ok&~soft; raw=v.astype(np.float32); x=np.stack([(l-cv2.GaussianBlur(l,(0,0),2.))**2 for l in raw]); sig=[float(((T['LIE']>=128)&(T['MOVED']>=128)&ok).sum()),float(((T['LIE']>=128)&ok).sum())]; ins=cv2.GaussianBlur((T['MOVED']>=128).astype(np.float32),(0,0),1.); xp=x.copy()
        for l in range(8,13): q=raw[l]+.24*ins*(raw[l]-cv2.GaussianBlur(raw[l],(0,0),2.)); xp[l]=(q-cv2.GaussianBlur(q,(0,0),2.))**2
        ok&=cv2.erode((v>0).all(0).astype(np.uint8),np.ones((9,9),np.uint8))>0; T['PLANT']=T['MOVED']; P=np.zeros((len(T),3,NB,18)); C=np.zeros((4,NR+1,4,2*R+1,2*R+1),np.float32) if 0 else None; SC=[]
        for a,(k,tt) in enumerate(T.items()):
            m=tt>=128; sd=sdist(m) if m.any() else np.full(m.shape,999.); u=ok&~((tt>=64)&(tt<128)); 
            if k[0]=='R': u&=~soft
            c=cls(m,sd); b=np.digitize(sd,ED,right=True)-1; q=u&(c>=0)&(b>=0)&(b<NB); id_=(c*NB+b)[q]; P[a,...,17]=np.bincount(id_,minlength=3*NB).reshape(3,NB)
            for l in range(17): P[a,...,l]=np.bincount(id_,(xp if k=='PLANT' else x)[l][q],3*NB).reshape(3,NB)
        O.append((w,P,list(T),sig))
    np.savez(f'{H}/out/SFp_{K}.npz',win=np.array([o[0] for o in O]),P=np.array([o[1] for o in O]),sig=np.array([o[3] for o in O]),arms=np.array(O[0][2])); print(K,len(O),'windows')
if __name__=='__main__': go(int(sys.argv[2]),int(sys.argv[3]))
