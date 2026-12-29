"""look12.py STEP : the test rulesa36df3) + A1, sections 2 to 4: PAINTER 12, is it SEEN, NEW, VARIED? 'Calculated ink: real bare papyrus, changed the way ink changes papyrus; every stroke new.' Judges: the strangers of PHerc 0139 (LIST_4fb.json, ten windings), one look. Frozen painter only (frozen12/paint11.py 848e40c9).
 hosts           20 bare places a winding (windings 36 and 37 are all but closed for teaching and have none: eight windings, and every comparison below uses real ink of the same eight) out of the strangers' own windows (rules of hosts12.py; where these run out, places that are bare and open over the inner 128 px that anybody sees, no ink within 4 px of them; as many windows as there are) -> LOOK_HOSTS.npz, names for the checker. Geometry and labels only
 paint PART OF   a stroke on each: outline by lot from the teaching bank's label maps (never a stranger's), once with the fixed spread of strengths, once at dial 1 (same place, outline, kind of ink), and the same window by the same hand without ink -> LOOK_PART.npz
 windows         all windows for the engine (engine_srv.py, the winner's final net): spread, dial 1, no ink, and the 486 strangers at home -> run/look12_win.npy
 seen            P = painted ink px (less 2 px) against painted bare px of the same windows (20 px or more from any stroke); H = the strangers' real ink against real bare, the same two rules, at home. Windings drawn again, strokes in them drawn again, 400 times, 95 %. The word for dial 1 (the honest one) and for the spread. Beside it, no word: painted ink against the same px without ink
 varied          46 numbers a stroke (placeclue.py's feats, written off: grey, grain, roughness between layers by depth; mean over ink px less mean over bare px 20 px or more away), all painted ones (spread), 20 strangers a winding by lot. REACH by equal clouds: the real strokes of half the windings in the cloud of the painted ones on the other half, over the same with the real ones of the other half (20 a winding each), ten ways; beside it all in all. WIDTH: painted spread over real spread, middle of the 46
 new PART OF     100 painted strokes (13 a winding, the first 100), 100 strangers (ten a winding), 20 blind ones out of the bank (moved half a px, new greys, turned): a patch of 48 x 48 px with .6 ink or more, six layers round the face, what is finer than 6 px; best likeness r with the ink (.6 or more) of all 887 crops at every shift, eight turns and flips. PART = every OFth crop of the 887
 newword         the parts together and the word
 blind           the blind check alone (touches no painted stroke and no stranger)"""
import sys,os,json,glob,time,hashlib; a_=sys.argv[1:]; sys.argv=['x']; H='LABS/painter11/'; F12=H+'frozen12'; md5=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest(); assert md5(F12+'/paint11.py').startswith('848e40c9'); sys.path[:0]=[F12,'LABS/sameink/ink211','LABS/sameink']; import paint11 as PA,numpy as np,cv2; from scipy.stats import rankdata; from scipy import fft as SF
f4,K,G,S_,Z0,dt=np.float32,PA.K,PA.G,PA.S_,PA.Z0,PA.dt; BK='DISK/Prizes/SAMEINK/BANK_CLEAN/'; D='DISK/Prizes/PAINTER11/'; RUN='LABS/sameink/run/'; JF='LABS/checks/work/look0211/ink211/LIST_4fb.json'; assert md5(JF).startswith('501db639'); J=json.load(open(JF)); WD=np.array(J['winding']).astype(int); ROW=np.array(J['row']); U=np.unique(WD); t0=time.time(); c128=np.s_[16:144,16:144]
auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b])); sq=lambda m,n:cv2.erode(m.astype(np.uint8),np.ones((n,n),np.uint8))>0
def hosts():
    import same as S; A='DISK/Prizes/atra9'; T=np.load(S.B+'/TEACH.npz'); LS=np.load('LABS/real3b/LABELSCAN_0139.npz'); bx=lambda a,n:cv2.boxFilter(np.asarray(a,np.float64),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT); V={};B={}; o={q:[] for q in ('V','f','ok','win','winding')}
    for wd in U:
        L=sorted({(n.split('|')[0],int(n.split('|')[1])) for n,q in zip(J['win'],WD) if q==wd}); r=np.random.default_rng([344,int(wd)]); Q={}
        for p,w in L:
            if p not in V: V[p]=np.load(f'{A}/{p}/v.npy',mmap_mode='r'); B[p]=np.load(f'DISK/Prizes/OURREADER_W/labels/{p}_b.npy',mmap_mode='r')
            c=T[p][w]>0
            if p in LS.files and LS[p].shape==T[p].shape: c=c&(LS[p][w]>0)
            b=np.asarray(B[p][w]); op=np.repeat(np.repeat(c,16,0),16,1); at=lambda good:[tuple(int(v)*16 for v in q) for q in r.permutation(np.argwhere(good[80:945:16,80:945:16]))]; strict=(bx(op,160)>=159.9**2)&(bx(b==1,176)==0)&(bx(b==0,160)>.85*160*160); second=(bx(op,128)>=127.9**2)&(bx(b==1,136)==0)&(bx(b==0,128)>.85*128*128)&~strict; Q[p,w]=at(second)+at(strict)          # taken from the end: the strict places first
        n=0; took={k:[] for k in Q}
        while n<20 and any(Q.values()):
            for k in list(Q):
                while Q[k] and n<20:
                    y,x=Q[k].pop()
                    if any(abs(y-a)<96 and abs(x-q)<96 for a,q in took[k]): continue
                    X=np.asarray(V[k[0]][k[1]][:,y:y+160,x:x+160]); ok=X.min(0)>0
                    if ok.mean()<.995: continue
                    f,g=K.face(X); g&=ok
                    if g[24:136,24:136].mean()<.7: continue
                    for q,v in dict(V=X,f=K.smooth(f,g).astype(f4),ok=ok,win=f'{k[0]}|{k[1]}|{y}|{x}',winding=wd).items(): o[q].append(v)
                    took[k].append((y,x)); n+=1; break
        print('winding',int(wd),n,'bare places in',sum(bool(v) for v in took.values()),'of',len(L),'windows',flush=True)
    np.savez(D+'LOOK_HOSTS.npz',**{q:np.array(v) for q,v in o.items()}); json.dump(dict(win=o['win'],winding=[int(v) for v in o['winding']]),open(H+'LOOK_HOSTS.json','w')); print(len(o['win']),'places',round(time.time()-t0),'s, names',md5(H+'LOOK_HOSTS.json'))
def layout(r,lab):
    """as in food12.py: strokes as writing stands, a cut of a label map of the teaching bank with 8 to 40 % ink, none of it unsure"""
    for _ in range(400):
        w=int(r.integers(len(lab))); s=float(r.uniform(.87,1.15)); n=int(round(160*s)); y,x=(int(q) for q in r.integers(0,1024-n,2)); c=np.asarray(lab[w][y:y+n,x:x+n])
        if not .08<(c==1).mean()<.40 or (c==255).mean()>.5: continue
        m=cv2.resize((c==1).astype(f4),(160,160),interpolation=cv2.INTER_AREA)>.5; m=K.turn(m.astype(np.uint8),int(r.integers(4)))>0; m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
        if m[c128].mean()>.07: return m
def paint(part,of):
    z=np.load(D+'LOOK_HOSTS.npz'); V,F_,OK,wd,win=(z[k] for k in ('V','f','ok','winding','win')); lab=np.load('DISK/Prizes/SAMEINK/B139T/STR/b0.npy',mmap_mode='r'); ST=PA.Styles(None); o={k:[] for k in ('spread','one','none','m','ff','ok','winding','g')}; u8=lambda W,ok:np.where(ok[None],np.clip(np.rint(W),1,255),0).astype(np.uint8)
    OUT5=json.load(open('LABS/checks/work/ext2c/keep/P12_LOOK_OUT.json')); OUT5=[int(q) for q in next(v for v in OUT5.values() if isinstance(v,list) and v and isinstance(v[0],int))]; assert sorted(OUT5)==[51,60,61,68,102] and len(V)==155; N_=[n for n in range(len(V)) if n not in OUT5][part::of]          # the checker, 29 Dec 09:34: five places nearer than 24 dots to closed ground stay out, 150 are painted
    for n in N_:
        ok=OK[n]; X0=V[n].astype(f4); ff=PA.HO.full(np.where(ok&(F_[n]>1),F_[n],0),ok&(F_[n]>1),9.); X0=np.where(ok[None],X0,X0[:,ok].mean(1)[:,None,None]).astype(f4); m=layout(np.random.default_rng([344,n,1]),lab); g=float(np.exp(np.random.default_rng([344,n,2]).uniform(np.log(.7),np.log(3.5))))
        for k,d in (('spread',g),('one',1.)):
            r=np.random.default_rng([344,n,3]); si,sb=ST.draw_rel(r,X0,ff,ok,'0139',d,0.); W,B=PA.paint12(X0,ff,m,ok,si,sb['S'],r); o[k].append(u8(W,ok))
            if k=='spread': o['none'].append(u8(B,ok))
        [o[k].append(v) for k,v in dict(m=m,ff=ff,ok=ok,winding=wd[n],g=g).items()]
    np.savez(f'{D}LOOK_{part}.npz',**{k:np.array(v) for k,v in o.items()},n=np.array(N_)); print('part',part,len(o['g']),'strokes painted twice',round(time.time()-t0),'s',flush=True)
def painted():
    Z=[np.load(f) for f in sorted(glob.glob(D+'LOOK_[0-9].npz'))]; k=np.argsort(np.concatenate([z['n'] for z in Z])); return {q:np.concatenate([z[q] for z in Z])[k] for q in Z[0].files}
def home(): V=np.load(BK+'V.npy',mmap_mode='r'); R=np.load(BK+'R.npy',mmap_mode='r'); return np.stack([np.asarray(V[i])[(slice(0,16),)+c128] for i in ROW]),np.stack([np.asarray(R[i])[c128] for i in ROW])
def windows(): P=painted(); X=np.concatenate([P[k][(slice(None),slice(0,16))+c128] for k in ('spread','one','none')]+[home()[0]]); np.save(RUN+'look12_tmp.npy',X); os.replace(RUN+'look12_tmp.npy',RUN+'look12_win.npy'); print(len(X),'windows for the engine')
ink_=lambda m:sq(m,5); far_=lambda m:dt(~m)>=20
def seen():
    P=painted(); U=np.unique(P['winding'].astype(int)); hm=np.flatnonzero(np.isin(WD,U)); a=np.load(RUN+'look12_out.npy').astype(f4); n=len(P['g']); assert len(a)==3*n+len(ROW); i96=np.s_[16:112,16:112]; R=home()[1]; ok=np.isfinite(a); px=lambda k,m:(lambda v:v[np.isfinite(v)][::5])(a[k][m[i96]])
    M=[P['m'][k][c128] for k in range(n)]; O=[P['ok'][k][c128] for k in range(n)]; I={}; I['spread']=[(px(k,ink_(M[k])),px(k,far_(M[k])&O[k])) for k in range(n)]; I['one']=[(px(n+k,ink_(M[k])),px(n+k,far_(M[k])&O[k])) for k in range(n)]; I['H']=[(px(3*n+k,ink_(R[k]==1)),px(3*n+k,(R[k]==2)&far_(R[k]==1))) for k in range(len(ROW))]; I['same']=[(px(k,ink_(M[k])),px(2*n+k,ink_(M[k]))) for k in range(n)]
    s=lambda k,i:auc(np.concatenate([I[k][q][0] for q in i]),np.concatenate([I[k][q][1] for q in i])); w=P['winding'].astype(int); r=np.random.default_rng(344); at={q:np.flatnonzero(w==q) for q in U}; ah={q:np.flatnonzero(WD==q) for q in U}; T={k:[] for k in I}
    for _ in range(400):
        d=r.choice(U,len(U)); i=np.concatenate([r.choice(at[q],len(at[q])) for q in d]); h=np.concatenate([r.choice(ah[q],len(ah[q])) for q in d]); [T[k].append(s(k,h if k=='H' else i)) for k in I]
    v={k:s(k,hm if k=='H' else range(n)) for k in I}; ci=lambda x:tuple(float(q) for q in np.percentile(x,[2.5,97.5])); t=lambda x:'[%.3f, %.3f]'%ci(x); B={k:np.array(q) for k,q in T.items()}; print(n,'painted strokes,',len(hm),'strangers at home,',len(U),'windings; no finite answer:',int((~ok).sum()),'px'); print(f"H, real ink at home {v['H']:.3f} {t(B['H'])}")
    for k,l in (('one','DIAL 1, THE HONEST ONE'),('spread','THE FIXED SPREAD (.7 to 3.5)')): lo=ci(B[k])[0]; d=ci(B[k]-B['H']); print(f"{l}: P {v[k]:.3f} {t(B[k])} | P less H {v[k]-v['H']:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] | WORD:",'SEEN LIKE REAL INK, at most .05 less' if d[0]>-.05 else f"SEEN, BUT LESS CLEARLY: share {(v[k]-.5)/(v['H']-.5):.2f}" if lo>.60 else f"HARDLY SEEN (share {(v[k]-.5)/(v['H']-.5):.2f})")
    print(f"beside it, no word: painted ink (spread) against the same px of the same window without ink {v['same']:.3f} {t(B['same'])}")
bx7=lambda a:cv2.boxFilter(a,-1,(7,7),borderType=cv2.BORDER_REFLECT)
def feats(X,at): X=X.astype(f4); s=np.stack([G(a,1.2) for a in X]); e=np.stack([bx7(np.abs(a-G(a,1.))) for a in X]); d=np.stack([bx7(a) for a in np.abs(X[2:]-2*X[1:-1]+X[:-2])]); return np.concatenate([s,e,d]).reshape(46,-1)[:,at].T          # placeclue.py 1c234838, written off
def numbers(X,ink,bare): a,b=np.flatnonzero(ink.ravel()),np.flatnonzero(bare.ravel()); return feats(X,a).mean(0)-feats(X,b).mean(0) if len(a)>=150 and len(b)>=150 else None
def inside(A,B): d=np.sqrt(((A[:,None]-B[None])**2).sum(-1)); e=np.sqrt(((B[:,None]-B[None])**2).sum(-1)); r5=np.sort(e,1)[:,5]; return float((d<r5[None]).any(1).mean())          # nearer to some b than b's own fifth neighbour
def reach(Q,wq,R,wr):
    """ten ways: half the windings' real strokes in the painted ones of the other half; the same in the real ones of the other half"""
    g=np.random.default_rng(3440); p,c=[],[]; U=np.unique(wq)
    for _ in range(10): h=set(g.permutation(U)[:len(U)//2].tolist()); a=np.array([q in h for q in wr]); b=np.array([q not in h for q in wq]); c.append(inside(R[a],R[~a])); p.append(inside(R[a],Q[b]))
    return float(np.mean(p)),float(np.mean(c))
def varied():
    P=painted(); X,R=home(); g=np.random.default_rng(34); q=[numbers(P['spread'][k][(slice(0,16),)+c128],ink_(P['m'][k][c128]),far_(P['m'][k][c128])&P['ok'][k][c128]) for k in range(len(P['g']))]; h=[numbers(X[k],ink_(R[k]==1),(R[k]==2)&far_(R[k]==1)) for k in range(len(X))]; i=np.array([k for k,v in enumerate(q) if v is not None]); Q=np.stack([q[k] for k in i]); wq=P['winding'][i].astype(int); j=np.concatenate([g.permutation([k for k in np.flatnonzero(WD==u) if h[k] is not None])[:20] for u in np.unique(wq)]); R_=np.stack([h[k] for k in j]); wr=WD[j]; mu,sd=np.median(R_,0),R_.std(0)+1e-6; Q,R_=(Q-mu)/sd,(R_-mu)/sd; p,c=reach(Q,wq,R_,wr); wide=float(np.median(Q.std(0))); share=p/c; print(len(Q),'painted,',len(R_),'real strokes, 46 numbers each'); print(f'REACH: {p:.3f} of the real strokes lie inside the painted cloud, {c:.3f} inside a cloud of other real ones: {share:.2f} of the ceiling (equal numbers, windings apart, ten ways) | all in all: {inside(R_,Q):.3f}'); print(f'WIDTH {wide:.2f} of the real spread (middle of 46; a quarter below {np.percentile(Q.std(0),25):.2f}, a quarter above {np.percentile(Q.std(0),75):.2f}) | middle of the painted ones off the real middle by {np.median(np.abs(np.median(Q,0))):.2f} real spreads'); print('WORD:','VARIED' if share>=.8 and .7<=wide<=1.5 else 'MORE VARIED THAN REAL INK' if share>=.8 and wide>1.5 else 'TOO MUCH ALIKE')
TURN=[(lambda a,k=k,f=f:np.rot90(a[:,:,::-1] if f else a,k,(1,2))) for f in (0,1) for k in range(4)]; NP=48
def fine(X,ff,ok): X=X.astype(f4); X=np.where(ok[None],X,X[:,ok].mean(1)[:,None,None]); F=S_.slid(X.astype(f4),(Z0-ff).astype(f4))[7:13]; F=F-np.stack([G(a,6.) for a in F]); F[:,~ok]=0; return F.astype(f4)
def crop_(i,V,R,f): X=np.asarray(V[i]); ok=(X>0).all(0)&(f[i]>1); return X,PA.HO.full(np.where(ok,f[i],0),ok,9.),ok,np.asarray(R[i])==1
corner=lambda m:cv2.boxFilter(m.astype(f4),-1,(NP,NP),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:160-NP+1,:160-NP+1]          # share in the patch whose upper left px this is
def patch(F,ink,ok,r):
    at=np.argwhere((corner(ink)>=.6)&(corner(ok)>=.98))
    if not len(at): return None
    y,x=at[int(r.integers(len(at)))]; return F[:,y:y+NP,x:x+NP].copy()
def patches(which):
    V=np.load(BK+'V.npy',mmap_mode='r'); R=np.load(BK+'R.npy',mmap_mode='r'); f=np.load(BK+'D.npz')['f']; row=np.concatenate([np.load(q)['row'] for q in sorted(glob.glob(D+'stats_[0-9].npz'))]); o=[]
    r=np.random.default_rng([344,9]); n=0
    for i in r.permutation(len(row)):          # the blind ones: out of the bank, moved half a px, other greys, turned
        if n==20: break
        X,ff,ok,ink=crop_(row[i],V,R,f); M=np.float32([[1,0,.5],[0,1,.5]]); w=lambda a:cv2.warpAffine(a.astype(f4),M,(160,160),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); Y=np.stack([w(a) for a in np.where(ok[None],X,X[:,ok].mean(1)[:,None,None])]); m_=Y.mean((1,2),keepdims=True); Y=(Y-m_)*float(r.uniform(.7,1.4))+m_+float(r.uniform(-15,15)); p=patch(fine(Y,w(ff),w(ok)>.99),w(ink)>.5,w(ok)>.99,r)
        if p is not None: o.append(('blind',int(i),TURN[int(r.integers(8))](p).copy())); n+=1
    if which=='all':
        P=painted(); r=np.random.default_rng([344,10]); np_=0
        for u in U:
            n=0
            for k in r.permutation(np.flatnonzero(P['winding']==u)):
                p=patch(fine(P['spread'][k],P['ff'][k],P['ok'][k]),P['m'][k],P['ok'][k],r) if n<13 and np_<100 else None
                if p is not None: o.append(('painted',int(k),p)); n+=1; np_+=1
            n=0
            for k in r.permutation(np.flatnonzero(WD==u)):
                if n==10: break
                X,ff,ok,ink=crop_(ROW[k],V,R,f); p=patch(fine(X,ff,ok),ink,ok,r)
                if p is not None: o.append(('real',int(k),p)); n+=1
    return o,row,V,R,f
def new(part,of,which='all'):
    o,row,V,R,f=patches(which); I=np.arange(len(row))[part::of]; Fh=np.empty((len(I),6,160,81),np.complex64); E=np.empty((len(I),113,113),f4); ok_=np.empty((len(I),113,113),bool)
    for n,i in enumerate(I): X,ff,ok,ink=crop_(row[i],V,R,f); F=fine(X,ff,ok); Fh[n]=SF.rfft2(F,axes=(1,2)); E[n]=corner((F**2).sum(0))*NP*NP; ok_[n]=(corner(ink)>=.6)&(corner(ok)>=.98)
    E=np.sqrt(np.maximum(E,1e-3)); print('part',part,len(I),'crops ready',round(time.time()-t0),'s',flush=True); B=[]
    for a,(k,i,p) in enumerate(o):
        b=(-1.,-1); e=np.sqrt((p**2).sum())
        for t in TURN:
            q=np.zeros((6,160,160),f4); q[:,:NP,:NP]=t(p); C=np.einsum('lyx,clyx->cyx',np.conj(SF.rfft2(q,axes=(1,2))).astype(np.complex64),Fh,optimize=False); c=SF.irfft2(C,s=(160,160),axes=(1,2))[:,:113,:113]/E/e; c[~ok_]=-1; m=c.reshape(len(I),-1).max(1); n=int(m.argmax()); b=max(b,(float(m[n]),int(I[n])))
        B.append((k,i,*b))
        if a in (0,19,99): print('part',part,a+1,'patches',round(time.time()-t0),'s',flush=True)
    json.dump(B,open(f"{H}{'NEW' if which=='all' else 'BLIND'}_{part}_{of}.json",'w')); print('part',part,'done',round(time.time()-t0),'s',flush=True)
def newword(which='NEW'):
    L=[json.load(open(q)) for q in sorted(glob.glob(f'{H}{which}_*_*.json'))]; B=[max((l[n] for l in L),key=lambda v:v[2]) for n in range(len(L[0]))]; g=lambda k:np.array([v[2] for v in B if v[0]==k]); b=g('blind'); own=sum(v[1]==v[3] for v in B if v[0]=='blind'); good=(b>=.5).all(); print(f'BLIND CHECK: {len(b)} strokes of the bank, moved half a px, new greys, turned: r lowest {b.min():.2f}, middle {np.median(b):.2f}; in their own crop {own} of {len(b)} -> {"FOUND" if good else "NOT ALL FOUND, the check says nothing"}')
    if which!='NEW': return
    p,h=g('painted'),g('real'); print(f'best likeness with any of the 887: {len(p)} painted: middle {np.median(p):.3f}, highest {p.max():.3f} | {len(h)} real strokes of other windings: middle {np.median(h):.3f}, highest {h.max():.3f}'); print('WORD:','no word' if not good else 'NEW' if np.median(p)<=np.median(h)+.02 and p.max()<=h.max()+.05 else 'NOT NEW ENOUGH')
if __name__=='__main__':
    s=a_[0]; n=[int(v) for v in a_[1:]]
    if s=='blind': new(*(n or [0,1]),which='blind'); (n or [0,1])[1]==1 and newword('BLIND')
    else: dict(hosts=hosts,paint=paint,windows=windows,seen=seen,varied=varied,new=new,newword=newword)[s](*n)
