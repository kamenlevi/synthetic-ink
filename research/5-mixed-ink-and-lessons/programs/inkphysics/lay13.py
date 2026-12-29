"""lay13.py make PACK.npz [PACK2.npz ..] OUT.npz | ref OUT.npz | rehearsal OUT.npz: THE SAME FEW STROKES OF MADE INK ON MANY PLACES (the test page). It opens no scan by itself except PHerc 0139's open windows (ref, rehearsal).
PACK.npz = places BY LOT, cut by whoever may open the scroll: V uint8 [n, 17, 176, 176] raw greys, 0 = no data, layers as in the stacks used for 0139 (written face = high layers; the net sees the first 16) | region [n] whole numbers (height x winding, 6 to 10 of them) | sheet [n], the name of the sheet every place lies on (the ranges are drawn by whole sheets) | far, the numbers of the regions beyond about 1,250 px from the turning axis (may be missing) | scroll, name | thr, half way between the peaks of air and papyrus in the grey histogram less 3.5 (0139: 78). A pack that names 0211, by its name or its path, is refused unless YES_LAY.json holds its md5 with a line of the judge's that stands word for word on the judge's board, names the md5 and says PASS.
Places without a face on .8 of their middle, or with over a tenth blank, can't carry a stroke and are left out; how many a region asked for is kept (asked), so that word13.py can say so.
OUT.npz: v [m, 16, 128, 128], what (twin smooth roll seam smooth2), place, region, sheet, outline, cells [m, 36] (1 inside the stroke, 2 free, 0 edge), scroll; whole places in mixed order, so that a turn cut by the clock leaves a fair rest.
EIGHT OUTLINES, each with its own fixed lot of ink, go round the places in turn: what differs from place to place is then the papyrus. Every place: the untouched twin and smooth ink (INK_NOFINE, mass 50: the final net answers to it with three quarters of real ink's answer on 0139). WITHOUT INK, a large share (the lead, 21:05; the seam is the weak point): every 2nd place a seam, every 4th a roll; every 16th smooth ink in the next outline (smooth2: how much is outline, how much place). 670 places and the 60 of 0139 make about 2,050 windows, 8.4 minutes of card."""
import sys,os,json,time,hashlib,re; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,cv2; from scipy import ndimage as ndi; cv2.setNumThreads(1)
H='LABS/inkphysics'; BOARD='LABS/checks/work/out/BOARD'; NW=('twin','smooth','film','roll','seam','smooth2'); inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3))).astype(np.uint8)
def no(*w): print('REFUSED:',*w,flush=True); sys.exit(2)
def door(f,name):
    if '211' not in name+os.path.abspath(f).replace('labs',''): return
    m=hashlib.md5(open(f,'rb').read()).hexdigest(); y=f'{H}/YES_LAY.json'; l=json.load(open(y)).get(m,'') if os.path.exists(y) else ''
    if not (re.match(r'20\d\d-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ',l) and m in l and re.search(r'\bPASS\b',l) and not re.search(r'\b(HOLD|NO PASS|NOT PASSED)\b',l) and l in open(BOARD,errors='replace').read().split('\n')): no('a pack of PHerc 0211 without the judge\'s own line',m)
def door2(z):
    """the same door for a finished list: every scroll named 0211 in it needs the judge's line for one of its packs"""
    if not any('211' in str(x) for x in np.unique(z['scroll'])): return
    y=f'{H}/YES_LAY.json'; Y=json.load(open(y)) if os.path.exists(y) else {}; b=open(BOARD,errors='replace').read().split('\n'); good=lambda m:(lambda l:bool(re.match(r'20\d\d-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ',l)) and m in l and re.search(r'\bPASS\b',l) is not None and not re.search(r'\b(HOLD|NO PASS|NOT PASSED)\b',l) and l in b)(Y.get(m,''))
    if not any(good(str(m)) for m in z['packs']): no('a list with PHerc 0211 without the judge\'s own line for its pack')
def outlines():
    import strokes as SK; O=[]; k=0
    while len(O)<8:
        k+=1; q=SK.one(np.random.default_rng(130+k),360)>0; a,b=q.shape; y,x=max(24,88-a//2),max(24,88-b//2); m=np.zeros((176,176),bool); q=q[:176-y,:176-x]; m[y:y+q.shape[0],x:x+q.shape[1]]=q
        if 7<=(inner(m)==1).sum()<=16: O.append((m,1000+k))
    return O
def height(f):
    import loosen as LO; y,x=np.indices(f.shape); N=len(f); A=np.stack([y.ravel()/N,x.ravel()/N,np.ones(N*N)],1); k=np.isfinite(f).ravel(); f=LO.whole(f)
    for _ in range(6): c=np.linalg.lstsq(A[k],f.ravel()[k],rcond=None)[0]; q=f.ravel()-A@c; lim=max(1.,2*np.median(np.abs(q[k]))); k=np.abs(q)<lim
    return cv2.GaussianBlur(cv2.medianBlur(np.clip(f-(A@c).reshape(f.shape),-3,3).astype(np.float32),3),(0,0),.7)
def lay(P,out,packs=(),far=()):
    import ink,face2 as F2,loosen as LO; tup=lambda p:{k:tuple(x) if isinstance(x,list) else x for k,x in p.items()}; R7=dict(tup(json.load(open(f'{H}/out/SPEC_R7.json'))['stranger'][0]),mass=30.,massrange=()); NF=tup(json.load(open(f'{H}/out/INK_NOFINE.json'))); O=outlines(); X=[];W=[];t=time.time(); cut=np.s_[:16,24:152,24:152]; base=0; left=0; asked=[]
    for V,reg,sc,thr,sheet in P:
        last=None
        for n in range(len(V)):
            asked.append(int(reg[n])); v=V[n].astype(np.float32); half,ok=F2.half(v,thr)[0],None; good=np.isfinite(half)[40:136,40:136].mean()
            if (V[n].min(0)==0).mean()>.1 or good<.8: left+=1; continue
            i=base; base+=1; k=i%8; m,sd=O[k]; m2,sd2=O[(k+1)%8]; scan=dict(thr=thr); pt=lambda par,f,m_=m,s_=sd:np.where(v>0,np.clip(np.rint(v+ink.change(v,m_.astype(np.float32),dict(par,**scan),s_,f=f.astype(np.float32))[0]),1,255),0); L=['twin','smooth']+(['roll'] if i%4==1 else [])+(['seam'] if (i//8+i)%2==1 and last is not None else [])+(['smooth2'] if i%16==6 else []); h=height(half)
            for w in L:
                if w=='twin': q=v
                elif w=='smooth': q=pt(NF,half)
                elif w=='film': q=pt(R7,half+.5)
                elif w=='smooth2': q=pt(NF,half,m2,sd2)
                elif w=='roll': q=pt(dict(R7,looserange=(.37,1.1),looseroll=9,mass=0.,plate=0.,platep=1.),half+.5)
                elif w=='seam': q=LO.slid(v,ndi.gaussian_filter((ndi.distance_transform_edt(~m)<=12).astype(np.float32),1.5)*(last-h))
                X.append(np.clip(np.rint(q[cut]),0,255).astype(np.uint8)); W.append((w,i,int(reg[n]),(k+1)%8 if w=='smooth2' else k,inner(m2 if w=='smooth2' else m).ravel(),sc,str(sheet[n])))
            last=h
            if base%60==0: print(base,'places',f'{time.time()-t:.0f}s',flush=True)
    pl=np.array([w[1] for w in W]); o=np.concatenate([np.flatnonzero(pl==i) for i in np.random.default_rng(13).permutation(base)]); g=lambda k:np.array([W[j][k] for j in o]); np.savez(out+'.tmp.npz',v=np.array(X)[o],what=g(0),place=g(1),region=g(2),outline=g(3),cells=np.array([W[j][4] for j in o]),scroll=g(5),sheet=g(6),packs=np.array(packs),far=np.array(sorted(far),int),asked=np.array(asked)); os.replace(out+'.tmp.npz',out); print(len(o),'windows on',base,'places,',left,'places left out (no data or no face);',{w:int((g(0)==w).sum()) for w in NW},f'{time.time()-t:.0f}s; about {len(o)*.246/60:.1f} minutes of card')
def open139(n,seed,skip=()):
    """places by lot on PHerc 0139's OPEN windows (labels not used: some will lie on ink, as they will on a scroll nobody has read); region = group of windings"""
    import rd,bench as BE; WD=json.load(open(f'{H}/out/WIND.json')); BE.wind=lambda s:WD[s]; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); r=np.random.default_rng(seed); LE={16,17,28,29,35,39,40,41,43,44,45,46}; L=[i for i in range(len(W)) if os.path.exists(f'{H}/big/L_a/{i}.npz') and BE.wind(W[i][0]) not in LE]; wd=sorted({BE.wind(W[i][0]) for i in L}); V=[];R=[];SH=[]
    for i in np.tile(r.permutation(L),9):
        if len(V)>=n: break
        ok=np.load(f'{H}/big/L_a/{i}.npz')['n']>.9; c=np.argwhere(ndi.uniform_filter(ok*1.,11,mode='constant')>.95)
        if not len(c): continue
        y,x=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (y,x)); V.append(rd.win(f'DISK/Prizes/atra9/y139{W[i][5]}/v.npy',W[i][6])[:,y0:y0+176,x0:x0+176].copy()); R.append(wd.index(BE.wind(W[i][0]))*6//len(wd)); SH.append(W[i][0])
    return np.array(V),np.array(R),'PHerc 0139',78.,np.array(SH)
if __name__=='__main__':
    a=sys.argv[1]
    if a=='make':
        P=[]; md=[]; far=set()
        for f in sys.argv[2:-1]: z=np.load(f); door(f,str(z['scroll'])); md.append(hashlib.md5(open(f,'rb').read()).hexdigest()); V=z['V']; assert V.dtype==np.uint8 and V.shape[1:]==(17,176,176),V.shape; assert 'sheet' in z.files and len(z['sheet'])==len(V)==len(z['region']),'every place needs its sheet and region'; P.append((V,z['region'],str(z['scroll']),float(z['thr']),z['sheet'])); far|=set(z['far'].tolist()) if 'far' in z.files else set()
        lay(P,sys.argv[-1],md,far)
    if a=='ref': V,R,s,th,sh=open139(60,139); np.savez(sys.argv[2],V=V,region=R*0+99,scroll=s,thr=th,sheet=sh); print('reference places on 0139',len(V),'on',len(set(sh.tolist())),'sheets')
    if a=='rehearsal': V,R,s,th,sh=open139(240,77); np.savez(sys.argv[2],V=V,region=R,scroll='REHEARSAL (PHerc 0139)',thr=th,sheet=sh,far=np.array([5])); print('rehearsal places on 0139',len(V),'regions',np.bincount(R).tolist())
