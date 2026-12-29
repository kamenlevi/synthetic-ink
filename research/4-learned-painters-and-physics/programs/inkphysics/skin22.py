"""skin22.py cut | word | test (= skin11.py, THE OUTLINE MENDED, 25 Dec: the label is read under the very patch, counted from the window's true corner, entries 3 and 4 of OPEN_WINDOWS.json; the same strokes, the same two bare skins a place, the same arms, count and bars; patches stay in the cache until smooth22.py has used them) : WHICH PART OF REAL INK'S SKIN DOES THE BEST NET HEAR, ITS RELIEF (where matter ends) OR ITS DENSITY (how much matter lies under the face)? the test page; PHerc 0139; inked patches with a 2.4 um scan on windings the FINAL net never met; a look, read once. Second version, after a fresh reader (11 points).
In the 2.4 um papyrus (sideways averaged to 4.8 um) of a real stroke everything from 25 um under the sheet's level to 30 um over it is exchanged for that of bare papyrus of another winding, wholly or in one part only. Only the change goes through the scan's response (forms10.machine) and is added to the real coarse stack. A sheet's level = its face smoothed over 100 um, always the place's own; relief = face less level; the face lies at half height between air and the matter 5 to 10 um under it, so that dense spots don't lift it; density = matter along each column counted from its own face, loose matter outside included.
Two sides: IN PLACE (what is lost when ink's skin gets strange parts: is a part needed?) and LAID ON BARE papyrus (what ink's parts bring there: is a part enough?)."""
import sys,os,json,time,hashlib; mode=sys.argv[1] if len(sys.argv)>1 else 'test'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,pub,forms10 as X,fineink as FI,form3 as F,form4 as A,patch as P,surf as SF,mach as M,choose10 as C0; from scipy import ndimage as ndi,stats
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; PX,LP=X.PX,X.LP; I=C0.I
PL=[('PLACE',1024,1024,725,276,'a',23),('PLACE',4096,3072,619,715,'b',109),('PLACE',3072,4096,80,717,'c',17),('PLACE',4096,6144,46,839,'a',98),('PLACE',3072,2048,459,847,'a',131),('PLACE',5120,1024,387,148,'b',2),('PLACE',3072,3072,393,783,'a',177),('PLACE',2048,3072,239,780,'a',6),('PLACE',3072,2048,714,208,'a',1)]          # pack window, offset in it; the segment's corner is looked up in OPEN_WINDOWS
ARMS={0:'untouched',1:'strange skin A',2:'strange skin B',3:"ink's relief, strange density A",4:"ink's relief, strange density B",5:"ink's density, strange relief A",6:"ink's density, strange relief B",7:"ink's density on an even face",8:"ink's relief, even density",9:'even face, even density',10:'strange density only outside (to 30 um) and to 5 um under the face',11:'strange density only 5 to 13 um under it',12:'strange density only 13 to 25 um under it',13:"ink's density without waves under about 40 um",14:"ink's density without waves under about 100 um",15:'loose matter outside the face cleared',20:'bare host A untouched',21:'bare host B untouched',22:"ink's whole skin on bare A",23:"ink's whole skin on bare B",24:"ink's relief on bare A, A's density",25:"ink's relief on bare B, B's density",26:"ink's density on bare A, A's relief",27:"ink's density on bare B, B's relief",28:"strange skin (B's) on bare A",29:"strange skin (A's) on bare B"}
def shift(R,s): L=R.shape[0]; z=np.clip(np.arange(L,dtype=f4)[:,None,None]+s[None],0,L-1.001).astype(f4); k=z.astype(np.int16); w=z-k; return (np.take_along_axis(R,k,0)*(1-w)+np.take_along_axis(R,k+1,0)*w).astype(f4)
sg=lambda q:1/(1+np.exp(-np.clip(q,-60,60)))
def half(V,f):
    """the face at half height between air and the matter 5 to 10 um under it, so that dense spots don't lift it"""
    S=gs(V,(1.2,1.,1.)); k=np.isfinite(f); f0=np.where(k,f,54.).astype(f4); Q=shift(S,f0-54.); t=X.AIR+.5*(np.clip(Q[50:53].mean(0),68,160)-X.AIR); B=Q[52:61]; j=(B<t).argmax(0); a,b=(np.take_along_axis(B,i[None],0)[0] for i in (np.maximum(j-1,0),j)); return np.where(k,np.where(j>0,f0+j-3+(a-t)/np.maximum(a-b,1e-3),f0),np.nan)
class Patch:
    def __init__(s,l):
        d=np.load(M.pf(l)); s.l=l; s.at,s.fat=d['at'],d['F2at']; s.C=d['C'][6:23].copy(); s.sh,s.r,_=M.rough({k:d[k] for k in d.files},'F2',(0,0,0)); s.sh=np.asarray(s.sh)[:3]; F2=d['F2']; h,w=F2.shape[1]//2*2,F2.shape[2]//2*2; F2=F2[:,:h,:w]; V=SF.binned(F2.astype(f4)); s.shape0=V.shape[1:]; fc=np.pad(F.flat(s.C[:,8:168,8:168])[0],8,mode='edge'); mid=(s.mask(fc)+6-13.5+s.sh[0])*9.362/PX+54-4; s.start=mid; s.set(FI.matter2(F2)[0],half(V,SF.faces(V,68.,mid[None])[1]))          # the search starts 10 um inside the very face the coarse scan shows
    def set(s,R,f):
        s.R=((R[:,::2,::2]+R[:,1::2,::2]+R[:,::2,1::2]+R[:,1::2,1::2])/4).astype(f4) if R.shape[1]!=f.shape[0] else R.astype(f4); ny,nx=min(s.R.shape[1],f.shape[0]),min(s.R.shape[2],f.shape[1]); s.R=s.R[:,:ny,:nx]; f=f[:ny,:nx]; k0=np.isfinite(f); c=float(np.median(f[k0])) if k0.any() else 54.; q=np.where(k0,f-c,0).astype(f4); s.ok=k0
        for _ in range(4): s.lvl=(FI.smooth_nan(q,s.ok,100/LP)+c).astype(f4); s.ok=k0&(np.abs(q+c-s.lvl)<30/PX)
        s.lvl=(FI.smooth_nan(q,s.ok,100/LP)+c).astype(f4); s.f=np.where(s.ok,q+c,s.lvl).astype(f4); s.rel=s.f-s.lvl
    def mask(s,m176): ny,nx=s.f.shape if hasattr(s,'f') else s.shape0; yy,xx=(np.clip(np.round(P.f2c(2*np.arange(n)+.5+s.fat[a],'F2')-s.sh[a+1]-s.at[a]).astype(int),0,175) for a,n in ((0,ny),(1,nx))); return m176[np.ix_(yy,xx)]
def band(p): z=np.arange(p.R.shape[0],dtype=f4)[:,None,None]; return sg((z-(p.lvl-25/PX)[None])/1.5)*sg(((p.lvl+30/PX)[None]-z)/1.5)
def onto(p,q):
    """p's skin on q's grid, at the same place of the 176 px square"""
    o=lambda s,a:P.f2c(.5+s.fat[a],'F2')-s.sh[a+1]-s.at[a]; i=[np.clip(np.arange(q.f.shape[a])+int(round(float((o(q,a)-o(p,a))*9.362/LP))),0,p.f.shape[a]-1) for a in (0,1)]; return p.R[:,i[0]][:,:,i[1]],p.f[np.ix_(*i)],p.rel[np.ix_(*i)],p.ok[np.ix_(*i)]
def fitto(q,sh): ny,nx=min(q.f.shape[0],sh[0]),min(q.f.shape[1],sh[1]); pad=((0,sh[0]-ny),(0,sh[1]-nx)); e=lambda a:np.pad(a[...,:ny,:nx],((0,0),)*(a.ndim-2)+pad,mode='edge'); return e(q.R),e(q.f),e(q.rel),e(q.ok)
def skins(p,m,src,rel,want,sm=()):
    """p: the place; m: soft outline on its 4.8 um grid; src: (R, face, relief, known) of the other skin. New skin with face = the place's level + relief, density from a column counted from its own face -> change of matter"""
    R2,f2,rel2,ok2=src; assert len(R2)==len(p.R),'stacks of different height'; deep=band(p); g=p.lvl+rel; ok=gs((p.ok&ok2[:p.f.shape[0],:p.f.shape[1]]).astype(f4),1.5)>.5; w=deep*(m*ok)[None]
    if want=='own': N=shift(p.R,p.f-g)
    elif want=='other': N=shift(R2,f2-g)
    return ((N-p.R)*w).astype(f4)
def even(p,sel):
    """mean matter against depth under the face over the columns in sel, as a stack with the face at every column's own height -> function of the new face"""
    u=np.arange(-24,40,1.); prof=SF.profile(p.R,p.f,sel,u,-1); prof=np.where(np.isfinite(prof),prof,X.AIR); return lambda g:np.interp(((g[None]-np.arange(p.R.shape[0],dtype=f4)[:,None,None])).ravel(),u,prof).reshape(p.R.shape).astype(f4)
def smoothed(p,sig):
    """density smoothed along the face (columns lined up on their own faces), then put back"""
    c0=float(np.median(p.lvl[p.ok])); Q=shift(p.R,p.f-c0); k=p.ok.astype(f4); n=gs(k,sig/LP)+1e-3; Q=np.stack([gs(q*k,sig/LP)/n for q in Q]).astype(f4); return shift(Q,c0-p.f)
def coarse(p,D): D=np.asarray(D); return np.where(p.C>0,np.clip(np.rint(p.C+X.machine(D,0,0,0,p.at,p.fat,p.sh)),1,255),0).astype(np.uint8)
def arms(p,a,b,m):
    """in place: {arm: change of matter}; a, b: strange bare skins"""
    z=np.arange(p.R.shape[0],dtype=f4)[:,None,None]; sel=(m>.5)&p.ok; E=even(p,sel); own=(p.R,p.f,p.rel,p.ok); deep=band(p); k=(m*(gs(p.ok.astype(f4),1.5)>.5))[None]; O={}
    for n,q in ((1,a),(2,b)): O[n]=skins(p,m,q,q[2],'other'); O[n+2]=skins(p,m,q,p.rel,'other'); O[n+4]=skins(p,m,q,q[2],'own')
    O[7]=skins(p,m,own,0*p.rel,'own'); O[8]=(E(p.f)-p.R)*deep*k; O[9]=(E(p.lvl)-p.R)*deep*k; N=shift(a[0],a[1]-p.f)-p.R; u=(p.f[None]-z)*PX; ka=(m*(gs((p.ok&a[3]).astype(f4),1.5)>.5))[None]
    for n,(lo,hi) in {10:(-30,5),11:(5,13),12:(13,25)}.items(): O[n]=N*(sg((u-lo)/1.5)*sg((hi-u)/1.5)*ka)
    for n,sig in ((13,7.5),(14,18.7)): O[n]=(smoothed(p,sig)-p.R)*deep*k
    O[15]=np.where(p.R>X.AIR+15,X.AIR-p.R,0)*sg((-u-6)/.8)*sg((u+30)/1.5)*k; return O
def hostarms(p,ink,m):
    """on bare papyrus: ink's whole skin; its relief with the host's density; its density with the host's relief"""
    return [skins(p,m,ink,ink[2],'other'),skins(p,m,ink,ink[2],'own'),skins(p,m,ink,p.rel,'other')]
def places():
    """the nine old places and those fetch11.py added"""
    f=f'{H}/out/SKIN_PLACES.json'; return json.load(open(f)) if os.path.exists(f) else old_places()
def old_places():
    W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); by={(w[5],int(w[6])):w for w in W}; O=[]
    for q in PL: w=by[q[5],q[6]]; assert w[0]==q[0] and F.WD[w[0]] in F.NEVER; O.append([w[0],int(w[1]),int(w[2]),q[3],q[4],q[5],q[6]])
    return O
W22={(w[5],int(w[6])):w for w in json.load(open(f'{H}/out/OPEN_WINDOWS.json'))}
def outline(l):
    """the label under the very patch: the patch lies at listed corner + offset of the canvas, the label counts from the window's true corner"""
    w=W22[l[5],int(l[6])]; y,x=int(l[1])+int(l[3])-int(w[3]),int(l[2])+int(l[4])-int(w[4]); L=np.pad(np.asarray(P.label(l[5],l[6])),80); return L[56+y:56+y+176,56+x:56+x+176]==1
OUT={5:'shut sheet',10:'shut sheet',25:'shut sheet',1:'shut sheet',13:'scans agree .79',18:'scans agree .79',24:'1,046 px of ink'}          #
def donors(log='skin11_cut.log'):
    """place -> the two bare skins the first cut took"""
    import re; return {int(q.group(1)):[int(a) for a,_ in eval(q.group(2),{'__builtins__':{}})] for q in (re.match(r'place (\d+):.*strange skins from (\[.*?\])',s) for s in open(f'{H}/logs/{log}')) if q}
def cut():
    if os.path.exists(f'{H}/out/SKIN22_WORD.json') or os.path.exists(f'{H}/big/SKIN22_ANE.npz'): sys.exit('read already')
    t=time.time(); T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); LB=json.load(open(f'{H}/out/BARE92.json')); G=json.load(open(f'{H}/out/F20_hosts.json'))['choose'];          # only the hosts that have chosen a form already; the forms' test half stays untouched
    r=np.random.default_rng(77); V=[];K=[];MS=[]; order=[int(j) for j in r.permutation(G)]; n=0
    mf=f'{H}/out/SKIN22_MINE.json'; mine=json.load(open(mf)) if os.path.exists(mf) else []; Q=places(); todo=sorted((i for i in range(len(Q)) if i not in OUT),key=lambda i:not os.path.exists(M.pf(Q[i]))); D0=donors(); HO={}          # patches already on the disk first; hosts are kept in memory
    for i in todo:
        l=Q[i]; f=M.pf(l); new=not os.path.exists(f)
        if new:
            import shutil
            while shutil.disk_usage('HOME/').free<36e9: say('under 36 GB free on the Mac: waiting'); time.sleep(120)
            P.get(l[0],l[1],l[2],l[3],l[4],kinds=('F2',)); mine.append(f); json.dump(mine,open(mf,'w')); say(f'  fetched, all my downloads together {pub.flush():.2f} GB')
        assert F.WD[l[0]] not in T; p=Patch(l)
        m1=outline(l); J=m1[8:168,8:168]; box=(J&A.BOX).sum(); sm=gs(p.mask(m1).astype(f4),12/LP); got=[]
        for j in D0.get(i,[])+[q for q in order if F.WD[LB[q][0]]!=F.WD[l[0]] and q not in D0.get(i,[])]:          # the first cut's own two first
            if j not in HO: HO[j]=Patch(LB[j])
            q=HO[j]; s=fitto(q,p.f.shape)
            if q.r>=.8 and (s[3]&p.ok)[sm>.5].mean()>=.9*p.ok[sm>.5].mean(): got.append((j,q,s))
            order.remove(j); order.append(j)
            if len(got)==2: break
        say(f'place {i}: winding {F.WD[l[0]]} window {l[5]}_{l[6]}, ink px in the square {box}, face known {p.ok[sm>.5].mean():.2f}, lined up {p.r:.2f}, shift in depth {p.sh[0]:+.2f} px, relief {p.rel[(sm>.5)&p.ok].std()*PX:.1f} um, face where the coarse one lies {np.median((p.f-p.start)[(sm>.5)&p.ok]-4)*PX:+.1f} um, strange skins from {[(j,F.WD[LB[j][0]]) for j,_,_ in got]}  {time.time()-t:.0f}s')
        if box<1200 or p.r<.8 or p.ok[sm>.5].mean()<.6 or len(got)<2: say('  left out'); continue
        MS.append(J); V.append(p.C[I].copy()); K.append((n,0,i))
        for a,D in arms(p,got[0][2],got[1][2],sm).items(): V.append(coarse(p,D)[I]); K.append((n,a,i))
        for h,(j,q,_) in enumerate(got):
            ink=onto(p,q); mh=gs(q.mask(m1).astype(f4),12/LP); V.append(q.C[I].copy()); K.append((n,20+h,i))
            for a,D in zip((22,24,26),hostarms(q,ink,mh)): V.append(coarse(q,D)[I]); K.append((n,a+h,i))
            V.append(coarse(q,skins(q,mh,fitto(got[1-h][1],q.f.shape),fitto(got[1-h][1],q.f.shape)[2],'other'))[I]); K.append((n,28+h,i))
        n+=1
    now=donors('skin22_cut.log'); bad=[i for i in now if i in D0 and now[i]!=D0[i]]; say(f'places whose bare skins are not the first cut\'s: {bad}')
    f=f'{H}/big/SKIN22_PACK.npz'; np.savez(f,v=np.array(V,np.uint8),scroll=np.array('PHerc 0139')); np.savez(f'{H}/big/SKIN22_AT.npz',k=np.array(K),m=np.array(MS)); say(f'{n} places, {len(V)} crops  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def ratio(x,y,w,n=4000): r=np.random.default_rng(1); u=np.unique(w); v=x.sum()/y.sum(); q=np.percentile([x[j].sum()/y[j].sum() for j in (np.concatenate([np.flatnonzero(w==a) for a in r.choice(u,len(u))]) for _ in range(n))],(2.5,97.5)); c=stats.t.ppf(.975,len(u)-1)/1.96*np.sqrt(len(u)/(len(u)-1)); return float(v),float(v+c*(q[0]-v)),float(v+c*(q[1]-v))
def verdict(gap,r,d,e=None):
    """gap: own less strange skin, log odds; r, d: what is left of it with ink's relief only, with ink's density only; e: d less r"""
    if gap[0]<.8 or gap[1]<=0: return "CAN'T TELL: A STRANGE SKIN DOESN'T TAKE THE INK AWAY"
    return 'DENSITY' if d[0]>=.6 and r[0]<=.35 and (e is None or e[1]>0) else 'RELIEF' if r[0]>=.6 and d[0]<=.35 and (e is None or e[2]<0) else 'EITHER WILL DO' if min(r[0],d[0])>=.6 else 'ONLY BOTH TOGETHER' if max(r[0],d[0])<=.35 else 'MIXED'
def word():
    if os.path.exists(f'{H}/out/SKIN22_WORD.json'): sys.exit('read already')
    z=np.load(f'{H}/big/SKIN22_AT.npz'); k,Ms=z['k'],z['m']; p=np.load(f'{H}/big/SKIN22_ANE.npz')['p']; assert len(p)==len(k) and np.isfinite(p).all(); g=A.lo(p); O={}; w_=[]; W=places(); win=np.array([f'{W[i][5]}{W[i][6]}' for i in k[k[:,1]==0,2]]); f=lambda q:f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'
    for less in (False,True):
        a=np.array([C0.seen(g[x],Ms[k[x,0]],less) for x in range(len(k))]); assert np.isfinite(a).all(),'nan in an answer'; v=lambda n:a[k[:,1]==n]; no=(v(1)+v(2))/2; y=v(0)-no; one=np.ones(len(y)); say(f'{"INSIDE LESS OUTSIDE" if less else "INSIDE THE OUTLINE"}: {len(y)} places; untouched {v(0).mean():+.2f}, strange skin {no.mean():+.2f} log odds; bare hosts {np.r_[v(20),v(21)].mean():+.2f}'); gap=ratio(y,one,win); R={}
        for n in range(3,16): R[n]=ratio(v(n)-no,y,win); say(f'  {ARMS[n]:58s} {f(R[n])} of the gap')
        r,d=ratio((v(3)+v(4))/2-no,y,win),ratio((v(5)+v(6))/2-no,y,win); B={}
        for nm,(x1,x2) in {"ink's whole skin":(22,23),"ink's relief":(24,25),"ink's density":(26,27),'a strange bare skin':(28,29)}.items(): B[nm]=ratio((v(x1)-v(20)+v(x2)-v(21))/2,y,win); say(f'  laid on bare papyrus, {nm:36s} {f(B[nm])} of the gap')
        e=ratio((v(5)+v(6)-v(3)-v(4))/2,y,win); w_.append(verdict(gap,r,d,e)); say(f'  gap {f(gap)} log odds; left with INK\'S RELIEF {f(r)}, with INK\'S DENSITY {f(d)}, difference {f(e)}: {w_[-1]}'); O[str(less)]=dict(gap=gap,relief=r,density=d,diff=e,arms={str(n):R[n] for n in R},laid=B)
    v=w_[0] if w_[0]==w_[1] else f"CAN'T TELL (inside: {w_[0]}; inside less outside: {w_[1]})"; say('WORD: '+v); json.dump(dict(O,word=v),open(f'{H}/out/SKIN22_WORD.json','w'))
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); n=120; y,x=np.indices((n,n)); zz=np.arange(90)[:,None,None]
    def fake(per,lev,amp,seed):
        q=np.random.default_rng(seed); f=lev+amp*np.sin(2*np.pi*y/per)+gs(q.standard_normal((n,n)),2)*2; D=100+gs(q.standard_normal((90,n,n)),(1,2,2))*60; R=np.where((zz<f[None])&(zz>12),D,37.).astype(f4); s=Patch.__new__(Patch); s.set(R,f.astype(f4)); return s
    a,b=fake(11.,60.,2.,1),fake(17.,55.,3.,2); m=np.zeros((n,n),f4); m[30:90,30:90]=1; c=np.s_[36:84,36:84]; q=(b.R,b.f,b.rel,b.ok); top=lambda R:SF.faces(R,68.,58.,40,(0,0,0))[1]
    ok('own skin on its own relief: nothing changes',np.abs(skins(a,m,(a.R,a.f,a.rel,a.ok),a.rel,'own')).max()<1e-3); N=a.R+skins(a,m,q,b.rel,'other'); ok(f'strange skin: the face follows the strange relief ({np.corrcoef(top(N)[c].ravel(),(a.lvl+b.rel)[c].ravel())[0,1]:.3f}), not its own ({np.corrcoef(top(N)[c].ravel(),a.f[c].ravel())[0,1]:.2f})',np.corrcoef(top(N)[c].ravel(),(a.lvl+b.rel)[c].ravel())[0,1]>.97); S=lambda p,R,f_:np.mean([shift(R,f_-60.)[k] for k in (54,55,56)],0)
    N=a.R+skins(a,m,q,a.rel,'other'); s1,s2=S(b,b.R,b.f),S(a,N,a.f); ok(f'its own relief with strange density: face stays ({np.corrcoef(top(N)[c].ravel(),a.f[c].ravel())[0,1]:.3f}), the density under it is the strange one ({np.corrcoef(s1[c].ravel(),s2[c].ravel())[0,1]:.3f}), not its own ({np.corrcoef(S(a,a.R,a.f)[c].ravel(),s2[c].ravel())[0,1]:.2f})',np.corrcoef(top(N)[c].ravel(),a.f[c].ravel())[0,1]>.97 and np.corrcoef(s1[c].ravel(),s2[c].ravel())[0,1]>.95); N=a.R+skins(a,m,q,b.rel,'own'); ok(f'its own density on the strange relief: density under the new face {np.corrcoef(S(a,a.R,a.f)[c].ravel(),S(a,N,a.lvl+b.rel)[c].ravel())[0,1]:.3f} its own',np.corrcoef(S(a,a.R,a.f)[c].ravel(),S(a,N,a.lvl+b.rel)[c].ravel())[0,1]>.95)
    z_=np.arange(90)[:,None,None]; R_=np.where(z_<60.3,100.,37.)*np.ones((1,40,40)); R_[:,:,20:]=np.where((z_>=55)&(z_<60.3),130.,R_)[:,:,20:]; R_[:12]=37; R_=gs(R_,(1.2,0,0)); h_=[np.nanmean(g_[8:32,s_]) for g_ in (SF.faces(R_,68.,54.)[1],half(R_,SF.faces(R_,68.,54.)[1])) for s_ in (np.s_[4:16],np.s_[24:36])]; ok(f'a skin denser by 30 lifts the old face by {h_[1]-h_[0]:.2f} layers, the new one by {h_[3]-h_[2]:.2f}',abs(h_[3]-h_[2])<.4*abs(h_[1]-h_[0])+.05)
    O=arms(a,q,q,m); ok('all arms: nothing outside the outline, nothing deeper than 35 um',all(np.abs(D[:,:24]).max()<1e-3 and np.abs(D[:int(60-6-35/PX)]).max()<3 for D in O.values())); E=a.R+O[9]; ok(f'even face, even density: spread of the face {np.nanstd((top(E)-a.lvl)[c]):.2f} layers (own {np.nanstd(a.rel[c]):.2f})',np.nanstd((top(E)-a.lvl)[c])<.35*np.nanstd(a.rel[c])); s0,s13,s14=(S(a,a.R+D,a.f)[c].std() for D in (0*O[13],O[13],O[14])); ok(f'smoothing along the face: spread {s0:.1f}, {s13:.1f}, {s14:.1f}',s0>s13>s14); V=verdict; g=(2.,1.5,2.5); ok('the words',V(g,(.2,0,.4),(.8,.6,1.))=='DENSITY' and V(g,(.2,0,.4),(.8,.6,1.),(.6,-.1,1.3))=='MIXED' and V(g,(.7,.5,.9),(.1,0,.3))=='RELIEF' and V(g,(.7,.5,.9),(.8,.5,1.))=='EITHER WILL DO' and V(g,(.1,0,.2),(.2,0,.4))=='ONLY BOTH TOGETHER' and V(g,(.45,.2,.6),(.5,.3,.7))=='MIXED' and V((.5,.1,.9),(.2,0,.4),(.8,.6,1.)).startswith("CAN'T TELL")); n_=0; g_=0; L=places()
    for i,l in enumerate(L):          # THE MEND: the window's own picture at the place where outline() reads the label must be the patch, byte by byte; the old place must not be
        if not os.path.exists(M.pf(l)): continue
        w=W22[l[5],int(l[6])]; y,x=int(l[1])+int(l[3])-int(w[3]),int(l[2])+int(l[4])-int(w[4]); C=np.load(M.pf(l))['C'][6:23]; v=np.load(f'{P.A}/y139{l[5]}/v.npy',mmap_mode='r')[int(l[6])]; y1,x1=min(y+128,1024),min(x+128,1024); q=C[:16,24:24+y1-y,24:24+x1-x]; n_+=1; same=np.array_equal(q,v[:16,y:y1,x:x1]); old=np.array_equal(q,v[:16,l[3]:l[3]+y1-y,l[4]:l[4]+x1-x]); g_+=same and not old; same or say(f'  place {i}: the picture is NOT the patch')
    ok(f'the label is read under the very patch: picture and patch equal byte by byte at the mended place, and not at the old one, on {g_} of {n_} patches on the disk',n_>=8 and g_==n_); B=[int((outline(l)[8:168,8:168]&A.BOX).sum()) for l in L]; ok('ink px in the inner squares '+str(B)+f'; {sum(b>=1200 for i,b in enumerate(B) if i not in OUT)} places can pass',sum(b>=1200 for i,b in enumerate(B) if i not in OUT)>=15)
if __name__=='__main__': dict(cut=cut,word=word,test=test)[mode]()
