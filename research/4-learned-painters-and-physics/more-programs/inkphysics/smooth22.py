"""smooth22.py cut | cut2 | word | test | ruler (= smooth12.py on skin22.py's MENDED outline, 25 Dec; arm f's share is found from the mended ruler, before the net is asked; everything else as filed) : IS SMOOTH BARE PAPYRUS INK TO THE BEST NET? (the test page; the arm the checker found missing in the test page: SKIN_CHECK.md, 25 Dec 09:54). PHerc 0139; the 19 places, their outlines and their two bare hosts A and B of the test page, nothing new fetched.
On bare papyrus, inside a real stroke's outline, the skin (25 um under the sheet's level to 30 um over it) is changed in the 2.4 um scan; only the change goes through the scan's response onto the real coarse stack:
a  made even: level face, at every depth the host's OWN mean matter; nothing added
b  the same with the mean matter of a REAL STROKE's skin (its own where the stroke's patch is still on the disk, else the mean of those that are)
c  the host's own relief kept, only its density made even
d  only its loose fibres outside the face cleared
e  a, but only .35 of the way
n  like a, but the level face raised so that in all NO matter is added or taken (a took 5 grey px a column away): the arm the word is about (cut2)
f  n, .12 of the way: leaves the roughness at .91, as real ink does by the same ruler (cut2)"""
import sys,os,json,time,re,hashlib; mode=sys.argv[1] if len(sys.argv)>1 else 'test'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,forms10 as X,form3 as F,form4 as A,surf as SF,mach as M,choose10 as C0,skin22 as S; from scipy import ndimage as ndi
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; PX,LP=X.PX,X.LP; I=C0.I; U=np.arange(-24,40,1.); sg=S.sg
ARMS={'a':(40,'made even, its own matter, nothing added'),'b':(42,"made even, a real stroke's mean matter"),'c':(44,'own relief, only the density made even'),'d':(46,'only its loose fibres cleared'),'e':(48,'made even .35 of the way, nothing added')}; MORE={'n':(50,'made even, exactly no matter added or taken'),'f':(52,'n, a small part of the way: as rough as real ink leaves it')}
def donors():
    """place -> its two hosts (A, B), from the log of the test page's cut; places left out are skipped"""
    O={}; last=None
    for t in open(f'{H}/logs/skin22_cut.log'):
        q=re.match(r'place (\d+):.*strange skins from (\[.*?\])',t)
        if q: last=int(q.group(1)); O[last]=[int(a) for a,_ in eval(q.group(2),{'__builtins__':{}})]
        elif 'left out' in t: O.pop(last,None)
    return O
def profile(p,sel): v=SF.profile(p.R,p.f,sel,U,-1); return np.where(np.isfinite(v),v,X.AIR)
def lay(p,prof,g): return np.interp((g[None]-np.arange(p.R.shape[0],dtype=f4)[:,None,None]).ravel(),U,prof).reshape(p.R.shape).astype(f4)
def soft(p,m176): sm=gs(p.mask(m176).astype(f4),12/LP); return sm,(sm*(gs(p.ok.astype(f4),1.5)>.5))[None]
def changes(q,m176,stroke):
    """the change of matter for a, b, c, d on the bare host q"""
    sm,k=soft(q,m176); own=profile(q,(sm>.5)&q.ok); bd=S.band(q); u=(q.f[None]-np.arange(q.R.shape[0],dtype=f4)[:,None,None])*PX
    return dict(a=(lay(q,own,q.lvl)-q.R)*bd*k,b=(lay(q,stroke,q.lvl)-q.R)*bd*k,c=(lay(q,own,q.f)-q.R)*bd*k,d=np.where(q.R>X.AIR+15,X.AIR-q.R,0)*sg((-u-6)/.8)*sg((u+30)/1.5)*k),own
def greys(v,m,v0):
    """how like ink the change is to the eye: brighter at the face (layers 7, 8) inside less outside the outline, beyond the untouched; roughness inside, as a share of the untouched"""
    m=m[16:144,16:144]; i,o=F.er(m),~ndi.binary_dilation(m,iterations=4); b=lambda x:x[7:9][:,i].mean()-x[7:9][:,o].mean(); r=lambda x:np.sqrt(((x[7:9].astype(f4)-gs(x[7:9].astype(f4),(0,4.5,4.5)))[:,i]**2).mean()); return float(b(v.astype(f4))-b(v0.astype(f4))),float(r(v)/r(v0))
def cut():
    for f in ('out/SMOOTH22_WORD.json','big/SMOOTH22_ANE.npz','big/SMOOTH22_PACK.npz'): os.path.exists(f'{H}/{f}') and sys.exit(f'{f} stands already')
    t=time.time(); z=np.load(f'{H}/big/SKIN22_AT.npz'); k0,Ms=z['k'],z['m']; v0=np.load(f'{H}/big/SKIN22_PACK.npz')['v']; Q=S.places(); LB=json.load(open(f'{H}/out/BARE92.json')); D=donors(); todo=[(int(n),int(i)) for n,_,i in k0[k0[:,1]==0]]; assert len(todo)>=15 and all(i in D for _,i in todo); PR={}
    for n,i in todo:
        if os.path.exists(M.pf(Q[i])): p=S.Patch(Q[i]); sm,_=soft(p,S.outline(Q[i])); PR[i]=profile(p,(sm>.5)&p.ok).tolist()
    mean=np.mean([PR[i] for i in PR],0); say(f"mean matter of real strokes' skins from {len(PR)} places {sorted(PR)}  {time.time()-t:.0f}s"); json.dump(dict(u=U.tolist(),prof=PR),open(f'{H}/out/SMOOTH22_PROF.json','w')); V=[];K=[];G={a:[] for a in ARMS}; P_={}
    for n,i in todo:
        m176=S.outline(Q[i]); J=m176[8:168,8:168]; assert (J==Ms[n]).all()
        for h,j in enumerate(D[i]):
            if j not in P_: P_[j]=S.Patch(LB[j])
            q=P_[j]; un=v0[np.flatnonzero((k0[:,0]==n)&(k0[:,1]==20+h))[0]]; assert (un==q.C[I]).all(),('not the host the test page used',n,i,j); ch,own=changes(q,m176,np.array(PR.get(i,mean)))
            if n<2 and h==0: V.append(un); K.append((n,20,i))          # two controls: the same crop must get the same answer
            for a,(c,_) in ARMS.items():
                if a=='e': y=np.where(q.C>0,np.clip(np.rint(q.C+.35*dC),1,255),0).astype(np.uint8)
                else:
                    d=X.machine(ch[a].astype(f4),0,0,0,q.at,q.fat,q.sh)
                    if a=='a': dC=d
                    y=np.where(q.C>0,np.clip(np.rint(q.C+d),1,255),0).astype(np.uint8)
                V.append(y[I].copy()); K.append((n,c+h,i)); G[a].append((*greys(y[I],J,un),float(ch['a' if a=='e' else a].sum()*(.35 if a=='e' else 1)/max((soft(q,m176)[0]>.5).sum(),1)*PX/9.362)))
        say(f'place {i} hosts {D[i]}  {time.time()-t:.0f}s')
    for a in ARMS: g=np.array(G[a]).mean(0); say(f'  {a}  {ARMS[a][1]:44s} at the face {g[0]:+.1f} grey brighter, roughness {g[1]:.2f} of the untouched, matter added {g[2]:+.1f} grey px a column')
    f=f'{H}/big/SMOOTH22_PACK.npz'; np.savez(f'{H}/big/SMOOTH22_AT.npz',k=np.array(K)); np.savez(f,v=np.array(V,np.uint8),scroll=np.array('PHerc 0139')); json.dump({a:np.array(G[a]).mean(0).tolist() for a in G},open(f'{H}/out/SMOOTH22_GREYS.json','w')); say(f'{len(V)} crops  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def neutral(q,m176):
    """a with its level face shifted until the change of matter sums to nought inside the outline"""
    sm,k=soft(q,m176); own=profile(q,(sm>.5)&q.ok); bd=S.band(q); g=q.lvl
    for _ in range(3): D=(lay(q,own,g)-q.R)*bd*k; g=g-D.sum()/(k.sum()*(own[34]-own[12]))
    return (lay(q,own,g)-q.R)*bd*k
def cut2():
    """the two arms n and f put to the pack before anybody has read it"""
    for f in ('out/SMOOTH22_WORD.json','big/SMOOTH22_ANE.npz'): os.path.exists(f'{H}/{f}') and sys.exit(f'{f} stands already')
    t=time.time(); fp,fa=f'{H}/big/SMOOTH22_PACK.npz',f'{H}/big/SMOOTH22_AT.npz'; k=np.load(fa)['k']; assert not (k[:,1]==50).any(),'done already'; z=np.load(f'{H}/big/SKIN22_AT.npz'); k0,Ms=z['k'],z['m']; v0=np.load(f'{H}/big/SKIN22_PACK.npz')['v']; Q=S.places(); LB=json.load(open(f'{H}/out/BARE92.json')); D=donors(); V=[];K=[];G={a:[] for a in MORE}; need=ruler()[1]; Z=[]; todo=sorted((D[int(i)][h],h,int(n),int(i)) for n,_,i in k0[k0[:,1]==0] for h in (0,1)); last=None
    for j,h,n,i in todo:          # host by host, one in memory at a time
        if j!=last: q=S.Patch(LB[j]); last=j; say(f'host {j}  {time.time()-t:.0f}s')
        m176=S.outline(Q[i]); un=v0[np.flatnonzero((k0[:,0]==n)&(k0[:,1]==20+h))[0]]; assert (un==q.C[I]).all(); d=neutral(q,m176); dC=X.machine(d.astype(f4),0,0,0,q.at,q.fat,q.sh); add=float(d.sum()/max((soft(q,m176)[0]>.5).sum(),1)*PX/9.362)
        Z.append((n,h,i,q.C[I].copy(),dC[I].astype(f4),m176[8:168,8:168],un,add))
    mix=lambda z_,w: np.where(z_[3]>0,np.clip(np.rint(z_[3]+w*z_[4]),1,255),0).astype(np.uint8); rough=lambda w:float(np.mean([greys(mix(z_,w),z_[5],z_[6])[1] for z_ in Z])); lo,hi=0.,1.
    for _ in range(14): mid=(lo+hi)/2; lo,hi=(mid,hi) if rough(mid)>need else (lo,mid)          # the roughness falls as the evening grows
    FRAC=(lo+hi)/2; need<=.98 or say('REAL INK EVENS UNDER .02 BY THIS RULER: ARM f IS NOT MEASURED'); say(f'real ink leaves the roughness at {need:.3f}; f goes {FRAC:.3f} of the way and leaves {rough(FRAC):.3f}')
    for z_ in Z:
        n,h,i,_c,_d,J,un,add=z_
        for a,w in (('n',1.),('f',FRAC)): y=mix(z_,w); V.append(y.copy()); K.append((n,MORE[a][0]+h,i)); G[a].append((*greys(y,J,un),add*w))
    for a in MORE: g=np.array(G[a]).mean(0); say(f'  {a}  {MORE[a][1]:48s} at the face {g[0]:+.1f} grey brighter, roughness {g[1]:.2f} of the untouched, matter added {g[2]:+.2f} grey px a column')
    v=np.concatenate([np.load(fp)['v'],np.array(V,np.uint8)]); np.savez(fa+'.tmp.npz',k=np.concatenate([k,np.array(K)])); np.savez(fp+'.tmp.npz',v=v,scroll=np.array('PHerc 0139')); os.replace(fa+'.tmp.npz',fa); os.replace(fp+'.tmp.npz',fp); say(f'{len(v)} crops  md5 {hashlib.md5(open(fp,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def ruler():
    """no net, from skin22's pack: how much brighter at the face and how much smoother is a real stroke than the same stroke with a strange bare skin; and, for laying a skin adds roughness by itself, the same for bare papyrus against itself with a strange bare skin"""
    z=np.load(f'{H}/big/SKIN22_AT.npz'); k0,Ms=z['k'],z['m']; v0=np.load(f'{H}/big/SKIN22_PACK.npz')['v']; at=lambda n,a:v0[np.flatnonzero((k0[:,0]==n)&(k0[:,1]==a))[0]]; ns=np.unique(k0[:,0]); se=lambda x:x.reshape(len(ns),2).mean(1).std(ddof=1)/len(ns)**.5
    q=np.array([greys(at(n,0),Ms[n],at(n,s)) for n in ns for s in (1,2)]); b=np.array([greys(at(n,20+h),Ms[n],at(n,28+h)) for n in ns for h in (0,1)]); say(f'real ink against a strange bare skin in its place, {len(ns)} places: {q[:,0].mean():+.1f} grey brighter at the face, roughness {q[:,1].mean():.3f} +-{se(q[:,1]):.3f}; bare papyrus by the same ruler: {b[:,0].mean():+.1f} grey, roughness {b[:,1].mean():.3f} +-{se(b[:,1]):.3f}: so ink itself leaves {q[:,1].mean()/b[:,1].mean():.3f}'); json.dump(dict(ink=float(q[:,1].mean()),bare=float(b[:,1].mean()),ink_se=float(se(q[:,1])),bare_se=float(se(b[:,1])),bright=float(q[:,0].mean())),open(f'{H}/out/SMOOTH22_RULER.json','w')); return float(q[:,0].mean()),float(q[:,1].mean())
def bar(q,yes,no): return yes if q[0]>=.50 and q[1]>.25 else no if q[0]<.25 and q[2]<.50 else 'NOT DECIDED'
def word():
    if os.path.exists(f'{H}/out/SMOOTH22_WORD.json'): sys.exit('read already')
    z=np.load(f'{H}/big/SKIN22_AT.npz'); k0,Ms=z['k'],z['m']; g0=A.lo(np.load(f'{H}/big/SKIN22_ANE.npz')['p']); k=np.load(f'{H}/big/SMOOTH22_AT.npz')['k']; p=np.load(f'{H}/big/SMOOTH22_ANE.npz')['p']; assert len(p)==len(k) and np.isfinite(p).all(); g=A.lo(p); W=S.places(); ns=k0[k0[:,1]==0,0]; D=donors(); hs=np.array([D[int(i)][h] for h in (0,1) for i in k0[k0[:,1]==0,2]]); win=np.array([f'{W[i][5]}{W[i][6]}' for i in k0[k0[:,1]==0,2]]); O={}; w_={a:[] for a in 'nacef'}; f=lambda q:f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'
    c_=[np.abs(g[np.flatnonzero((k[:,0]==n)&(k[:,1]==20))[0]]-g0[np.flatnonzero((k0[:,0]==n)&(k0[:,1]==20))[0]]).max() for n in ns if ((k[:,0]==n)&(k[:,1]==20)).any()]; assert c_ and max(c_)<.05,('the same crop, another answer',c_); say(f'{len(c_)} control crops got the same answer in both packs (largest gap {max(c_):.3f})')
    for less in (False,True):
        a0=np.array([C0.seen(g0[x],Ms[k0[x,0]],less) for x in range(len(k0))]); a1=np.array([C0.seen(g[x],Ms[k[x,0]],less) for x in range(len(k))]); assert np.isfinite(a0).all() and np.isfinite(a1).all(); v=lambda n:np.array([a0[(k0[:,0]==q)&(k0[:,1]==n)][0] for q in ns]); u=lambda n:np.array([a1[(k[:,0]==q)&(k[:,1]==n)][0] for q in ns]); gap=v(0)-(v(1)+v(2))/2; R={}; wide=lambda a_,b_:(a_[0],min(a_[1],b_[1]),max(a_[2],b_[2])); rr=lambda xa,xb:wide(S.ratio((xa+xb)/2,gap,win),S.ratio(np.r_[xa,xb],np.r_[gap,gap],hs))          # windows drawn again, and hosts drawn again: the wider range counts
        say(f'{"INSIDE LESS OUTSIDE" if less else "INSIDE THE OUTLINE"}: {len(ns)} places; real strokes {v(0).mean():+.2f}, bare hosts untouched {np.r_[v(20),v(21)].mean():+.2f} log odds; gap {gap.mean():+.2f}')
        for a,(c,nm) in {**ARMS,**MORE}.items(): R[a]=rr(u(c)-v(20),u(c+1)-v(21)); y=np.r_[u(c),u(c+1)]; say(f'  {a}  {nm:44s} {f(R[a])} of the gap;  answers {y.mean():+.2f};  over 0 at {(y>0).mean():.2f} of {len(y)} (untouched {(np.r_[v(20),v(21)]>0).mean():.2f}, real strokes {(v(0)>0).mean():.2f})')
        ba=rr(u(42)-u(40),u(43)-u(41)); ink=rr(v(22)-v(20),v(23)-v(21)); strange=rr(v(28)-v(20),v(29)-v(21)); say(f"  b less a, what a stroke's mean density adds: {f(ba)};  for comparison, laid on the same hosts: ink's whole skin {f(ink)}, a strange bare skin {f(strange)}"); O[str(less)]=dict(arms=R,b_less_a=ba)
        for a in 'nacef':          # YES only if surely louder than a strange bare skin there (a seam alone isn't it); NO only if real ink's whole skin there is surely louder than the arm
            c={**ARMS,**MORE}[a][0]; q=bar(R[a],'YES','NO'); seam=rr(u(c)-v(28),u(c+1)-v(29)); less_=rr(v(22)-u(c),v(23)-u(c+1)); say(f'  {a} less a strange bare skin {f(seam)};  real ink\'s whole skin less {a} {f(less_)}'); w_[a].append('NOT DECIDED' if (q=='YES' and seam[1]<=0) or (q=='NO' and less_[1]<=0) else q)
    RU=json.load(open(f'{H}/out/SMOOTH22_RULER.json')); o=lambda a:'NOT MEASURED' if a=='f' and RU['ink']>.98 else w_[a][0] if w_[a][0]==w_[a][1] else 'NOT DECIDED'; one=lambda q:{'YES':"BARE PAPYRUS MADE EVEN IN A STROKE'S OUTLINE BRINGS HALF OR MORE OF WHAT INK'S SKIN IS WORTH TO THIS NET",'NO':"EVENNESS ALONE BRINGS THIS NET UNDER A QUARTER OF WHAT INK'S SKIN IS WORTH",'NOT DECIDED':'BARE PAPYRUS MADE EVEN: NOT DECIDED'}[q]; b_=[O[q]['b_less_a'] for q in O]; two="A STROKE'S MEAN DENSITY, ITS PAPYRUS INCLUDED, ADDS TO IT" if all(q[0]>=.25 and q[1]>0 for q in b_) else "A STROKE'S MEAN DENSITY ADDS LITTLE" if all(q[2]<.25 for q in b_) else "WHAT A STROKE'S MEAN DENSITY ADDS: NOT DECIDED"
    say(f'WORD: {one(o("n"))}. {two}. As cut first, a little matter taken (a): {o("a")}. With its own relief (c): {o("c")}. .35 of the way (e): {o("e")}. As much as real ink evens (f): {o("f")}.'); json.dump(dict(O,word=one(o('n')),matter=two,a=o('a'),c=o('c'),e=o('e'),f=o('f')),open(f'{H}/out/SMOOTH22_WORD.json','w'))
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); n=120; y,x=np.indices((n,n)); zz=np.arange(90)[:,None,None]; r=np.random.default_rng(3); f=60+3*np.sin(2*np.pi*y/13.)+gs(r.standard_normal((n,n)),2)*2; R=np.where((zz<f[None])&(zz>12),100+gs(r.standard_normal((90,n,n)),(1,2,2))*60,37.).astype(f4); R[66:70,50:54]=100.; q=S.Patch.__new__(S.Patch); q.set(R,f.astype(f4)); mk=np.zeros((n,n),bool); mk[30:90,30:90]=1; old=S.Patch.mask; S.Patch.mask=lambda s_,m_:mk
    try: nn=neutral(q,None); ch,own=changes(q,None,np.interp(U,U,profile(q,mk&q.ok))+np.where((U*PX>0)&(U*PX<12),20,0)); c=np.s_[45:75,45:75]; col=lambda D:np.abs(np.stack([(q.R+D)[k_][c] for k_ in range(50,56)])).std((1,2)).mean(); add=lambda D:D.sum()/mk.sum()*PX/9.362
    finally: S.Patch.mask=old
    ok(f'a: spread of matter under the face {col(0*ch["a"]):.1f} -> {col(ch["a"]):.1f}, matter added {add(ch["a"]):+.2f} grey px a column',col(ch['a'])<.35*col(0*ch['a']) and abs(add(ch['a']))<1.5); ok(f'n adds or takes nothing in all ({add(nn):+.3f} grey px a column; a {add(ch["a"]):+.2f}) and is as even ({col(nn):.1f})',abs(add(nn))<.05 and col(nn)<.35*col(0*nn)); ok(f"b adds the stroke's extra matter: {add(ch['b'])-add(ch['a']):+.1f} (20 grey over 12 um = {20*12/9.362:+.1f})",abs(add(ch['b'])-add(ch['a'])-20*12/9.362)<6)
    top=lambda D:SF.faces((q.R+D).astype(f4),68.,58.,40,(0,0,0))[1][c]; ok(f'c keeps the relief ({np.corrcoef(np.nan_to_num(top(ch["c"]),nan=60.).ravel(),q.f[c].ravel())[0,1]:.2f}), a levels it (spread {np.nanstd(top(ch["a"])-q.lvl[c]):.2f} layers, before {q.rel[c].std():.2f})',np.nanstd(top(ch['a'])-q.lvl[c])<.4*q.rel[c].std()); ok(f'd takes away only the loose lump ({ch["d"][66:70,50:54].mean():.0f} grey there, {np.abs(ch["d"][:58]).max():.1f} under the face)',ch['d'][67:69,51:53].mean()<-30 and np.abs(ch['d'][:55]).max()<3)
    D=donors(); k=np.load(f'{H}/big/SKIN22_AT.npz')['k']; ok(f'{len(D)} places with two hosts each; all {len(np.unique(k[:,2]))} of the pack among them',all(int(i) in D and len(D[int(i)])==2 for i in np.unique(k[:,2]))); ok('the bars',bar((.8,.5,1.1),'YES','NO')=='YES' and bar((.1,-.1,.3),'YES','NO')=='NO' and bar((.6,.1,1.1),'YES','NO')=='NOT DECIDED')
if __name__=='__main__': dict(cut=cut,cut2=cut2,word=word,test=test,ruler=ruler)[mode]()
