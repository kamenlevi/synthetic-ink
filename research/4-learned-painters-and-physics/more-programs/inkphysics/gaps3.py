"""gaps3.py spread | tune | planted | look : DOES THE SCAR FADE WHERE THE SOOT IS THIN? (the test page; question E of the council.) The 27 finely scanned patches of PHerc 0139 stored since the first night (1.2 mm each, 17 windings, outlines open). No net, no download.
Boxes of .15 mm. INK: 90 % or more drawn ink; BARE: 95 % or more drawn bare and .08 mm off any drawn ink; face found on 80 % or more. SOOT of a box = skin grey (3 to 8 um under the written face) less what the sheet beneath and the thickness explain (gaps2.py slopes), less its patch's bare mean. In every patch the ink boxes are cut into thirds by soot, PALE, MIDDLE, DARK, and so are the bare boxes (papyrus' own link between brightness and pattern).
SCAR of a third = ruler of the ink third less ruler of the bare third of the same rank, summed over patches. Rulers: TIE = likeness of the patterns 3 and 9 um deep, waves 28 to 112 um (the word rests on it); STRIPES = (Jyy - Jxx)/(Jyy + Jxx), waves 38 to 77 um; HEIGHT = likeness of the face's fine height with the grey 14 um beneath, waves 40 to 160 um. F = scar in PALE / scar in DARK.
spread: only the soot of the boxes, no ruler of the scar: TRUE spread = variance of the ink boxes less variance of the bare boxes, inside patches (the lead's condition, 25 Dec). Under a fifth of the ink boxes' variance, or not surely above 0: CAN'T TELL, no look.
tune, planted (rebuilt 25 Dec after the reader's eight points): film B laid by the computer on ALL free bare papyrus of the 27 patches and of 27 purely bare patches of the same sheets; the laid boxes of one set of .3 mm stripes stand against the UNTOUCHED boxes of the other set, and the other way round. S: the AMOUNT of film changes from spot to spot, its cut follows it; share and spread tuned until mean and true variance of its soot (the same boxes with and without film) are the real ones within 10 %. N: the same film with a constant amount; the real soot's true spread is added to the boxes' soot by lot, in the sorting only: a scar that is the same whatever the soot.
BARE THIRDS: papyrus inside the inked thirds is sorted less sharply than bare papyrus by itself, by K = root(variance of bare / variance of inked boxes); so the bare ruler used is bare mean + K x (third - mean).
look: once."""
import sys,json,time,os,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,gaps2 as G; from scipy import ndimage as ndi
H=G.H; CA='TMP'; f4=np.float32; N=31; WD=json.load(open(f'{H}/out/WIND.json')); K=('n','skin','deep','th','jx','jy','c0','u0','v0','c1','u1','v1','ch','uh','vh'); say=lambda x:print(x,flush=True)
def box(a): h,w=a.shape[0]//N*N,a.shape[1]//N*N; return a[:h,:w].reshape(h//N,N,w//N,N).sum((1,3))
def boxes(V,top,bot,lab,sel=None):
    """-> kind [boxes] (1 ink, 0 bare, -1 neither), sums [boxes, K]"""
    o=G.maps(V,top,bot); ok=o['ok']; g=np.where(ok,bot,0); w=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); y,x=np.indices(ok.shape); z=np.clip(g-14./G.F2,0,len(V)-1.001); i=z.astype(int); b14=V[i,y,x]*(1-z+i)+V[i+1,y,x]*(z-i); h=[w(g,s1)-w(g,s2) for s1,s2 in ((1.9,7.6),)][0]; q=[w(b14,s1)-w(b14,s2) for s1,s2 in ((1.9,7.6),)][0]; o.update(n=np.ones(ok.shape),ch=-h*q,uh=h*h,vh=q*q)          # -h: layer numbers grow outwards at this face
    S=np.stack([box(np.where(ok,o[k],0)) for k in K],-1); far=ndi.distance_transform_edt(lab!=1)>=17 if (lab==1).any() else np.ones(lab.shape,bool); t=N*N; ink=box((lab==1)*1.)/t>=.9; bare=box(((lab==0)&far)*1.)/t>=.95; good=S[...,0]/t>=.8; kind=np.where(good&ink,1,np.where(good&bare,0,-1)); return kind.ravel(),S.reshape(-1,len(K))
def soot(S,B): n=S[:,0]; return S[:,1]/n-B['deep']*S[:,2]/n-B['th']*S[:,3]/n
def rul(T):
    """rulers of a sum of boxes"""
    k={a:T[...,i] for i,a in enumerate(K)}; return np.stack([.5*(k['c0']/np.sqrt(k['u0']*k['v0'])+k['c1']/np.sqrt(k['u1']*k['v1'])),(k['jy']-k['jx'])/(k['jy']+k['jx']),k['ch']/np.sqrt(k['uh']*k['vh'])],-1)
def thirds(s,r=None): q=np.argsort(np.argsort(s if r is None else r.permutation(len(s)))); return np.minimum(3*q//max(len(s),1),2)
def patch(kind,S,B,r=None):
    """-> sums [2 (ink, bare), 3 thirds, K], mean soot [3], boxes"""
    a,b=np.flatnonzero(kind==1),np.flatnonzero(kind==0)
    if len(a)<6 or len(b)<6: return None
    s=soot(S,B); m=s[b].mean(); ta,tb=thirds(s[a],r),thirds(s[b]); return np.array([[S[a[ta==k]].sum(0) for k in range(3)],[S[b[tb==k]].sum(0) for k in range(3)]]),np.array([s[a[ta==k]].mean()-m for k in range(3)]),np.array([s[b[tb==k]].mean()-m for k in range(3)]),(len(a),len(b))
def eff(T,K_):
    """T [2, 3, K] sums -> scar [3 thirds, 3 rulers], bare thirds sharpened back by K_"""
    R=rul(T); m=rul(T[1].sum(0)); return R[0]-(m+K_*(R[1]-m))
def verdict(P,wd,lab,K_,seed=1):
    """-> dict of rulers: F, range, and what the word needs"""
    T=np.array([p[0] for p in P]); r=np.random.default_rng(seed); e=eff(T.sum(0),K_); raw=eff(T.sum(0),1.); u=sorted(set(wd)); by=[np.flatnonzero(np.array(wd)==w) for w in u]; B=np.array([eff(T[np.concatenate([by[j] for j in r.integers(0,len(u),len(u))])].sum(0),K_) for _ in range(2000)]); q=B[:,0]/np.where(np.abs(B[:,2])<1e-4,np.nan,B[:,2]); so=np.mean([p[1] for p in P],0); sb=np.mean([p[2] for p in P],0); say(f'\n{lab}: {len(P)} pieces, {len(u)} windings, inked boxes {sum(p[3][0] for p in P)}, bare {sum(p[3][1] for p in P)}; soot PALE MIDDLE DARK {so.round(1).tolist()} (bare thirds {sb.round(1).tolist()}, K {K_:.2f})'); R={}
    for k,n in enumerate(('TIE','STRIPES','HEIGHT')): lo,hi=np.nanpercentile(q[:,k],(5,95)); say(f'  {n:8s} scar PALE {e[0,k]:+.3f} +-{B[:,0,k].std():.3f} | MIDDLE {e[1,k]:+.3f} +-{B[:,1,k].std():.3f} | DARK {e[2,k]:+.3f} +-{B[:,2,k].std():.3f} | F {e[0,k]/e[2,k]:+.2f} [{lo:+.2f}, {hi:+.2f}] | with K 1: {raw[0,k]:+.3f} {raw[1,k]:+.3f} {raw[2,k]:+.3f}'); R[n]=dict(F=float(e[0,k]/e[2,k]),lo=float(lo),hi=float(hi))
    return R,B[:,:,0]
C0,C1=20,90
class Bare:
    """a patch's free bare papyrus: untouched boxes, and films laid on all of it"""
    def __init__(s,l):
        import mach as M,fineink as FI
        f=f'{CA}/{os.path.basename(M.pf(l))}'; F=np.load(M.pf(l))['F2']; s.h,s.w=F.shape[1]//2*2,F.shape[2]//2*2; s.F=F[C0:C1,:s.h,:s.w].copy()
        if os.path.exists(f): z=dict(np.load(f))
        else: import surf as SF; V0=SF.binned(F[:,:s.h,:s.w].astype(f4)); tp,bt=SF.faces(V0,68.,54.-.04*9.362/2.399); z=dict(V=V0*2,lab=np.zeros(tp.shape,np.uint8),top=tp,bot=bt,sh=np.array([.04,.38,.38,1.]))          # a host patch: bare all over
        L=z['lab']; s.free=(L==0)&(ndi.distance_transform_edt(L!=1)>=17); s.bot,s.sh=z['bot']-C0,z['sh']; V=z['V'].astype(f4)[C0:C1]/2; lb=np.where(s.free,0,255).astype(np.uint8); s.k0,s.S0=boxes(V,z['top']-C0,s.bot,lb); n=L.shape[1]//N; s.half=np.tile((np.arange(n)//2)%2,L.shape[0]//N); s.RHO=FI.matter2(s.F)[0].astype(np.float16)
    def film(s,par,seed):
        """-> kind (0 where a full free box, else -1), sums, same boxes as the untouched ones"""
        import fineink as FI,surf as SF
        up=lambda a:np.kron(a,np.ones((2,2)))[:s.h,:s.w]; D,_=FI.change(s.F,up(s.bot),up(s.free*1.),par,seed,s.RHO.astype(f4)); V1=SF.binned(s.F.astype(f4))+SF.binned(FI.to_fine(D)); top,bot=SF.faces(V1,68.,54.-s.sh[0]*9.362/2.399-C0); return boxes(V1,top,bot,np.where(s.free,0,255).astype(np.uint8))
def pieces(b,film,B,x=0.,r=None):
    """laid boxes of one set of stripes against untouched ones of the other, both ways round -> list of (kind, sums); x: spread added to the laid boxes' soot by lot"""
    kf,Sf=film; Sf=Sf.copy()
    if x: Sf[:,1]+=Sf[:,0]*r.normal(0,x,len(Sf))
    o=[]
    for h in (0,1): i=(b.half==h)&(kf==0)&(b.k0==0); j=(b.half!=h)&(b.k0==0); o.append((np.r_[np.ones(i.sum(),int),np.zeros(j.sum(),int)],np.concatenate([Sf[i],b.S0[j]])))
    return o
def added(b,film,B): i=(film[0]==0)&(b.k0==0); a,c=soot(film[1][i],B),soot(b.S0[i],B); return a,c
def spread(Z,B):
    """[(kind, sums)] -> variance of ink boxes, of bare boxes, inside patches; mean soot; by patch"""
    o=[]
    for kd,S in Z:
        a,b=kd==1,kd==0
        if a.sum()>=6 and b.sum()>=6: s=np.full(len(kd),np.nan); q=kd>=0; s[q]=soot(S[q],B); o.append((s[a].var(ddof=1)*(a.sum()-1),a.sum()-1,s[b].var(ddof=1)*(b.sum()-1),b.sum()-1,s[a].mean()-s[b].mean()))
    return np.array(o)
def vv(o): return o[:,0].sum()/o[:,1].sum(),o[:,2].sum()/o[:,3].sum(),np.average(o[:,4],weights=o[:,1])
if __name__=='__main__':
    import mach as M; B=json.load(open(f'{H}/out/GAPS_slopes.json')); LS=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f'{H}/{f}')) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}')]; t=time.time(); r=np.random.default_rng(5); FB=json.load(open(f'{H}/out/INK_FILM_B.json')); a=sys.argv[1]
    def hosts(n):
        """n purely bare patches of the same sheets, by lot, at most two a winding"""
        L=json.load(open(f'{H}/out/BARE92.json')); o=[];c={}
        for i in np.random.default_rng(92).permutation(len(L)):
            w=WD.get(L[i][0])
            if w is not None and c.get(w,0)<2 and os.path.exists(M.pf(L[i])) and len(o)<n: o.append(L[i]); c[w]=c.get(w,0)+1
        return o
    fS=f'{H}/out/GAPS_spread.json'; fT=f'{H}/out/GAPS_tuned.json'
    def real():
        for l in LS: z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); yield l,boxes(z['V'].astype(f4)/2,z['top'],z['bot'],z['lab'])
    if a=='spread':
        o=spread([k for _,k in real()],B); vi,vb,m=vv(o); q=np.array([(lambda x:x[0]-x[1])(vv(o[r.integers(0,len(o),len(o))])) for _ in range(2000)]); lo,hi=np.percentile(q,(5,95)); rel=(vi-vb)/vi; w="CAN'T TELL: the real soot hardly varies, no look" if lo<=0 or rel<.2 else 'GO ON'; json.dump(dict(ink=vi,bare=vb,true=vi-vb,mean=m,rel=rel,word=w),open(fS,'w')); say(f'{len(o)} patches. Soot of the boxes inside a patch: mean {m:+.2f} greys; spread of ink boxes {vi**.5:.2f}, of bare boxes {vb**.5:.2f}; TRUE spread {max(vi-vb,0)**.5:.2f} (variance {vi-vb:.1f} [{lo:.1f}, {hi:.1f}]), {rel:.2f} of the ink boxes\' variance is soot\n{w}  {time.time()-t:.0f}s')
    MD=lambda f:__import__('hashlib').md5(open(f'{H}/{f}','rb').read()).hexdigest(); FILES=('the test page','code/gaps3.py','code/gaps2.py','code/fineink.py','code/surf.py','out/INK_FILM_B.json','out/GAPS_slopes.json','out/GAPS_spread.json')
    if a=='md5': open(f'{H}/FILED_SOOT.md5','w').write(''.join(f'{MD(f)} {f}\n' for f in FILES)); say(open(f'{H}/FILED_SOOT.md5').read())
    if a in ('tune','planted','look'):
        for line in open(f'{H}/FILED_SOOT.md5'): m,f=line.split(); assert MD(f)==m,'changed since it was filed: '+f
        assert open(f'{H}/FILED_SOOT_READ.txt').read().startswith('MAY RUN\n') and MD('the test page') in open(f'{H}/FILED_SOOT_READ.txt').read() and MD('code/gaps3.py') in open(f'{H}/FILED_SOOT_READ.txt').read(),'the reader comes first'; W=json.load(open(fS)); assert W['word']=='GO ON'; want,wm=W['true'],W['mean']; film=lambda share,vary:dict(FB,share=share,vary=vary,spot=0.)
    if a=='tune':
        BB=[Bare(l) for l in hosts(27)[::4][:7]]; sh,va=.30,1.3; say(f'{len(BB)} patches made ready {time.time()-t:.0f}s'); good=False
        for step in range(5):
            A_=[added(b,b.film(film(sh,va),n),B) for n,b in enumerate(BB)]; dv=sum(((x-x.mean())**2).sum()-((y-y.mean())**2).sum() for x,y in A_)/sum(len(x)-1 for x,_ in A_); dm=sum((x-y).sum() for x,y in A_)/sum(len(x) for x,_ in A_); say(f'S: share {sh:.3f}, spread {va:.2f}: mean soot {dm:+.2f} (wanted {wm:.2f}), true variance {dv:.1f} (wanted {want:.1f})  {time.time()-t:.0f}s'); good=abs(dm/wm-1)<=.1 and abs(dv/want-1)<=.1
            if good: break
            sh=float(np.clip(sh*wm/max(dm,.5),.05,.95)); va=float(np.clip(va*np.sqrt(want/max(dv,want/9))*dm/wm,.1,4.))
        shN=.30
        for step in range(3):
            A_=[added(b,b.film(film(shN,.05),n),B) for n,b in enumerate(BB[::3])]; dm=sum((x-y).sum() for x,y in A_)/sum(len(x) for x,_ in A_); say(f'N: share {shN:.3f}: mean soot {dm:+.2f}  {time.time()-t:.0f}s')
            if abs(dm/wm-1)<=.1: break
            shN=float(np.clip(shN*wm/max(dm,.5),.05,.95))
        assert good and abs(dm/wm-1)<=.1,'not tuned: no planted case, no look'; json.dump(dict(S=[sh,va],N=shN),open(fT,'w')); say(f'TUNED S {sh:.3f} {va:.2f}, N {shN:.3f}  {time.time()-t:.0f}s')
    if a=='planted':
        from types import SimpleNamespace as SN
        T=json.load(open(fT)); Z=dict(S=[],N=[]); wd=[]; ex=[]; en=[]; KE_=[]; r=np.random.default_rng(6); LL=LS+hosts(27); pool=lambda E:(sum((x-y).sum() for x,y in E)/sum(len(x) for x,_ in E),sum(((x-x.mean())**2).sum()-((y-y.mean())**2).sum() for x,y in E)/sum(len(x)-1 for x,_ in E))
        for n,l in enumerate(LL):
            b=Bare(l); fs=b.film(film(*T['S']),100+n); fn=b.film(film(T['N'],.05),100+n); ex.append(added(b,fs,B)); en.append(added(b,fn,B)); KE_.append((SN(half=b.half,k0=b.k0,S0=b.S0),fs,fn)); wd+=[WD[l[0]]]*2
            if n%5==0: say(f'{n+1} of {len(LL)}, free boxes {int((b.k0==0).sum())} {time.time()-t:.0f}s')
        ex=[e for e in ex if len(e[0])>1]; en=[e for e in en if len(e[0])>1]; (dm,dv),(nm_,nv)=pool(ex),pool(en); x=max(want-nv,0)**.5          # a constant film hides part of the papyrus' own spread; what is added by lot fills the real true spread up
        for b,fs,fn in KE_: Z['S']+=pieces(b,fs,B); Z['N']+=pieces(b,fn,B,x,r)
        say(f'S on all patches: mean soot {dm:+.2f} (real {wm:.2f}), true variance {dv:.1f} (real {want:.1f}); N: mean {nm_:+.2f}, variance {nv:+.1f} before {x*x:.1f} are added by lot'); O={}
        for k in ('S','N'):
            vi,vb,m=vv(spread(Z[k],B)); P=[(patch(kd,S,B),w) for (kd,S),w in zip(Z[k],wd)]; P=[(p,w) for p,w in P if p is not None]; O[k],_=verdict([p for p,_ in P],[w for _,w in P],{'S':'PLANTED S, the cut follows the soot','N':'PLANTED N, the cut is the same whatever the soot'}[k],(vb/vi)**.5); say(f'  variance of the laid boxes {vi:.1f}, of the bare {vb:.1f} (real {W["ink"]:.1f}, {W["bare"]:.1f}); mean soot {m:+.2f}')
        s_,n_=O['S']['TIE'],O['N']['TIE']; bar=(s_['F']+n_['F'])/2; ok=s_['hi']<bar<n_['lo'] and (.8<=n_['F']<=1.25) and abs(dm/wm-1)<=.2 and abs(dv/want-1)<=.35; O.update(bar=bar,ok=bool(ok)); json.dump(O,open(f'{H}/out/GAPS_planted.json','w')); say(f'\nBAR {bar:+.2f} (S {s_["F"]:+.2f} [{s_["lo"]:+.2f}, {s_["hi"]:+.2f}], N {n_["F"]:+.2f} [{n_["lo"]:+.2f}, {n_["hi"]:+.2f}])\nTOLD APART, and F of N between .8 and 1.25: {"YES, the look may come" if ok else "NO: CANNOT TELL, no look"}\nDONE {time.time()-t:.0f}s')
    if a=='look':
        Z=json.load(open(f'{H}/out/GAPS_planted.json')); assert Z['ok'],'no look'; assert not os.path.exists(f'{H}/out/GAPS_look.json'),'looked already'; P=[];wp=[]
        for l,(kd,S) in real():
            p=patch(kd,S,B)
            if p is not None: P.append(p); wp.append(WD[l[0]])
        R,E_=verdict(P,wp,'THE LOOK: real ink',(W['bare']/W['ink'])**.5); bar=Z['bar']; D_=E_[:,0]-bar*E_[:,2]; lo,hi=np.percentile(D_,(5,95)); pale,dark=np.percentile(E_[:,0],95),np.percentile(E_[:,2],95); w='CANNOT TELL'
        if hi<0 and pale<0: w="THE SCAR DOESN'T FOLLOW THE SOOT" if R['TIE']['hi']>=1 else 'THE SCAR FOLLOWS THE SOOT ONLY IN PART'
        if lo>0 and dark<0: w='THE SCAR FOLLOWS THE SOOT'
        json.dump(dict(R,word=w,bar=bar,diff=[float(lo),float(hi)]),open(f'{H}/out/GAPS_look.json','w')); say(f'\nbar {bar:+.2f}; PALE less bar x DARK: 90 % between {lo:+.3f} and {hi:+.3f} (under 0 = more scar than soot explains)\nWORD (on TIE): {w}   {time.time()-t:.0f}s')
