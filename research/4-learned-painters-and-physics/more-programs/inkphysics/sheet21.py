"""sheet21.py targets | tune | list | cut | word | test (fifth version, after three fresh readers, 31 points) : DOES THE BEST NET HEAR INK CALCULATED THE WAY REAL INK LOOKS IN THE FINE SCAN, ON PAPYRUS NO FORM EVER TOUCHED? (the test page; PHerc 0139, open windows only). The one form asked about is sheet350: large even plates (.35 mm) with sharp borders and a few thin cracks, solid ink, 8 um thick.
targets  real ink's marks once more on every open window that holds enough ink, by the same ruler (choose10.sums, marks), and how often the face is lost under ink -> out/S21_targets.json
tune     no net: height, share and density of sheet350 on the 18 hosts of the test page, held to those marks; frozen -> out/S21_form.json
list     (then code/final21.py puts the checker's word in: out/S21_FINAL.json, windows the test page reads too last) fresh hosts by lot: bare places on open windows of windings the FINAL net never met, windows on which none of the physical forms was ever laid, one a window -> out/S21_LIST.json (for the checker's eye before anything is fetched)
cut      place by place, each kept in big/S21_PART (it can be stopped and started again at any place): fetch the public 2.4 um scan, check the road (ground) and the ink's place (lies), lay two real strokes' outlines, all arms, delete the patch -> big/S21_PACK.npz; the marks on these hosts = THE GATE -> out/S21_gate.json, before the net is asked
word     the bars of the rule"""
import sys,os,json,time,shutil; mode=sys.argv[1] if len(sys.argv)>1 else 'test'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,hashlib,pub,forms10 as X,fineink as FI,form3 as F,form4 as A,patch as P,surf as SF,mach as M,choose10 as C0,skin11 as S1,smooth12 as S2; from scipy import ndimage as ndi
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; I=C0.I; N=F.N; KEYS=('bright','strength','lost','lines','calm','alike','kept'); NEED=20
TOL=lambda R:dict(bright=.5*R['bright'][0],strength=.07,lost=.6*R['lost'][0],lines=.20,calm=.07,alike=.03,kept=.04)          # how far a form's mark may lie from real ink's
ARMS={-1:'untouched',0:'SHEET350',1:'my old film B',2:"real strokes' own pattern",3:'bare pattern',4:"the sheet's fine pattern alone",5:"the host's own pattern laid the same way",6:'the same plates WITHOUT INK (matter only evened out)',9:'cracknet120',10:'cracknet120 without ink (matter only evened out)',14:'the same plates TORN OUT of the skin (air, no ink)',15:'BARE papyrus, the whole stroke made even, nothing added'}
OTHER={1:'filmB',9:'cracknet120'}
closed=lambda f:os.path.exists(f'{H}/{f}') and sys.exit(f'{f} stands already')
def targets():
    closed('out/S21_form.json'); W,v=F.windows(); r=np.random.default_rng(21); by={}; t=time.time(); J_=[];B=[];ka=[];kb=[];ws=[]
    for i in r.permutation(len(W)):
        q=W[i]; w=F.WD.get(q[0])
        if w is None or by.get(w,0)>=12: continue
        L=np.asarray(P.label(q[5],q[6])); J1=L==1; b_,y,x=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512)))
        if b_<.05: continue
        V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; hole=V.min(0)==0; _,g,p,s,_=F.flat(V); far=ndi.distance_transform_edt(~J1)[y:y+512,x:x+512]>=8; J=l==1; E=F.er(J)&~hole; mi=E&g
        if E.sum()<4000 or mi.sum()<1000: continue
        b=np.zeros(10); n=0; nb=db=0
        for sft in ((128,0),(0,128),(256,128),(128,256)):
            m0=np.roll(E,sft,(0,1))&(l==0)&far&~hole; m=m0&g
            if m0.sum()>2000 and m.sum()>500: b+=C0.sums(F.step(p,np.roll(J,sft,(0,1)),m),s,m); n+=1; nb+=m.sum(); db+=m0.sum()
        if n and nb/db>=.80: a=C0.sums(F.step(p,J,mi),s,mi); J_.append(a/a[0]); B.append(b/b[0]); ka.append(mi.sum()/E.sum()); kb.append(nb/db); ws.append(w); by[w]=by.get(w,0)+1
        if len(ws)%20==0: say(f'{len(ws)} pieces {time.time()-t:.0f}s')
    J_,B,ka,kb,ws=map(np.array,(J_,B,ka,kb,ws)); f=lambda j:dict(C0.marks(J_[j].sum(0),B[j].sum(0)),kept=float(ka[j].mean()/kb[j].mean())); m0=f(np.arange(len(ws))); u=np.unique(ws); R=[f(np.concatenate([np.flatnonzero(ws==a) for a in r.choice(u,len(u))])) for _ in range(1000)]; O={k:(m0[k],*map(float,np.percentile([q[k] for q in R],(2.5,97.5)))) for k in m0}; json.dump(dict(marks=O,pieces=len(ws),windings=len(u)),open(f'{H}/out/S21_targets.json','w')); say(f'{len(ws)} pieces, {len(u)} windings, face known on {ka.mean():.3f} of inked and {kb.mean():.3f} of bare px. REAL INK AGAINST BARE PAPYRUS: '+', '.join(f'{k} {a:+.3f} [{b:+.3f}, {c:+.3f}]' for k,(a,b,c) in O.items())+f'  {time.time()-t:.0f}s')
real=lambda:json.load(open(f'{H}/out/S21_targets.json'))['marks']
def off(m,R): t=TOL(R); return {k:(m[k]-R[k][0])/t[k] for k in KEYS}
def gate(m,R): return bool(max(abs(q) for q in off(m,R).values())<=1)
def tune():
    closed('out/S21_form.json'); R=real(); L=json.load(open(f'{H}/out/BARE92.json')); q=json.load(open(f'{H}/out/F20_hosts.json')); Ms,_,big=C0.outlines(); r=np.random.default_rng(41); t=time.time(); HS=[C0.Host(L,j,Ms[big[r.integers(len(big))]]) for j in q['choose']+q['test']]; S0=sum(h.S0/h.S0[0] for h in HS); best=None
    K0=np.mean([(under(h)&h.f0[1]).sum()/under(h).sum() for h in HS])
    for top in (3.,0.,-3.):
        for share in (.4,.5,.6,.7,.8):
            D=[plates(h,share,top,1400+n) for n,h in enumerate(HS)]; m=C0.solve(HS,D,S0,R['bright'][0],105.,125.); m['kept']=float(np.mean([both(h,h.made(d,m['rho']))[1] for h,d in zip(HS,D)])/K0); z=max(abs(a) for a in off(m,R).values()); say(f'  top {top:+.0f} um, share {share:.2f}, density {m["rho"]:.0f}: '+' '.join(f'{k} {m[k]:+.2f}' for k in KEYS)+f'  farthest mark {z:.2f} of what is allowed{" PASSES" if z<=1 else ""}{" (density at its limit)" if m["rho"] in (105.,125.) else ""}  {time.time()-t:.0f}s')
            if best is None or z<best[0]: best=(z,share,top,m)
    json.dump(dict(share=best[1],top=best[2],rho=best[3]['rho'],marks=best[3],farthest=best[0]),open(f'{H}/out/S21_form.json','w')); say(f'FROZEN: sheet350, top {best[2]:+.0f} um, share {best[1]:.2f}, density {best[3]["rho"]:.0f}'+('' if best[0]<=1 else ' (nothing passes on the old hosts; the nearest is asked)'))
def list_():
    closed('out/S21_LIST.json'); W,v=F.windows(); LB=json.load(open(f'{H}/out/BARE92.json')); used={(LB[int(j)][5],int(LB[int(j)][6])) for j in json.load(open(f'{H}/out/F20_ground.json'))}|{(l[5],int(l[6])) for l in LB if F.WD.get(l[0]) in F.NEVER}; T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); r=np.random.default_rng(2125); O=[]; n={}; old=[(l[0],int(l[1])+int(l[3]),int(l[2])+int(l[4])) for l in LB]; clear=lambda s_,a,b:not any(s_==q[0] and abs(a-q[1])<200 and abs(b-q[2])<200 for q in old)
    for i in r.permutation(len(W)):
        w=W[i]; wd=F.WD.get(w[0])
        if wd not in F.NEVER or wd in T or (w[5],int(w[6])) in used or n.get(wd,0)>=8: continue
        b=np.asarray(P.label(w[5],w[6])); V=v[w[5]][w[6]]; c=[(y,x) for y in range(24,1024-152+1,64) for x in range(24,1024-152+1,64) if int(w[2])+x<5300 and (b[y-24:y+152,x-24:x+152]==0).mean()>.97 and not (b[y-24:y+152,x-24:x+152]==1).any() and clear(w[0],int(w[1])+y,int(w[2])+x)]; r.shuffle(c)
        for y,x in c[:12]:
            Q=np.asarray(V[:,y-16:y+144,x-16:x+144])
            if (Q.min(0)==0).sum()>50: continue
            f,g=F.flat(Q)[:2]
            if g[32:128,32:128].mean()>=.80 and 7<=np.median(f[32:128,32:128])<=12.5: O.append([w[0],int(w[1]),int(w[2]),int(y),int(x),w[5],int(w[6]),wd]); n[wd]=n.get(wd,0)+1; old.append((w[0],int(w[1])+int(y),int(w[2])+int(x))); break
        if len(O)==36: break
    json.dump(O,open(f'{H}/out/S21_LIST.json','w')); say(f'{len(O)} fresh places, one a window, by winding {n}')
class Bad(Exception): pass
def bad(t): raise Bad(t)
class Host21(C0.Host):
    """a fresh host: as choose10.Host, but lined up here (mach.rough), nothing written to the old folders"""
    def __init__(s,l,J,old=None):
        if old is None: d=np.load(M.pf(l)); d={k:d[k] for k in d.files}; sh,s.r,_=M.rough(d,'F2',(0,0,0)); s.sh=np.asarray(sh)[:3]; s.r>=.8 or bad(f'scans not lined up ({s.r:.2f})'); s.at,s.fat=d['at'],d['F2at']; F2=d['F2']; h,w=F2.shape[1]//2*2,F2.shape[2]//2*2; F2=F2[:,:h,:w]; s.C=d['C'][6:23].copy(); s.f0=F.flat(s.C[:,8:168,8:168]); s.fine=SF.binned(F2.astype(f4)); q_=S1.Patch.__new__(S1.Patch); q_.at,q_.fat,q_.sh,q_.shape0=s.at,s.fat,s.sh,s.fine.shape[1:]; s.bot=SF.faces(s.fine,68.,((q_.mask(np.pad(s.f0[0],8,mode='edge'))-7.5+s.sh[0])*9.362/X.PX+50.)[None])[1]; R=FI.matter2(F2)[0]; s.R=(R[:,::2,::2]+R[:,1::2,::2]+R[:,::2,1::2]+R[:,1::2,1::2])/4
        else: s.r,s.sh,s.at,s.fat,s.C,s.f0,s.fine,s.bot,s.R=(getattr(old,k) for k in ('r','sh','at','fat','C','f0','fine','bot','R'))
        s.l=l; s.j=int(l[1])*7+int(l[2])+int(l[3])*3+int(l[4])          # s.j only seeds the grain
        s.outline(J)
    def outline(s,J):
        m=np.zeros((176,176),bool); m[8:168,8:168]=J; ny,nx=s.R.shape[1:]; yy,xx=(np.clip(np.round(P.f2c(2*np.arange(n)+.5+s.fat[a],'F2')-s.sh[a+1]-s.at[a]).astype(int),0,175) for a,n in ((0,ny),(1,nx))); mf=m[np.ix_(yy,xx)]; (mf&np.isfinite(s.bot)).sum()>=max(400,.6*mf.sum()) or bad('fine face known on less than .6 of the outline'); s.b=X.box(s.bot,mf,s.R.shape[0]); b=s.b; c=np.s_[b[0]:b[1],b[2]:b[3],b[4]:b[5]]; s.RHO=s.R[c]; s.face=(s.bot[c[1:]]-b[0]).astype(f4); s.m=mf[c[1:]]; s.J=J; s.V=s.C[:,8:168,8:168]; s.i=F.er(J&A.BOX&s.f0[1]); s.S0=C0.sums(F.step(s.f0[2],J,s.i),s.f0[3],s.i); s.GR={}
    def holes(s,name,share,seed):
        """only what a form takes away (cracks, hollows) at the very places the inked form has them; no ink"""
        p=X.FORMS[name]; rng=np.random.default_rng([seed,sum((i+1)*ord(c) for i,c in enumerate(name))]); mask=s.m; sh=mask.shape; PX,LP=X.PX,X.LP; ok=np.isfinite(s.face); f=np.where(ok,s.face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/LP).astype(f4); f=np.where(ok,f,lv); z=np.arange(s.RHO.shape[0],dtype=f4)[:,None,None]; m=(gs(mask.astype(f4),12/LP)*(gs(ok*1.,1.5)>.5)).astype(f4)
        if p['k']=='net': d,_=X.cracks(sh,p['L'],rng); c=1/(1+np.exp(np.clip((d-p['w']/2)/1.5,-60,60))); on=X.patches(sh,250.,share,rng,0,mask); D=X.slab(z,(f-10/PX)[None],f[None]+3)*(on*c)[None]*(X.AIR-s.RHO)
        elif p['k']=='blister': h=X.crumbs(sh,p['L'],share,rng,mask); D=X.slab(z,(lv-(8+10*h)/PX)[None],(lv-8/PX)[None])*np.clip(h*8,0,1)[None]*(X.AIR-s.RHO)
        return X.machine((D*m[None]).astype(f4),s.b[0],2*s.b[2],2*s.b[4],s.at,s.fat,s.sh)
def plates(h,share,top,seed,torn=False):
    """sheet350 of forms10 (cells of 300 um, cracks of 8 um, patches of .35 mm, 8 um thick) with its top `top` um over the levelled face (there: 3): the coarse change is base + density x slope; torn: everything from the plates' lower side outwards, for air instead of ink"""
    p=X.FORMS['sheet350']; PX,LP=X.PX,X.LP; rng=np.random.default_rng([seed,sum((i+1)*ord(c) for i,c in enumerate('sheet350'))]); mask,RHO=h.m,h.RHO; sh=mask.shape; ok=np.isfinite(h.face); f=np.where(ok,h.face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/LP).astype(f4); z=np.arange(RHO.shape[0],dtype=f4)[:,None,None]; m=(gs(mask.astype(f4),12/LP)*(gs(ok*1.,1.5)>.5)).astype(f4)
    if 12. not in h.GR: h.GR[12.]=X.grain(RHO.shape,np.random.default_rng([h.j,12,seed]),12.)
    d,_=X.cracks(sh,p['L'],rng); cov=X.patches(sh,p['P'],share,rng,0,mask); on=cov/(1+np.exp(-np.clip((d-p['w']/2)/1.5,-60,60))); up=lv+top/PX; a=X.slab(z,(up-8/PX)[None],(np.maximum(up,np.where(ok,f,lv)+3) if torn else up)[None])*on[None]*m[None]
    return [X.machine(q.astype(f4),h.b[0],2*h.b[2],2*h.b[4],h.at,h.fat,h.sh) for q in (a*((0. if torn else 10.*h.GR[12.])-RHO),a)]
under=lambda h:F.er(h.J&A.BOX)&(h.V.min(0)>0)
def both(h,V):
    """the sums for the marks, and the share of the outline's px on which the face is known (as targets() counts it for real ink)"""
    f=F.flat(V[:,8:168,8:168]); k=h.i&f[1]; E=under(h); return C0.sums(F.step(f[2],h.J,k),f[3],k),(E&f[1]).sum()/E.sum()
def evened(h):
    """bare papyrus whose skin (25 um under the level to 30 um over it) is made even inside the outline: a level face, at every depth the mean matter of this very place, exactly no matter added or taken: the test page's arm n on fresh windows"""
    p=S1.Patch.__new__(S1.Patch); p.at,p.fat,p.sh,p.C=h.at,h.fat,h.sh,h.C; p.set(h.R,S1.half(h.fine,h.bot)); m=np.zeros((176,176),bool); m[8:168,8:168]=h.J; return S1.coarse(p,S2.neutral(p,m).astype(f4))
def ground(h):
    """does the fine papyrus, sent the way ink goes, look like the real coarse scan here, best without a shift?"""
    hp=lambda a:a-gs(a,(0,4.5,4.5)); c=np.s_[2:9,24:152,24:152]; Y=hp(X.machine((h.R-X.AIR).astype(f4),0,0,0,h.at,h.fat,h.sh))[c].ravel(); B=hp(h.C.astype(f4)); q={d:float(np.corrcoef(Y,np.roll(B,d,(0,1,2))[c].ravel())[0,1]) for d in ((0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))}; return q[(0,0,0)],q[(0,0,0)]>=max(q.values())-.01
def cut():
    closed('out/S21_WORD.json'); closed('big/S21_ANE.npz'); closed('big/S21_PACK.npz'); f_=f'{H}/out/S21_NOT.json'; assert os.path.exists(f_),'the checker has not answered yet (an empty list if nothing is left out)'; no={int(q) for q in json.load(open(f_))}; Q=json.load(open(f'{H}/out/S21_form.json')); Z=json.load(open(f'{H}/out/F20_forms.json'))['forms']; R=real(); LL=json.load(open(f'{H}/out/S21_FINAL.json')); Ms,at,big=C0.outlines(); z=np.load(F.FI_); W0,v=F.windows(); SK=(0,1,6,9,10,14,15); V=[];K=[];SS={a:[] for a in SK};kept={a:[] for a in SK};S0=[];K0=[]; t=time.time(); n=0; good=0; os.makedirs(f'{H}/big/S21_PART',exist_ok=True)
    for e,l in enumerate(LL):
        if good==NEED: break
        if e in no: say(f'place {e}: left out by the checker'); continue
        part=f'{H}/big/S21_PART/{e}.npz'
        if not os.path.exists(part):
            f=M.pf(l); ml=f'{H}/big/S21_PART/mine.txt'; mine=not os.path.exists(f) or (os.path.exists(ml) and f in open(ml).read().split('\n')); gb=0.; O=dict(okay=False,note=''); r=np.random.default_rng([43,e])
            if not os.path.exists(f):
                while shutil.disk_usage('HOME/').free<36e9: say('under 36 GB free on the Mac: waiting'); time.sleep(120)          # asked by the lead
                open(ml,'a').write(f+'\n'); P.get(l[0],l[1],l[2],l[3],l[4],kinds=('F2',)); gb=float(pub.flush() or 0)
            os_=[int(o) for o in r.permutation(big)[:2]]
            try:
                h=Host21(l,Ms[os_[0]]); ag,best=ground(h); u,lie=C0.lies(h); fit=(h.V.min(0)==0).sum()<=50 and h.f0[1][32:128,32:128].mean()>=.80; O['okay']=bool(ag>=.3 and best and lie and fit); O['note']=f'agree {ag:.2f}, unshifted best {best}, ink {u:+.2f} px under the face, in its outline {lie}'
            except Bad as q: O['note']=str(q)
            if O['okay']:
                v_=[];k_=[];s_=[];s0=[];kn=[];k0=[]
                for g,o in enumerate(os_):
                    if g:
                        try: h=Host21(l,Ms[o],h)
                        except Bad: continue
                        if not C0.lies(h)[1]: continue
                    if h.i.sum()<400: continue
                    sd=1000+20*e+10*g; Y={-1:h.C}; d=plates(h,Q['share'],Q['top'],sd); Y[0]=h.made(d,Q['rho']); Y[6]=h.made(d,-d[0].sum()/d[1].sum()); Y[14]=h.made(plates(h,Q['share'],Q['top'],sd,True),X.AIR); Y[15]=evened(h)
                    for a,nm in OTHER.items():
                        q=Z[nm]; d=h.two(nm,q['share'],sd); Y[a]=h.made(d,q['rho'])
                        if a==9: Y[10]=h.made(d,-d[0].sum()/d[1].sum())
                    i,y,x=(int(c) for c in at[o][9:12]); Y[2]=h.laid(z['v'][o,0],Ms[o]); Y[3]=h.laid(np.asarray(v[W0[i][5]][W0[i][6]][:,y:y+N,x:x+N]),Ms[o]); Y[4]=h.laid(Y[0][:,8:168,8:168],Ms[o]); Y[5]=h.laid(h.V,Ms[o]); E=under(h); s0.append(h.S0/h.S0[0]); k0.append((E&h.f0[1]).sum()/E.sum())
                    for a in ARMS: v_.append(Y[a][I].copy()); k_.append((g,e,o,a))
                    q=[both(h,Y[a]) for a in SK]; s_.append([c[0]/c[0][0] for c in q]); kn.append([c[1] for c in q])
                O['okay']=len(k0)>0
                if O['okay']: O.update(v=np.array(v_,np.uint8),k=np.array(k_),s=np.array(s_),s0=np.array(s0),kn=np.array(kn),k0=np.array(k0))
            np.savez(part+'.tmp.npz',**O); os.replace(part+'.tmp.npz',part)
            if mine and os.path.exists(f): os.remove(f)
            say(f'place {e}: winding {l[7]} window {l[5]}_{l[6]}: {O["note"]}{"" if O["okay"] else "   LEFT OUT"}  {time.time()-t:.0f}s  ({gb:.2f} GB)')
        O=np.load(part)
        if not bool(O['okay']): continue
        good+=1
        for g in range(len(O['s0'])):
            j=O['k'][:,0]==O['k'][g*len(ARMS),0]; V+=list(O['v'][j]); K+=[(n,*c[1:]) for c in O['k'][j].tolist()]; S0.append(O['s0'][g]); K0.append(O['k0'][g]); n+=1
            for q,a in enumerate(SK): SS[a].append(O['s'][g,q]); kept[a].append(O['kn'][g,q])
    nw=len({k[1] for k in K}); nw>=15 or sys.exit(f'only {nw} fresh windows pass: the net is not asked. NOT KNOWN: TOO FEW FRESH WINDOWS')
    S0=np.array(S0); K0=np.array(K0); w=np.array([k[1] for k in K if k[3]==-1]); G={}; u=np.unique(w); rb=np.random.default_rng(5); draw=[np.concatenate([np.flatnonzero(w==a) for a in rb.choice(u,len(u))]) for _ in range(1000)]; say(f'MARKS on {n} places, {nw} fresh windows; real ink: '+' '.join(f'{k} {R[k][0]:+.2f}' for k in KEYS))
    for a in SS:
        s=np.array(SS[a]); kp=np.array(kept[a]); f=lambda j:dict(C0.marks(s[j].sum(0),S0[j].sum(0)),kept=float(kp[j].mean()/K0[j].mean())); m=f(np.arange(n)); q=[f(j) for j in draw]; m['range']={k:[float(b) for b in np.percentile([c[k] for c in q],(2.5,97.5))] for k in KEYS}; m['off']=off(m,R); m['gate']=gate(m,R); G[str(a)]=m; say(f'  {ARMS[a]:54s} '+' '.join(f'{k} {m[k]:+.2f}' for k in KEYS)+('   KEEPS THE MARKS' if m['gate'] else '   misses '+', '.join(k for k in KEYS if abs(m['off'][k])>1)))
    G['own']=C0.marks(S0.sum(0),S0.sum(0))['own']; say(f"the hosts' own fibre lines {G['own']:+.2f}, bare papyrus beside real ink {R['own'][0]:+.2f}"+('' if G['own']>=.5*R['own'][0] else ': TOO FEW, the lost lines cannot be judged')); json.dump(G,open(f'{H}/out/S21_gate.json','w')); f=f'{H}/big/S21_PACK.npz'; np.savez(f'{H}/big/S21_AT.npz',k=np.array(K)); np.savez(f,v=np.array(V,np.uint8),scroll=np.array('PHerc 0139')); say(f'{len(V)} crops  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def heard(win,over,like,rf,p):
    """p: the sheet's gain window by window. Loud enough, surely, more than a bare pattern, its fine pattern too, and not carried by one or two loud windows"""
    return bool(win[0]>=.30 and win[1]>.15 and over[1]>0 and like[1]>0 and like[0]>=.6*max(rf[0],.20) and (p>.10).mean()>=.75 and np.sort(p)[:-2].mean()>=.20)
KIND=('YES','THE NET HEARS THE SHAPE','HEARD, BUT','HEARD, AND','THIS FORM FAILS','IN PART','NOT KNOWN')
kind=lambda t:next(q for q in KIND if t.startswith(q))
def verdict(win,over,like,rf,p,twins,missed,bare=(0.,0.,0.),dim=False):
    """twins: {name: (its gain, sheet less it)} for the two shapes without ink; missed: the marks out of the gate, with real ink's beside; bare: bare papyrus made even over the whole stroke; dim: the form is too dim for the gate"""
    nm,(tw,df)=max(twins.items(),key=lambda q:q[1][0][0]); half=tw[0]>=.5*win[0]; sure=all(d[1]>0 for _,d in twins.values()); m=(', OUT OF THE GATE HERE: '+', '.join(missed)) if missed else ''; ev=bare[0]>=.5*win[0]
    if heard(win,over,like,rf,p):
        if half and df[2]<=.5*win[0] and not dim: return f'THE NET HEARS THE SHAPE, NOT THE INK: {nm} BRING {tw[0]/win[0]:.2f} OF IT'+m
        if half or not sure: return f"HEARD, BUT INK OR ONLY ITS SHAPE ISN'T KNOWN: {nm} BRING {tw[0]/win[0]:.2f} OF IT"+m
        if ev: return f"HEARD, BUT INK OR ONLY ITS SHAPE ISN'T KNOWN: BARE PAPYRUS MADE EVEN, NO INK, BRINGS {bare[0]/win[0]:.2f} OF IT"+m
        if missed: return f"HEARD, AND IT IS THE INK, BUT NOT SURELY REAL INK'S TWIN, AT {win[0]:.2f}"+m
        return f'YES: THE BEST NET HEARS CALCULATED INK THAT HAS REAL INK\'S MARKS, AT {win[0]:.2f} OF ITS ANSWER TO REAL INK'
    if win[0]<.15 and win[2]<.30: return 'THIS FORM FAILS'+m if rf[1]>0 else "NOT KNOWN: REAL INK'S OWN PATTERNS AREN'T HEARD HERE EITHER"
    if win[1]>0 and over[1]>0: return f'IN PART, AT {win[0]:.2f} (WITHOUT ITS TWO LOUDEST WINDOWS {np.sort(p)[:-2].mean():.2f}; {nm} {tw[0]:.2f}; BARE PAPYRUS MADE EVEN {bare[0]:.2f})'+('' if not half and sure and not ev else ", INK OR ONLY ITS SHAPE ISN'T KNOWN")
    return 'NOT KNOWN: TOO WIDE'
def smooth(b):
    """b: what evened-out BARE papyrus brings, in one reading"""
    return 'A SMOOTH BARE SKIN IS INK TO THIS NET' if b[0]>=.50 and b[1]>.25 else "A SMOOTH BARE SKIN ISN'T INK TO THIS NET" if b[0]<.25 and b[2]<.50 else 'SMOOTH BARE SKIN: NOT DECIDED'
def word():
    closed('out/S21_WORD.json'); G=json.load(open(f'{H}/out/S21_gate.json')); k=np.load(f'{H}/big/S21_AT.npz')['k']; p=np.load(f'{H}/big/S21_ANE.npz')['p']; assert len(p)==len(k) and np.isfinite(p).all(); g=A.lo(p); Ms,_,_=C0.outlines(); w=k[k[:,3]==-1,1]; LL=json.load(open(f'{H}/out/S21_FINAL.json')); shared=np.array([bool(LL[e][8]) for e in w]); O={}; w1=[]; w2=[]; R=real(); few=G['own']<.5*R['own'][0]; missed=[f"{x} {G['0'][x]:+.2f} (REAL INK {R[x][0]:+.2f} [{R[x][1]:+.2f}, {R[x][2]:+.2f}])" for x in KEYS if not abs(G['0']['off'][x])<=1 and not (few and x in ('lost','lines'))]+(['lost, lines (TOO FEW FIBRE LINES HERE)'] if few else []); f=lambda q:f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
    for less in (False,True):
        a=np.array([C0.seen(g[x],Ms[k[x,2]],less) for x in range(len(k))]); assert np.isfinite(a).all(); u=C0.unit(less); T=a[k[:,3]==-1]; q=lambda n:(a[k[:,3]==n]-T)/u[0]; b=lambda y:C0.boot(y,w); nm='INSIDE LESS OUTSIDE' if less else 'INSIDE THE OUTLINE'; say(f'{nm}: {len(T)} places, {len(np.unique(w))} fresh windows, untouched {T.mean():+.2f}; unit {u[0]:+.2f} [{u[1]:+.2f}, {u[2]:+.2f}] log odds'); B={n:b(q(n)) for n in ARMS if n>=0}
        for n in B: say(f'  {ARMS[n]:54s} {f(B[n])}'+('' if str(n) not in G else '   has the marks' if G[str(n)]['gate'] else '   not the marks'))
        over,like,rf,diff,torn=b(q(0)-q(3)),b(q(4)-q(5)),b(q(2)-q(3)),b(q(0)-q(6)),b(q(0)-q(14)); say(f'  sheet less bare pattern {f(over)}; its pattern alone {f(like)}; real strokes\' own beyond bare ones {f(rf)}; sheet less the same plates with no matter added {f(diff)}, less the same plates torn out {f(torn)}'); per={n:np.array([q(n)[w==i].mean() for i in np.unique(w)]) for n in (0,6,14,15,2,3)}; tr=lambda c:np.sort(c)[:-2].mean(); say('  by window, over .10: '+', '.join(f'{ARMS[n]} {(per[n]>.10).sum()} of {len(per[n])} (without the two loudest {tr(per[n]):+.2f})' for n in per)); say(f'  {len(np.unique(w[shared]))} of the {len(np.unique(w))} windows are read by FILED_SKIN too; without them: sheet '+(f(C0.boot(q(0)[~shared],w[~shared])) if len(np.unique(w[~shared]))>=5 else 'too few left')); w1.append(verdict(B[0],over,like,rf,per[0],{'THE SAME PLATES WITH NO MATTER ADDED':(B[6],diff),'THE SAME PLATES TORN OUT OF THE SKIN':(B[14],torn)},missed,B[15],G['0']['off']['bright']<-1)); w2.append(smooth(B[15]) if rf[1]>0 or B[15][0]>=.25 else 'SMOOTH BARE SKIN: NOT DECIDED'); say('  '+w1[-1]+'\n  '+w2[-1]); O[nm]=dict(arms={str(n):B[n] for n in B},over=over,like=like,real=rf,noink=diff,torn=torn,windows={str(n):per[n].tolist() for n in per})
    lo=int(O['INSIDE LESS OUTSIDE']['arms']['0'][0]<O['INSIDE THE OUTLINE']['arms']['0'][0]); v=w1[lo] if kind(w1[0])==kind(w1[1]) else f"CAN'T TELL (inside: {w1[0]}; inside less outside: {w1[1]})"; v2='SMOOTH BARE SKIN: NOT DECIDED' if w2[0]!=w2[1] else w2[0] if G['15']['range']['strength'][1]<0 else "SMOOTH BARE SKIN: NOT DECIDED, IT DIDN'T COME OUT EVEN IN THE COARSE SCAN"; v2+=" (MADE WHOLLY EVEN INSIDE A REAL STROKE'S OUTLINE, NOT PAPYRUS SMOOTH BY NATURE)"; say(f'WORD: {v}\nFOR THE JUDGES OF FINDS: {v2}'); json.dump(dict(O,word=v,judges=v2),open(f'{H}/out/S21_WORD.json','w'))
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); R=dict(bright=(2.4,),strength=(.02,),lost=(.44,),lines=(.42,),calm=(-.03,),alike=(-.03,),kept=(.98,)); m=dict(bright=3.2,strength=.0,lost=.37,lines=.40,calm=0.,alike=-.03,kept=.95); ok('the gate: a likely ink passes; film B, crumbs, a face half lost, blisters do not',gate(m,R) and not any(gate(dict(m,**e),R) for e in (dict(lost=.04,lines=.12),dict(strength=.2),dict(kept=.85),dict(alike=-.12),dict(bright=5.1),dict(calm=.1)))); V=verdict; w=(.5,.3,.7); z=(.1,-.1,.3); r=(.3,.1,.5)
    p_=np.r_[np.full(16,.45),np.full(4,.05)]; lo_=np.r_[np.full(12,.05),np.full(8,1.2)]; T_=lambda a,b,c=(.1,-.1,.3),d=(.4,.2,.6):{'A':(a,b),'B':(c,d)}; q_=T_((.1,-.1,.3),(.4,.2,.6)); half_=(.4,.2,.6),(.1,-.05,.2)
    ok('the words',V(w,w,w,r,p_,q_,[]).startswith('YES') and V(w,w,w,r,p_,q_,['kept']).startswith('HEARD, AND IT IS THE INK') and V(w,w,w,r,p_,T_(*half_),[]).startswith('THE NET HEARS THE SHAPE') and V(w,w,w,r,p_,T_((.1,-.1,.3),(.4,.2,.6),*half_),[]).startswith('THE NET HEARS THE SHAPE, NOT THE INK: B') and V(w,w,w,r,p_,T_((.3,.1,.5),(.2,-.05,.45)),[]).startswith('HEARD, BUT INK OR') and V(w,w,w,r,p_,T_((.1,-.1,.3),(.4,-.1,.9)),[]).startswith('HEARD, BUT INK OR') and V((.05,-.05,.15),z,z,r,p_,q_,[])=='THIS FORM FAILS' and V((.05,-.05,.15),z,z,r,p_,q_,['kept']).startswith('THIS FORM FAILS, OUT') and V((.05,-.05,.15),z,z,(.05,-.1,.2),p_,q_,[]).startswith('NOT KNOWN: REAL') and V((.25,.05,.45),(.15,.01,.3),z,r,p_,q_,[]).startswith('IN PART') and V((.2,-.1,.5),z,z,r,p_,q_,[]).startswith('NOT KNOWN')); ok('bare papyrus made even can overturn a yes; a form too dim is no proof for the shape',V(w,w,w,r,p_,q_,[],(.3,.1,.5)).startswith('HEARD, BUT INK OR') and V(w,w,w,r,p_,T_(*half_),['bright'],(0.,0.,0.),True).startswith('HEARD, BUT INK OR')); ok('a few loud windows cannot carry it, a dead control does not help',V(w,w,w,r,lo_,q_,[]).startswith('IN PART') and V(w,w,w,r,np.r_[np.full(18,.12),3.,4.],q_,[]).startswith('IN PART') and not V(w,w,(.02,-.1,.15),(.02,-.1,.15),p_,q_,[]).startswith('YES')); ok('the kinds stay apart',len({kind(t) for t in ('YES: X',"HEARD, BUT INK OR ONLY",'HEARD, AND IT IS THE INK','THE NET HEARS THE SHAPE, NOT','THIS FORM FAILS, OUT','IN PART, AT .2','NOT KNOWN: TOO WIDE')})==7)
    ok('the word for the judges',smooth((.8,.5,1.1)).endswith('IS INK TO THIS NET') and smooth((.1,-.05,.3)).startswith("A SMOOTH BARE SKIN ISN'T") and smooth((.6,.1,1.1)).endswith('NOT DECIDED') and smooth((.4,.3,.5)).endswith('NOT DECIDED'))
    n=150; r_=np.random.default_rng(0); y,x=np.indices((n,n)); face=(60+2.5*np.sin(2*np.pi*y/11.)+gs(r_.standard_normal((n,n)),2)*3).astype(f4); z_=np.arange(90)[:,None,None]; RHO=np.where(z_<face[None],100.,37.).astype(f4); mk=np.zeros((n,n),bool); mk[35:115,35:115]=1; h=Host21.__new__(Host21); h.RHO,h.face,h.m,h.b=RHO,face,mk,(0,90,0,n,0,n); h.at=h.fat=h.sh=None; old=X.machine; X.machine=lambda D,*a:D
    try:
        for nm,sh in (('cracknet120',.4),('blister120',.2)): b,s=X.make(nm,sh,face,mk,RHO,7,{12.:np.zeros_like(RHO)}); D=h.holes(nm,sh,7); only=(s<.02)&(D<-20); ok(f'{nm}: cracks or hollows without ink lie where the inked form has them ({only.sum()} voxels, there the same to {np.abs(D-b)[only].max():.1f} grey), nothing added anywhere ({D.max():.1f})',only.sum()>200 and np.abs(D-b)[only].max()<4 and D.max()<1)
        b,s=X.make('sheet350',.6,face,mk,RHO,7,{12.:np.zeros_like(RHO),25.:np.zeros_like(RHO)}); rho=-b.sum()/s.sum(); ok(f'the plates without ink: density {rho:.0f}, matter added in all {(b+rho*s).sum():+.1f}; with solid ink {(b+125*s).sum()/s.sum():+.0f} grey a covered voxel',abs((b+rho*s).sum())<1 and 37<rho<100)
        h.GR={12.:np.random.default_rng(1).standard_normal(RHO.shape).astype(f4)}; h.j=0; q=plates(h,.6,3.,7); b,s=X.make('sheet350',.6,face,mk,RHO,7,h.GR); ok(f'the plates at their old height are the old form to {max(np.abs(q[0]-b).max(),np.abs(q[1]-s).max()):.4f}',np.abs(q[0]-b).max()<.01 and np.abs(q[1]-s).max()<1e-4); u=lambda q_:float(np.average(((face[None]-z_)*X.PX)[:,mk],weights=q_[1][:,mk]+1e-9)); tq=plates(h,.6,-3.,7,True); over=(z_>face[None]+1)&(z_<face[None]+2.5)&(plates(h,.6,-3.,7)[1].max(0)>.9)[None]; C_=tq[0]+37*tq[1]; cover=(plates(h,.6,-3.,7)[1].max(0)>.9)&mk; ok(f'torn out: from the plates outwards nothing is left ({(RHO+C_)[:,cover][58:64].mean():.0f} grey where air is 37)',(RHO+C_)[:,cover][58:64].mean()<50); ok(f'lower plates lie lower: {u(q):+.1f}, {u(plates(h,.6,0.,7)):+.1f}, {u(plates(h,.6,-3.,7)):+.1f} um under the face',u(q)<u(plates(h,.6,0.,7))<u(plates(h,.6,-3.,7)))
        h.R=np.where(z_>12,RHO+gs(r_.standard_normal(RHO.shape),(1,2,2)).astype(f4)*60*(z_<face[None]),37.).astype(f4); h.C=None; h.fine=h.R; h.bot=face; h.J=np.zeros((160,160),bool); keep={}; c_=S1.coarse; mk_=S1.Patch.mask; S1.coarse=lambda p,D:keep.update(p=p,D=D); S1.Patch.mask=lambda s_,m_:mk; evened(h); S1.coarse=c_; S1.Patch.mask=mk_; p,D=keep['p'],keep['D']; q=np.s_[50:100,50:100]; new=p.R+D; col=lambda R_:np.abs(np.stack([R_[k_][q] for k_ in range(52,58)])).std((1,2)).mean(); ok(f'the evened skin: spread of matter inside the outline {col(p.R):.1f} -> {col(new):.1f} grey, matter added in all {D.sum()/mk.sum():+.1f} grey layers a column, outside the outline {np.abs(D[:,:20]).max():.2f}',col(new)<.35*col(p.R) and abs(D.sum()/mk.sum())<12 and np.abs(D[:,:20]).max()<.5)
    finally: X.machine=old
if __name__=='__main__': dict(targets=targets,tune=tune,list=list_,cut=cut,word=word,test=test)[mode]()
