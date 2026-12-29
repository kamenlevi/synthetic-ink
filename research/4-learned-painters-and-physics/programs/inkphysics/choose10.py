"""choose10.py targets | ground | tune | cut1 | pick | cut2 | word | test : THE NET CHOOSES AMONG PHYSICAL FORMS OF INK (the test page; PHerc 0139). A FORM THE NET LIKES IS NOT YET INK. Fourth version, after six fresh readers (61 points).
targets  real ink's marks by the very ruler the forms meet: real strokes against bare papyrus of the same windows through the same outlines (the windows of form3.numbers, 14 windings the FINAL net was taught) -> out/F20_targets.json
ground   no net, no ink: the fine papyrus of every host, sent by the very road the ink takes, must look like the real coarse scan there, best without any shift; and the hosts' own fibre lines, for the halving -> out/F20_ground.json
tune     no net: on 5 hosts of the CHOOSING half every form with three shares; ink's density solved ON THAT RULER so that the skin gets real ink's brightness; of the shares that pass the gate the one whose loss of fibre lines comes nearest to real ink's is kept, if none passes the nearest of those through a gate twice as wide, else the nearest of all -> out/F20_forms.json (the frozen list), out/F20_hosts.json (the frozen halves)
cut1     the forms that passed a gate twice as wide, on all choosing hosts, three real strokes' outlines each; marks measured again = THE GATE; beside them film B, a real stroke's own fine pattern, bare papyrus' -> big/F20A_PACK.npz
pick     after the net's one reading: the form through the gate with the highest gain -> out/F20_pick.json
cut2     the winner, film B, real strokes' and bare papyrus' patterns, the winner's fine pattern alone laid the way real ones are, on the TEST half, four outlines a host -> big/F20B_PACK.npz
word     the bars of the rule; the word must be the same inside the outline and inside less outside"""
import sys,os,json,time,hashlib; mode=sys.argv[1] if len(sys.argv)>1 else 'test'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,forms10 as X,fineink as FI,form3 as F,form4 as A,patch as P,surf as SF; from scipy import ndimage as ndi,stats
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; N=F.N; U=F.U; at0=lambda u:int(np.flatnonzero(U==u)[0]); pf=lambda l:f'{H}/big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_128.npz'; wid=lambda L,js:np.unique([f'{L[j][5]}_{int(L[j][6])}' for j in js],return_inverse=True)[1]; I=np.s_[:16,24:152,24:152]; fresh=lambda:(os.path.exists(f'{H}/out/F20_WORD.json') or (mode!='word' and os.path.exists(f'{H}/big/F20B_ANE.npz'))) and sys.exit('the test half has been asked'); unheard=lambda:(os.path.exists(f'{H}/big/F20A_ANE.npz') or (mode=='tune' and os.path.exists(f'{H}/big/F20A_PACK.npz'))) and sys.exit('the net has heard the forms, or is about to')
closed=lambda c:'THE ROAD IS CLOSED FOR '+', '.join(c)+'; NOT JUDGED, OUT OF THE GATE: '+(', '.join(q for q in X.FORMS if q not in c and not q.startswith('filmB')) or 'none')
def sums(p,s,i):
    """what the marks are made of, as sums over the px i, so that places can be added up"""
    b=gs(p[at0(0):at0(1)+1].astype(f4),(0,.9,.9))-gs(p[at0(0):at0(1)+1].astype(f4),(0,2.7,2.7)); gy,gx=np.gradient(b,axis=(1,2)); lr=.5*np.log(gs((p[at0(-1):at0(2)+1].astype(f4)**2).mean(0),6.)+1)[i]; a,c=p[at0(0)][i],p[at0(1)][i]; return np.array([i.sum(),s[at0(1)][i].sum(),s[at0(2)][i].sum(),(p[at0(-1):at0(2)+1][:,i]**2).mean(0).sum(),(gy**2)[:,i].sum(),(gx**2)[:,i].sum(),np.percentile(lr,5)*i.sum(),(a*c).sum(),(a*a).sum(),(c*c).sum()],float)
def marks(S,S0):
    """made (or inked) against bare: brighter 1 to 2 px under the face; strength (log); fibre lines lost, as a share of the pattern; lines lost counted by themselves (a pattern without direction laid on top cancels in it); calm spots (log of the weakest twentieth of local strength); likeness of planes 0 and 1; own = bare papyrus' own stripes"""
    st=lambda a:(a[4]-a[5])/(a[4]+a[5]); al=lambda a:a[7]/np.sqrt(a[8]*a[9]); return dict(bright=float(((S[1]+S[2])/S[0]-(S0[1]+S0[2])/S0[0])/2),strength=float(.5*np.log(S[3]/S[0]/(S0[3]/S0[0]))),lost=float(1-st(S)/st(S0)),lines=float(1-(S[4]-S[5])/S[0]/((S0[4]-S0[5])/S0[0])),calm=float(S[6]/S[0]-S0[6]/S0[0]),alike=float(al(S)-al(S0)),own=float(st(S0)))
SHOW=('bright','strength','lost','lines','calm','alike')
def gate(m,T,wide=1.): t=lambda k:T[k][0]; return bool(abs(m['bright']-t('bright'))<=wide*t('bright')/3 and abs(m['strength']-t('strength'))<=wide*.10 and t('lost')*(1-.6*wide)<=m['lost']<=t('lost')*(1+.8*wide) and abs(m['lines']-t('lines'))<=wide*.25 and m['calm']>=t('calm')-wide*.12 and m.get('left',1.)>=1-.05*wide)
def targets():
    W,v=F.windows(); T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); r=np.random.default_rng(1); by={}; t=time.time()
    for i in r.permutation(len(W)):
        w=F.WD.get(W[i][0])
        if w in T and w not in F.NEVER: by.setdefault(w,[]).append(int(i))
    J_=[];B=[];ws=[]
    for w in sorted(by):
        for i in by[w][:6]:
            q=W[i]; L=np.asarray(P.label(q[5],q[6])); J1=L==1; best=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512))); y,x=best[1:]
            if best[0]<.05: continue
            V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; _,g,p,s,_=F.flat(V); far=ndi.distance_transform_edt(~J1)[y:y+512,x:x+512]>=8; J=l==1; E=F.er(J); mi=E&g
            if mi.sum()<4000: continue
            b=np.zeros(10); n=0
            for sft in ((128,0),(0,128),(256,128),(128,256)):
                m=np.roll(E,sft,(0,1))&(l==0)&far&g
                if m.sum()>2000: b+=sums(F.step(p,np.roll(J,sft,(0,1)),m),s,m); n+=1
            if n: a=sums(F.step(p,J,mi),s,mi); J_.append(a/a[0]); B.append(b/b[0]); ws.append(w)
    J_,B,ws=np.array(J_),np.array(B),np.array(ws); M=marks(J_.sum(0),B.sum(0)); u=np.unique(ws); R=[marks(J_[j].sum(0),B[j].sum(0)) for j in (np.concatenate([np.flatnonzero(ws==a) for a in r.choice(u,len(u))]) for _ in range(1000))]; O={k:(M[k],*map(float,np.percentile([q[k] for q in R],(2.5,97.5)))) for k in M}; json.dump(O,open(f'{H}/out/F20_targets.json','w')); say(f'{len(J_)} pieces, {len(u)} windings: REAL INK AGAINST BARE PAPYRUS: '+', '.join(f'{k} {a:+.3f} [{b:+.3f}, {c:+.3f}]' for k,(a,b,c) in O.items())+f'  {time.time()-t:.0f}s')
def fit(l):
    V=np.load(pf(l))['C'][6:23][:,8:168,8:168]
    if (V.min(0)==0).sum()>50: return False
    f,g=F.flat(V)[:2]; return bool(g[32:128,32:128].mean()>=.80 and 7<=np.median(f[32:128,32:128])<=12.5)
def able(L):
    """bare patches with a fine scan on windings the FINAL net never met, face known on .80 of the square (strokes: .97)"""
    T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); return [j for j,l in enumerate(L) if F.WD.get(l[0]) in F.NEVER and F.WD.get(l[0]) not in T and int(l[2])+int(l[4])<5300 and os.path.exists(pf(l)) and os.path.exists(f'{H}/big/HOST/{j}.npz') and 'bad' not in np.load(f'{H}/big/HOST/{j}.npz').files and fit(l)]
def lies(h):
    """a full cover of ink sent over: px under the coarse face, and whether it lies there, best inside its outline (a tie within .01 is no fault)"""
    w=np.abs(h.two('cloud240',1.,1)[1][:,8:168,8:168]); q=w.sum(0)[16:144,16:144]; c=[np.corrcoef(gs(np.roll(h.J,(a,b),(0,1)).astype(f4),1.5)[16:144,16:144].ravel(),q.ravel())[0,1] for a in (-2,0,2) for b in (-2,0,2)]; u=float((w*(h.f0[0][None]-np.arange(17)[:,None,None]))[:,h.i].sum()/w[:,h.i].sum()); return u,bool(c[4]>=max(c)-.01 and -1.5<u<2)
def ground():
    fresh(); unheard(); L=json.load(open(f'{H}/out/BARE92.json')); M,_,big=outlines(); O={}; t=time.time(); hp=lambda a:a-gs(a,(0,4.5,4.5)); c=np.s_[2:9,24:152,24:152]
    for j in able(L):
        h=Host(L,j,M[big[0]]); Y=hp(X.machine((h.R-X.AIR).astype(f4),0,0,0,h.at,h.fat,h.sh))[c].ravel(); B=hp(h.C.astype(f4)); q={d:float(np.corrcoef(Y,np.roll(B,d,(0,1,2))[c].ravel())[0,1]) for d in ((0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),(0,2,0),(0,-2,0),(0,0,2),(0,0,-2))}; i=F.er(A.BOX&h.f0[1]); S=sums(h.f0[2],h.f0[3],i); S=S/S[0]; best=(0,0,0) if q[(0,0,0)]>=max(q.values())-.01 else max(q,key=q.get); u,lie=lies(h); same=[float((np.abs(e-h.bot)<=1)[np.isfinite(h.bot)].mean()) for e in h.starts()]; O[j]=dict(S=S.tolist(),corr=q[(0,0,0)],best=best,u=u,lie=lie,same=same); say(f'host {j} winding {F.WD[L[j][0]]} window {L[j][5]}_{L[j][6]}: calculated and real coarse papyrus agree {q[(0,0,0)]:.2f}, best at shift {best} ({max(q.values()):.2f}); ink lies {u:+.2f} px under the face, in its outline: {lie}; same fine face from two other starts {same[0]:.2f} {same[1]:.2f}; own fibre lines {marks(S,S)["own"]:+.2f}  {time.time()-t:.0f}s')
    json.dump(O,open(f'{H}/out/F20_ground.json','w')); off=[j for j in O if O[j]['best']!=(0,0,0) or O[j]['corr']<.3]; say(f'{len(O)} hosts; unlike or best with a shift: {off}; ink not on the face or not in its outline: {[j for j in O if not O[j]["lie"]]}'); assert len(off)<=.1*len(O),'the road from fine to coarse is not right'
def halve(K,key,own,bar):
    """the first lot from seed 2025 on in which both halves hold enough fibre lines of their own"""
    w=sorted({key(j) for j in K})
    for seed in range(2025,2100):
        a=set(w[i] for i in np.random.default_rng(seed).permutation(len(w))[:(len(w)+1)//2]); ch,te=[j for j in K if key(j) in a],[j for j in K if key(j) not in a]
        if min(own(ch),own(te))>=bar: return ch,te,seed
    sys.exit('no lot gives both halves enough fibre lines')
def hosts():
    """the hosts, halved by windows by lot, frozen by tune -> L, choosing, test"""
    L=json.load(open(f'{H}/out/BARE92.json')); f=f'{H}/out/F20_hosts.json'
    if os.path.exists(f): q=json.load(open(f)); return L,q['choose'],q['test']
    G=json.load(open(f'{H}/out/F20_ground.json')); bad=[j for j in G if tuple(G[j]['best'])!=(0,0,0) or G[j]['corr']<.3]; assert len(bad)<=.1*len(G),'the road from fine to coarse is not right'; K=[int(j) for j in G if j not in bad and G[j]['lie']]; ch,te,seed=halve(K,lambda j:f'{L[j][5]}_{int(L[j][6])}',lambda q:marks(*[sum(np.array(G[str(j)]['S']) for j in q)]*2)['own'],.6*json.load(open(f'{H}/out/F20_targets.json'))['own'][0])
    if mode=='tune': json.dump(dict(choose=ch,test=te,seed=seed),open(f,'w'))
    return L,ch,te
class Host:
    def __init__(s,L,j,J,old=None):
        """J: outline [160,160] of a real stroke, laid in the middle of the 176 px patch; old: the same patch with another outline (its matter needn't be made again)"""
        l=L[j]; s.j=j; s.l=l
        if old is None:
            d=np.load(pf(l)); s.at,s.fat=d['at'],d['F2at']; F2=d['F2']; h,w=F2.shape[1]//2*2,F2.shape[2]//2*2; F2=F2[:,:h,:w]; s.sh=np.load(f'{H}/big/HOST/{j}.npz')['sh'][:3]; s.C=d['C'][6:23].copy(); s.f0=F.flat(s.C[:,8:168,8:168]); s.fine=SF.binned(F2.astype(f4)); _,s.bot=SF.faces(s.fine,68.,54.-s.sh[0]*9.362/2.399); R=FI.matter2(F2)[0]; s.R=(R[:,::2,::2]+R[:,1::2,::2]+R[:,::2,1::2]+R[:,1::2,1::2])/4
        else: s.at,s.fat,s.sh,s.C,s.f0,s.bot,s.R=old.at,old.fat,old.sh,old.C,old.f0,old.bot,old.R
        m=np.zeros((176,176),bool); m[8:168,8:168]=J; ny,nx=s.R.shape[1:]; yy,xx=(np.clip(np.round(P.f2c(2*np.arange(n)+.5+s.fat[a],'F2')-s.sh[a+1]-s.at[a]).astype(int),0,175) for a,n in ((0,ny),(1,nx))); mf=m[np.ix_(yy,xx)]; s.b=X.box(s.bot,mf,s.R.shape[0]); b=s.b; c=np.s_[b[0]:b[1],b[2]:b[3],b[4]:b[5]]; s.RHO=s.R[c]; s.face=(s.bot[c[1:]]-b[0]).astype(f4); s.m=mf[c[1:]]; s.J=J; s.V=s.C[:,8:168,8:168]; s.i=F.er(J&A.BOX&s.f0[1]); s.S0=sums(F.step(s.f0[2],J,s.i),s.f0[3],s.i); s.GR={}
    def starts(s): return [SF.faces(s.fine,68.,54.+q*s.sh[0]*9.362/2.399)[1] for q in (0,1)]
    def two(s,name,share,seed):
        """the coarse change is dC = base + density x slope: (base, slope)"""
        for t in {12.,X.FORMS[name].get('tlen',12.)}:
            if t not in s.GR: s.GR[t]=X.grain(s.RHO.shape,np.random.default_rng([s.j,int(t),seed]),t)
        return [X.machine(q,s.b[0],2*s.b[2],2*s.b[4],s.at,s.fat,s.sh) for q in X.make(name,share,s.face,s.m,s.RHO,seed,s.GR)]
    def made(s,d,rho): return np.where(s.C>0,np.clip(np.rint(s.C+d[0]+rho*d[1]),1,255),0).astype(np.uint8)
    def sums(s,V): f=F.flat(V[:,8:168,8:168]); k=s.i&f[1]; return sums(F.step(f[2],s.J,k),f[3],k)
    def laid(s,S,m):
        """the fine pattern of the 160 px stack S, its mean step taken out, laid inside m the way tonight's real strokes were (form3.lay)"""
        fT,gT,_,sT,_=s.f0; _,g,p,_,_=F.flat(S); Y=s.C.copy(); Y[:,8:168,8:168]=F.lay(s.V,fT,sT,F.step(p,m,m&g),gs((m&g&gT).astype(f4),1.5)); return Y
def outlines(): z=np.load(F.FI_); M,at=z['m'],z['at']; return M,at,[k for k in range(len(M)) if (M[k]&A.BOX).sum()>=1500]
def solve(HS,D,S0,want,lo,hi):
    """density for which the marks' own brightness is real ink's: a straight guess, then one step of mending, kept within lo..hi (a form that would need more or less gets the limit, and the gate decides) -> marks with density; reach = brightness within a third"""
    mk=lambda x:marks(sum(y/y[0] for y in (h.sums(h.made(d,x)) for h,d in zip(HS,D))),S0); a,b=mk(lo)['bright'],mk(hi)['bright']; rho=(lo+hi)/2
    if abs(b-a)>.05: g=(hi-lo)/(b-a); rho=float(np.clip(lo+g*(want-a),lo,hi)); rho=float(np.clip(rho+g*(want-mk(rho)['bright']),lo,hi))
    m=mk(rho); m.update(rho=rho,reach=bool(abs(m['bright']-want)<=want/3)); return m
def tune():
    fresh(); unheard(); TG=json.load(open(f'{H}/out/F20_targets.json')); L,ch,te=hosts(); assert not set(wid(L,ch+te)[:len(ch)])&set(wid(L,ch+te)[len(ch):]); M,_,big=outlines(); r=np.random.default_rng(31); t=time.time(); GS=json.load(open(f'{H}/out/F20_ground.json')); five=next(q for q in (r.permutation(ch)[:5] for _ in range(1000)) if marks(*[sum(np.array(GS[str(int(j))]['S']) for j in q)]*2)['own']>=.6*TG['own'][0]); HS=[Host(L,int(j),M[big[r.integers(len(big))]]) for j in five]; say(f'hosts: choosing {len(ch)} on {len(set(wid(L,ch)))} windows, test {len(te)} on {len(set(wid(L,te)))}; tuning on {[h.j for h in HS]}  {time.time()-t:.0f}s')
    for h in HS:
        u,lie=lies(h); say(f'  host {h.j}: a full cover of ink lies {u:+.2f} px under the face, in its outline: {lie}')
    S0=sum(h.S0/h.S0[0] for h in HS); assert marks(S0,S0)['own']>=.5*TG['own'][0],('too few fibre lines on these hosts',marks(S0,S0)['own']); O={}
    for name,p in X.FORMS.items():
        best=None; lo,hi=X.DENSE(name)
        for share in p['share']:
            D=[h.two(name,share,700+n) for n,h in enumerate(HS)]; m=solve(HS,D,S0,TG['bright'][0],lo,hi); m.update(share=share); q=abs(m['lost']-TG['lost'][0])+(0 if gate(m,TG) else 10 if gate(m,TG,2.) else 20); say(f'  {name:12s} share {share:.2f} density {m["rho"]:5.0f}{"" if m["reach"] else " (brightness off)"}: '+' '.join(f'{k} {m[k]:+.2f}' for k in SHOW)+(' PASSES' if gate(m,TG) else ' wide' if gate(m,TG,2.) else '')+f'  {time.time()-t:.0f}s')
            if best is None or q<best[0]: best=(q,m)
        O[name]=dict(best[1],go=gate(best[1],TG,2.) or name=='filmB')
    json.dump(dict(forms=O,targets=TG),open(f'{H}/out/F20_forms.json','w')); say('FROZEN, to be cut: '+', '.join(f'{k} {v["share"]:.2f}/{v["rho"]:.0f}' for k,v in O.items() if v['go'])+'\nout by the wide gate: '+', '.join(k for k,v in O.items() if not v['go']))
def cut1():
    fresh(); unheard(); Z=json.load(open(f'{H}/out/F20_forms.json')); TG=Z['targets']; L,ch,te=hosts(); M,at,big=outlines(); z=np.load(F.FI_); W0,v=F.windows(); r=np.random.default_rng(32); V=[];K=[]; names=[k for k in X.FORMS if Z['forms'][k]['go']]; SS={k:[] for k in names}; left={k:[] for k in names}; S0=[]; t=time.time(); n=0
    for j in ch:
        old=None
        for o in r.permutation(big)[:3]:
            o=int(o); h=old=Host(L,j,M[o],old); V.append(h.C[I].copy()); K.append((n,j,o,-1)); S0.append(h.S0/h.S0[0]); i,y,x=(int(c) for c in at[o][9:12])
            for a,name in enumerate(names): q=Z['forms'][name]; W=h.made(h.two(name,q['share'],800+n),q['rho']); V.append(W[I]); K.append((n,j,o,list(X.FORMS).index(name))); e=h.sums(W); SS[name].append(e/e[0]); left[name].append(e[0]/h.S0[0])
            for a,S in ((100,z['v'][o,0]),(101,np.asarray(v[W0[i][5]][W0[i][6]][:,y:y+N,x:x+N]))): V.append(h.laid(S,M[o])[I]); K.append((n,j,o,a))
            n+=1
        say(f'host {j} {time.time()-t:.0f}s')
    S0=sum(S0); assert marks(S0,S0)['own']>=.5*TG['own'][0],'too few fibre lines on these hosts'; G={}; say(f'MARKS on {n} places of {len(ch)} hosts; real ink: '+' '.join(f'{k} {TG[k][0]:+.2f}' for k in SHOW))
    for name in names: m=marks(sum(SS[name]),S0); m['left']=float(np.mean(left[name])); m['gate']=gate(m,TG); G[name]=m; say(f'  {name:12s} '+' '.join(f'{k} {m[k]:+.2f}' for k in SHOW)+f' face kept {m["left"]:.2f}'+('   THROUGH' if m['gate'] else '   out'))
    json.dump(G,open(f'{H}/out/F20_gate.json','w')); store('A',V,K,t)
def store(q,V,K,t): f=f'{H}/big/F20{q}_PACK.npz'; np.savez(f,v=np.array(V,np.uint8),scroll=np.array('PHerc 0139')); np.savez(f'{H}/big/F20{q}_AT.npz',k=np.array(K)); a=f.replace('_PACK','_ANE'); os.path.exists(a) and os.replace(a,a+'.old'); say(f'{len(V)} crops  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def seen(f,m,less): c=np.s_[32:128,32:128]; return float(f[F.er(m&A.BOX)[c]].mean()-(f[~ndi.binary_dilation(m,iterations=4)[c]].mean() if less else 0.))
def gains(q,less): k=np.load(f'{H}/big/F20{q}_AT.npz')['k']; p=np.load(f'{H}/big/F20{q}_ANE.npz')['p']; assert len(p)==len(k) and np.isfinite(p).all(); g=A.lo(p); M,_,_=outlines(); return k,np.array([seen(g[x],M[k[x,2]],less) for x in range(len(k))])
def boot(v,w,n=4000): r=np.random.default_rng(1); u=np.unique(w); by=[np.flatnonzero(w==a) for a in u]; q=np.percentile([v[np.concatenate([by[i] for i in r.integers(0,len(u),len(u))])].mean() for _ in range(n)],(2.5,97.5)); m,k=float(v.mean()),len(u); c=stats.t.ppf(.975,k-1)/1.96*np.sqrt(k/(k-1)); return m,float(m+c*(q[0]-m)),float(m+c*(q[1]-m))
def unit(less): A3=np.load(F.FO)['a']; M,_,big=outlines(); d=np.array([seen(A3[o,0],M[o],less)-seen(A3[o,1],M[o],less) for o in big]); return boot(d,np.arange(len(d)))
def pick():
    fresh(); G=json.load(open(f'{H}/out/F20_gate.json')); L,ch,_=hosts(); O={}; R=[]
    for less in (False,True):
        k,a=gains('A',less); u=unit(less); T=a[k[:,3]==-1]; w=wid(L,k[k[:,3]==-1,1]); g=lambda n:(a[k[:,3]==n]-T)/u[0]; R.append(boot(g(100)-g(101),w)); say(f'{"inside less outside" if less else "inside"}: {len(T)} places, {len(np.unique(w))} windows, untouched {T.mean():+.2f}; the unit, real ink in its place less bare papyrus: {u[0]:+.2f} [{u[1]:+.2f}, {u[2]:+.2f}] log odds; real strokes\' own patterns beyond bare ones here: {R[-1][0]:+.2f} [{R[-1][1]:+.2f}, {R[-1][2]:+.2f}]')
        for nm in G: O.setdefault(nm,[]).append(boot(g(list(X.FORMS).index(nm)),w))
    low={nm:min(O[nm],key=lambda q:q[0]) for nm in O}; f=lambda q:f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
    for nm in sorted(low,key=lambda q:-low[q][0]): say(f'  {nm:12s} inside {f(O[nm][0])}   less outside {f(O[nm][1])}   {"THROUGH the gate" if G[nm]["gate"] else "out"}'+('   (reference)' if nm.startswith('filmB') else ''))
    c=[q for q in low if G[q]['gate'] and not q.startswith('filmB')]; best=max(c,key=lambda q:low[q][0]) if c else None; go=best is not None and low[best][0]>=.10; left=[q for q in c if max(O[q][0][2],O[q][1][2])>=.30 or low[q][0]>=.15]; heard=bool(all(q[0]>=.20 and q[1]>0 for q in R)); v=("NO FORM KEEPS REAL INK'S MARKS: NOTHING IS KNOWN ABOUT THE ROAD" if not c else 'THE TEST HALF MAY BE ASKED' if go else "NOT KNOWN: REAL INK'S OWN PATTERNS AREN'T HEARD HERE" if not heard else 'NO FORM REACHES .10; NOT EXCLUDED: '+', '.join(left) if left else closed(c)+' (the test half stays unasked)'); json.dump(dict(gains=O,real=R,winner=best,go=bool(go),left=left,asked=c,heard=heard,word=v),open(f'{H}/out/F20_pick.json','w')); say(f'real ink\'s own patterns heard on this half: {heard}. WINNER: {best}. {v}')
def cut2():
    fresh(); Q=json.load(open(f'{H}/out/F20_pick.json')); assert Q['go']; Z=json.load(open(f'{H}/out/F20_forms.json')); L,ch,te=hosts(); M,at,big=outlines(); z=np.load(F.FI_); W0,v=F.windows(); r=np.random.default_rng(33); V=[];K=[]; SW=[];SU=[];lf=[]; t=time.time(); n=0; win=Q['winner']
    for j in te:
        old=None
        for o in r.permutation(big)[:4]:
            o=int(o); h=old=Host(L,j,M[o],old); i,y,x=(int(c) for c in at[o][9:12]); VB=np.asarray(v[W0[i][5]][W0[i][6]][:,y:y+N,x:x+N]); q=Z['forms'][win]; WIN=h.made(h.two(win,q['share'],900+10*n),q['rho']); e=h.sums(WIN); SW.append(e/e[0]); SU.append(h.S0/h.S0[0]); lf.append(e[0]/h.S0[0]); q=Z['forms']['filmB']; B=h.made(h.two('filmB',q['share'],900+10*n),q['rho'])
            for a,Y in ((-1,h.C),(0,WIN),(1,B),(2,h.laid(z['v'][o,0],M[o])),(3,h.laid(VB,M[o])),(4,h.laid(WIN[:,8:168,8:168],M[o])),(5,h.laid(h.V,M[o]))): V.append(Y[I].copy()); K.append((n,j,o,a))
            n+=1
    assert marks(sum(SU),sum(SU))['own']>=.5*Z['targets']['own'][0],'too few fibre lines on the test hosts: NOT KNOWN, the half stays unasked'
    m=marks(sum(SW),sum(SU)); m['left']=float(np.mean(lf)); m['gate']=gate(m,Z['targets']); json.dump(m,open(f'{H}/out/F20_gateB.json','w')); say(f'winner {win} on {n} places of {len(te)} test hosts: '+' '.join(f'{k} {m[k]:+.2f}' for k in SHOW)+('   KEEPS THE MARKS' if m['gate'] else '   OUT OF THE GATE HERE')); store('B',V,K,t)
def verdict(win,rf,over=None,lk=None,marks_ok=True):
    """all in units of real ink's mean answer: win = the winner's gain over the untouched host, rf = real strokes' own patterns beyond bare ones there, over = the winner less a bare pattern, lk = the winner's fine pattern alone, laid as theirs"""
    over,lk=over or win,lk or win
    if rf[0]<.20 or rf[1]<=0: return "NOT KNOWN: REAL INK'S OWN PATTERNS AREN'T HEARD ON THESE HOSTS"
    if not marks_ok: return "NOT KNOWN: THE WINNER LOSES REAL INK'S MARKS ON THIS HALF"
    if win[0]>=.30 and win[1]>.15 and over[1]>0 and lk[0]>=.6*rf[0]: return f'YES: THE BEST NET SEES CALCULATED INK, AT {win[0]:.2f} OF ITS ANSWER TO REAL INK'
    if win[0]<.15 and win[2]<.30 and lk[0]<.5*rf[0]: return 'THE ROAD IS CLOSED'
    return 'NOT KNOWN: TOO FEW HOSTS' if win[1]<=0 else 'NOT KNOWN: NOT SURELY MORE THAN A BARE PATTERN' if over[1]<=0 else f'IN PART, AT {win[0]:.2f}'
def word():
    fresh(); Q=json.load(open(f'{H}/out/F20_pick.json')); L,_,te=hosts(); ok=json.load(open(f'{H}/out/F20_gateB.json'))['gate']; O={}; w_=[]; f=lambda x:f'{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]'
    for less in (False,True):
        k,a=gains('B',less); u=unit(less); T=a[k[:,3]==-1]; w=wid(L,k[k[:,3]==-1,1]); g=lambda n:(a[k[:,3]==n]-T)/u[0]; W,B,R,N_,O_,Lk=boot(g(0),w),boot(g(1),w),boot(g(2)-g(3),w),boot(g(3),w),boot(g(0)-g(3),w),boot(g(4)-g(5),w); say(f'TEST HALF, {"inside less outside" if less else "inside"}: {len(T)} places, {len(np.unique(w))} windows, untouched {T.mean():+.2f}, unit {u[0]:+.2f} [{u[1]:+.2f}, {u[2]:+.2f}]\n  winner {Q["winner"]}: {f(W)} of real ink\'s mean answer\n  its fine pattern alone: {f(Lk)}; real strokes\' own patterns beyond bare ones: {f(R)}\n  the winner less a bare pattern: {f(O_)}; a bare pattern: {f(N_)}; my film B: {f(B)}'); w_.append(verdict(W,R,O_,Lk,ok)); O['less' if less else 'inside']=dict(win=W,film=B,real=R,bare=N_,over=O_,like=Lk)
    kind=[q.split(':')[0].split(',')[0] for q in w_]; v=w_[int(O['less']['win'][0]<O['inside']['win'][0])] if kind[0]==kind[1] else f'CANNOT TELL (inside: {w_[0]}; inside less outside: {w_[1]})'; left=[q for q in Q['left'] if q!=Q['winner']]
    if v.startswith('THE ROAD'): v='THE WINNER FAILS; THE OTHER FORMS ARE NOT KNOWN' if not Q['heard'] else 'THE WINNER FAILS; NOT EXCLUDED: '+', '.join(left) if left else closed(Q['asked'])
    say(f'inside: {w_[0]}; inside less outside: {w_[1]}\nWORD: {v}'); json.dump(dict(O,winner=Q['winner'],word=v,both=w_),open(f'{H}/out/F20_WORD.json','w'))
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); y,x=np.indices((N,N)); K_=F.K; i=np.zeros((N,N),bool); i[40:120,40:120]=1; nz=(gs(r.standard_normal((K_,N,N)),(1,1.5,1.5))*60).astype(f4); ln=(6*np.sin(2*np.pi*y/9)*np.ones((K_,1,1))).astype(f4); q=nz+ln; s=np.full((K_,N,N),100.,f4); S0=sums(q,s,i); m=marks(S0,S0); ok('the same twice: nothing changed',all(abs(v)<1e-9 for k,v in m.items() if k!='own') and m['own']>0); m=marks(sums(nz+.5*ln,s+3,i),S0); ok(f'lines halved in height (a quarter of their power left), 3 grey brighter: lost {m["lost"]:.2f}, lines {m["lines"]:.2f}, bright {m["bright"]:+.2f}, strength {m["strength"]:+.2f}',abs(m['lines']-.75)<.13 and m['lost']>.3 and abs(m['bright']-3)<.01 and m['strength']<0)
    m=marks(sums(q+(gs(r.standard_normal((K_,N,N)),(1,1.5,1.5))*40).astype(f4),s,i),S0); ok(f'a pattern without direction laid on top: lost {m["lost"]:.2f}, but lines only {m["lines"]:+.2f}',m['lost']>.1 and abs(m['lines'])<.08); q3=q.copy(); q3[:,40:80,40:80]*=.3; m=marks(sums(q3,s,i),S0); ok(f'a calm quarter is seen: calm {m["calm"]:+.2f}',m['calm']<-.4); T=dict(bright=(2.1,),strength=(0.02,),lost=(.4,),lines=(.4,),calm=(0.,)); b=dict(bright=2.,strength=.05,lost=.35,lines=.35,calm=-.05,left=1.); ok('the gate lets a likely ink through and stops smooth, dim, strong, lineless and falsely lineless ones, and those whose face is lost',gate(b,T) and not any(gate(dict(b,**e),T) for e in (dict(calm=-.4),dict(bright=.5),dict(strength=.3),dict(lost=.9),dict(lost=.05),dict(lines=0.),dict(left=.8))))
    V=verdict; R_=(.43,.25,.6); ok('the words',V((.35,.2,.5),R_).startswith('YES') and V((.05,-.02,.12),R_)=='THE ROAD IS CLOSED' and V((.2,.1,.3),R_).startswith('IN PART') and V((.32,.2,.5),(.9,.5,1.2)).startswith('IN PART') and V((.32,.2,.5),(.3,.2,.4),over=(.02,-.1,.1)).startswith('NOT KNOWN: NOT SURELY') and all(V(q,R_,marks_ok=False).startswith('NOT KNOWN: THE WINNER LOSES') for q in ((.35,.2,.5),(.05,-.02,.12))) and V((.05,-.02,.12),(.05,-.1,.2)).startswith('NOT KNOWN: REAL') and V((.05,-.3,.4),R_)=='NOT KNOWN: TOO FEW HOSTS'); c_=closed(['pool','torn']); ok('closed names what was judged and what was not',c_.startswith('THE ROAD IS CLOSED FOR pool, torn; NOT JUDGED') and 'crumb50' in c_ and 'filmB' not in c_)
    ch,te,sd=halve(list(range(20)),lambda j:f'w{j//2}',lambda q:np.mean([j%2 for j in q]),.5); ok(f'the halving: {len(ch)} and {len(te)}, no window in both',len(ch)==len(te)==10 and not {j//2 for j in ch}&{j//2 for j in te})
    w=np.arange(12); b_=np.array([boot(r.normal(0,1,12),w,400)[1:] for _ in range(300)]); cv=((b_[:,0]<0)&(b_[:,1]>0)).mean(); ok(f'the ranges hold the truth in {cv:.2f} of 300 made-up tests with 12 windows',cv>.91); L=json.load(open(f'{H}/out/BARE92.json')); K=able(L); ok(f'hosts: {len(K)} on {len(set(wid(L,K)))} windows',len(set(wid(L,K)))>=12)
if __name__=='__main__': dict(targets=targets,ground=ground,tune=tune,cut1=cut1,pick=pick,cut2=cut2,word=word,test=test)[mode]()
