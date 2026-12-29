"""judge10.py TAG: THE COUNT OF the test page: epoch 9 (learned 0814, 0841, 0009B only) on FRESH places BY LOT of two scrolls it has never seen (IN10.npz), whole windings or surfaces left out of every lesson.
Rules, no label in them: INK = film + smooth (each mark brought to size 1), read out of the 384 numbers of the first decoder step, floor 30 x 384/1360; noise = half the spread of all cells of crops by lot of other windings and of the bare twins, half the spread inside the strokes. OWN MARK = the same with everything the ink-free controls do (seam, roll, rough) taken out. SELF = the net's loudest tenth of unlabelled cells by lot of other windings, read out of the fine stages (192, 96, 48). PACKAGE = g + SELF (its tenth picked by g + .5 INK) + .5 INK. Measure: REAL INK of the other windings (all labelled cells there), the better of stage 384 and all stages.
A reads: share = (INK - .5) / (REAL - .5); PASS if .90 or more and INK of equal number beats rough, roll and seam, both ranges above 0; NO WORD if REAL is under .60. B a mark of its own: OWN MARK above .5, both ranges. C helps: PACKAGE less the net alone, both ranges (97.5 %) above 0. D ink adds: PACKAGE less (g + SELF), both ranges above 0; also over both scrolls together."""
import sys,glob,time,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J; from scipy.linalg import cho_factor,cho_solve; from scipy.stats import t as Td
C_=J.C_; mid=J.mid; f4=np.float32; S384,FINE,ALL=np.arange(640,1024),np.arange(1024,1360),np.arange(1360); CTR=('seam','roll','rough'); t0=time.time()
def cov(B): B=B-B.mean(0); return (B.T@B/len(B)).astype(f4)
class Scroll:
    def __init__(s,sc,tag):
        D=J.load(sc,'e9'); R,G,kind,grp,name,cel,wind=(D[k] for k in ('R','G','kind','grp','name','cel','wind')); z=np.load(f'{C_}/IN10.npz'); q=lambda f:int(f.split('_')[-1][:-4]); O=[np.load(f) for f in sorted(glob.glob(f'{C_}/OUT10{tag}_[0-9]*.npz'),key=q)]; ix=np.concatenate([o['i'] for o in O]); r10=np.concatenate([o['rows'] for o in O]).astype(f4); g10=np.concatenate([o['logit'] for o in O]).astype(float); m=z['kind'][ix]=='lot'+sc; full=(z['kind']=='lot'+sc).sum(); print(f'PHerc {sc}: {int(m.sum())} of {int(full)} fresh crops read'); assert m.sum()>=.8*full,'too few fresh places read: no word'; s.sc=sc; jx=ix[m]; l=D['lot']
        pool=[(r10[m],g10[m],z['cells'][jx],z['wind'][jx],z['win'][jx],1)]+([(l['R'],l['G'],l['cel'],l['wind'],-1-l['win'],0)] if l else []); s.L=np.concatenate([mid(a) for p in pool for a in p[0]]); s.gl=np.concatenate([mid(a) for p in pool for a in p[1]]); s.Yl=np.concatenate([p[2].ravel() for p in pool]); s.wl=np.concatenate([np.repeat(p[3],36) for p in pool]); s.vl=np.concatenate([np.repeat(p[4],36) for p in pool]); s.new=np.concatenate([np.full(36*len(p[0]),bool(p[5])) for p in pool])
        re=np.flatnonzero(kind=='real'); s.X=np.concatenate([mid(R[i]) for i in re]); s.Y=np.concatenate([cel[i] for i in re]); s.wx=np.repeat(wind[re],36); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; it=list(tw.values()); s.T=np.concatenate([mid(R[i]) for i in it]); s.wt=np.repeat(wind[it],36); sd=np.concatenate([s.L,s.T]).std(0)+1e-6; s.L,s.X,s.T=((a/sd).astype(f4) for a in (s.L,s.X,s.T)); s.A={}
        def arm(nm,E): s.A[nm]=(np.concatenate([(a[o]-b[o])/sd for a,b,o,*_ in E]).astype(f4),np.concatenate([(a[o]-np.median(b,0))/sd for a,b,o,*_ in E]).astype(f4),np.concatenate([[w_]*int(o.sum()) for a,b,o,w_,p_ in E]),np.concatenate([[p_]*int(o.sum()) for a,b,o,w_,p_ in E]))
        for nm in dict.fromkeys(name[(kind!='real')&(kind!='other')&~np.isin(name,('twin','mbare'))]):
            E=[(R[i],R[tw[kind[i],grp[i]]],cel[i]==1,wind[i],int(grp[i])) for i in np.flatnonzero(name==nm) if (kind[i],grp[i]) in tw and (cel[i]==1).any()]; arm(nm,E)
        k=z['kind'][ix]=='seam'
        if sc=='P4' and k.any(): arm('seam',[(a,R[tw['made',int(z['grp'][i])]],z['cells'][i]==1,z['wind'][i],int(z['grp'][i])) for a,i in zip(r10[k],ix[k])])
        s.n={k:len(np.unique(v[3])) for k,v in s.A.items()}; W=np.unique(s.wl); s.F=[[] for _ in range(7 if sc=='0139' else len(W))]; [s.F[int(np.argmin([sum((s.wl==q).sum() for q in g) for g in s.F]))].append(x) for x in sorted(W,key=lambda x:-(s.wl==x).sum())]; s.c=J.Count(s.Yl[s.new],s.vl[s.new],s.wl[s.new]); s.g=s.gl/s.gl.std()
    def rule(s,cols,job):
        """r for every pool cell, its winding left out"""
        L=f4(30.*len(cols)/1360); E=np.eye(len(cols),dtype=f4); out=np.zeros(len(s.gl))
        for f in s.F:
            te=np.isin(s.wl,f); T=s.T[~np.isin(s.wt,f)][:,cols]; P=s.L[~te][:,cols]; B=np.concatenate([P,T]); S0=cov(B); F0=cho_factor(S0+L*E); size=lambda m:m/np.sqrt(m@cho_solve(F0,m)); solve=lambda m,S1,X=0:cho_solve(cho_factor((f4(.5)*(S0+S1)+L*E+X).astype(f4)),m); v=job(dict(f=f,te=te,P=P,cols=cols,size=size,solve=solve)); out[te]=s.L[te][:,cols]@v/(B@v).std()
        return out
    def ink(s,cols,kinds,counter=(),st=1,k0=0):
        key=(len(cols),kinds,counter,st,k0); m_=s.__dict__.setdefault('memo',{})
        if key not in m_: m_[key]=s._ink(cols,kinds,counter,st,k0)
        return m_[key]
    def _ink(s,cols,kinds,counter,st,k0):
        def job(x):
            def mark(k): d,q,w,p=s.A[k]; m=~np.isin(w,x['f'])&(p%st==k0); return x['size'](d[m][:,x['cols']].mean(0)),cov(q[m][:,x['cols']])
            M=[mark(k) for k in kinds]; X=f4(0)
            for k in counter: a=mark(k)[0]; X=X+f4(1e3)*np.outer(a,a)
            return x['solve'](np.mean([a for a,_ in M],0),np.mean([b for _,b in M],0),X)
        return s.rule(cols,job)
    def loud(s,cols,sel):
        def job(x): q=sel[~x['te']]; hi=x['P'][q>=np.quantile(q,.9)]; return x['solve'](hi.mean(0)-x['P'][q<=np.quantile(q,.5)].mean(0),cov(hi))
        return s.rule(cols,job)
    def real(s,cols):
        m_=s.__dict__.setdefault('memo',{}); key=('real',len(cols))
        if key not in m_: m_[key]=s._real(cols)
        return m_[key]
    def _real(s,cols):
        def job(x): o=~np.isin(s.wx,x['f']); y=s.Yl[~x['te']]; a=np.concatenate([s.X[o&(s.Y==1)][:,cols],x['P'][y==1]]); b=np.concatenate([s.X[o&(s.Y==2)][:,cols],x['P'][y==2]]); return x['solve'](a.mean(0)-b.mean(0),cov(a))
        return s.rule(cols,job)
fm=lambda r,d=3:f'{r[0]:+.4f} [{r[1][0]:+.{d}f}, {r[1][1]:+.{d}f}] [{r[2][0]:+.{d}f}, {r[2][1]:+.{d}f}]'; up=J.up; W={}; DD=[]
def say(x): print(x,flush=True)
def judge(sc,tag,out=say):
    s=Scroll(sc,tag); c=s.c; cn=lambda r:c(r[s.new]); own=cn(s.g); q=c.rng(((own,),lambda a:a)); out(f'\n######## PHerc {sc}: fresh places by lot: {len(c.ix)} windows with both kinds, {c.k} windings or surfaces, {int(c.den.sum())} inked cells. THE NET ALONE {q[0]:.4f} [{q[1][0]:.3f}, {q[1][1]:.3f}] [{q[2][0]:.3f}, {q[2][1]:.3f}]  ({time.time()-t0:.0f}s)')
    K=('film','smooth'); I_=s.ink(S384,K); ink=cn(I_); r1,r2=cn(s.real(S384)),cn(s.real(ALL)); best=r1 if c.val(r1)>=c.val(r2) else r2; sh=c.rng(((ink,best),lambda a,b:(a-.5)/(b-.5))); out(f'rule alone: INK {c.val(ink):.4f}; REAL INK stage 384 {c.val(r1):.4f}, all stages {c.val(r2):.4f}; share {fm(sh)}'); bad=[]
    for n in ('rough','roll','seam'):
        st=max(1,int(round((s.n['film']+s.n['smooth'])/s.n[n]))); e=np.mean([cn(s.ink(S384,K,st=st,k0=k)) for k in J.ways(st)],0); d=c.diff(e,cn(s.ink(S384,(n,)))); bad+=[] if up(d) else [n]; out(f'  INK of equal number ({s.n[n]} strokes) less {n}: {fm(d)}; {n} alone {c.val(cn(s.ink(S384,(n,)))):.4f}')
    for a,b in (('smooth','flat'),('film','blur')):
        if b in s.A: out(f'  print, {a} {c.val(cn(s.ink(S384,(a,)))):.4f} less {b} {c.val(cn(s.ink(S384,(b,)))):.4f}: {fm(c.diff(cn(s.ink(S384,(a,))),cn(s.ink(S384,(b,)))))}')
    nw='NO WORD: real ink itself reads under .60' if c.val(best)<.60 else ''; wa=nw or ('FAIL, share under .90' if sh[0]<.9 else 'SHARE REACHED, BUT '+' AND '.join(bad)+' WITHOUT INK DO AS WELL' if bad else 'PASS'+(' FIRMLY' if min(sh[1][0],sh[2][0])>=.9 else ', NOT FIRM')); o=cn(s.ink(S384,K,CTR)); ow=c.rng(((o,),lambda a:a-.5)); wb='YES' if up(ow) else 'NOT SHOWN'; out(f'OWN MARK (seam, roll, rough taken out), above .5: {fm(ow)}')
    se=s.loud(FINE,s.g); pk=s.loud(FINE,s.g+.5*I_); A,B=cn(s.g+se),cn(s.g+pk+.5*I_); d1=c.diff(B,own,1.25); d0=c.diff(A,own); d2=c.diff(B,A); out(f'beside the net: PACKAGE {fm(d1)} (97.5 %); SELF alone {fm(d0)}; INK alone {fm(c.diff(cn(s.g+.5*I_),own))}; REAL INK (all stages, weight .5) {fm(c.diff(cn(s.g+.5*s.real(ALL)),own))}\nwhat the ink adds (PACKAGE less SELF): {fm(d2)}'); wc='HELPS' if up(d1) else 'HARMS' if J.dn(d1) else 'NOT SHOWN'; wd='ADDS' if up(d2) else 'NOT SHOWN'; out(f'WORDS, PHerc {sc}: A reads: {wa} | B a mark of its own: {wb} | C the package helps: {wc} | D the ink adds: {wd}'); W[sc]=dict(A=wa,B=wb,C=wc,D=wd,share=sh,own=ow,pack=d1,adds=d2); DD.append((c,B,A,own)); return s
if __name__=='__main__':
    tag=sys.argv[1]
    for sc in ('P4','0139'): judge(sc,tag)
    for lab,i,j in (('what the ink adds, both scrolls together',1,2),('the package, both scrolls together',1,3)):
        v=np.mean([d[0].val(d[i]-d[j]) for d in DD]); a=np.mean([d[0].draws(d[i]-d[j])[0] for d in DD],0); b=np.mean([d[0].draws(d[i]-d[j])[1] for d in DD],0); k=sum(d[0].k for d in DD)-2; e=Td.ppf(.975,k)*b.std()*np.sqrt((k+2)/k); r=(float(v),(float(np.percentile(a,2.5)),float(np.percentile(a,97.5))),(float(v-e),float(v+e))); W[lab]=r; print(f'\n{lab}: {fm(r)}  '+('ABOVE 0' if up(r) else 'not shown'))
    json.dump(W,open(f'{J.H}/out/JUDGE10_{tag}.json','w'),default=float); print(f'({time.time()-t0:.0f}s)')
