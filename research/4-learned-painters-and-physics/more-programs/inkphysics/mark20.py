"""mark20.py [real|dry|A|B|C|D]: THE COUNT OF the test page. The winner's FINAL net on PHerc 0139, stored numbers (big/CARD/IN.npz with OUT_*.npz; windings the net never learned). Can a rule taught ONLY by made strokes tell REAL INK from the net's NATURAL FALSE MARKS, as loud and as large?
MARK, as one would find it on a scroll without letters: connected cells of 16 px (8 neighbours, 3 or more) where the PLAIN net's log odds are T = -.21 or more. ROUND IT: the quiet cells of the same crop (under T), 8 or more. A mark's numbers = mean of its cells less mean of the quiet cells, one unit for the whole scroll; no crop's middle, no twin, no label. TRUTH, from the labels, only to count: REAL if .6 or more of its cells are inked; FALSE if all its cells are bare and none touches an inked or unsure one; else left out.
RULE 1 (the one that counts), INK LESS SEAM: strokes of film and smooth (str, nf) against lab mark's 36 seams, each stroke's numbers taken the same way (its cells less the quiet cells round it), all 1,360 numbers, floor 30; the judged winding left out. Prints: rule 2, ink alone; the same two in the fine stages; the net's own loudness; its contrast to the quiet cells; and what could be reached at most, a rule taught by the real and false marks of the other windings (needs labels).
COUNT, on pairs of one false and one real mark; share of pairs in which the real one stands higher, every false mark the same weight; .50 = guessing. Two sets of pairs:
 PAGE: as loud (within .3 of the spread of all marks) and as large (within a factor 1.6), 3 or more real partners.
 STRICT (the judge's the test rules: the same AND as strong against the papyrus round them (the PLAIN net's contrast, within .5 of its spread), 2 or more partners. THE WORD IS SPOKEN ON THESE.
ITS OWN KNOWLEDGE (INKPHYSICS, case N; ruled by the judge 22:58:21, part of the test rules: 'within .5 of the spread' leaves some contrast in the pairs, and a rule that IS the plain contrast could pass by it. So a straight line in loudness, contrast and log size is fitted to rule 1 on the marks of the OTHER windings, with a level of its own for real and for false marks; only the slopes' part is taken off, and the rest must stand above .50 on the strict pairs too, both lower ends.
Ranges: windings drawn again (t range), windows drawn again. LUCK OF THE DIRECTION: 1,000 rules that know nothing: as many INK strokes as there are seams, drawn by lot, against the other ink strokes; rule 1 must stand above 97.5 % of them.
WORD: NO WORD if fewer than 20 false marks have strict partners. TELLS THEM APART if on the strict pairs rule 1 reaches .65, both lower ends lie above .50, it stands above the luck and its own knowledge holds; WEAK if only the .65 is missing; NO MORE THAN THE PLAIN NET'S OWN LOUDNESS AND CONTRAST TELL if it holds on the page's pairs only, or without knowledge of its own: a no for judging finds; else WORTH NOTHING AGAINST NATURAL FALSE MARKS. Printed beside, without a word: rule 1 less the net's loudness and less its contrast on the same pairs.
dry = the stored numbers with the truth dealt out by lot among the marks (tells nothing); A B C D = known cases with invented numbers."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J; from scipy import ndimage as ndi; from scipy.linalg import cho_factor,cho_solve; from scipy.stats import t as Td
f4=np.float32; T0=-.21; E=np.ones((3,3),int); FINE=np.arange(1024,1360); INK=('str','nf')
def marks(R,G,C):
    """-> list of dicts for crops R [n,36,p], G [n,36], C [n,36] (1 inked, 2 bare, 0 unsure)"""
    o=[]
    for i in range(len(G)):
        g=G[i].reshape(6,6); c=C[i].reshape(6,6); q=g<T0
        if q.sum()<8: continue
        l,k=ndi.label(~q,E)
        for a in range(1,k+1):
            m=l==a
            if m.sum()<3: continue
            ink=(c[m]==1).mean(); clean=(c[m]==2).all() and (c[ndi.binary_dilation(m,E)]==2).all(); kind=1 if ink>=.6 else 0 if clean else -1; o.append(dict(crop=i,n=int(m.sum()),loud=float(g[m].mean()),con=float(g[m].mean()-g[q].mean()),x=R[i][m.ravel()].mean(0)-R[i][q.ravel()].mean(0),e=R[i][m.ravel()]-R[i][m.ravel()].mean(0),kind=kind))
    return o
def made(R,G,on):
    q=G<T0; x=[];e=[];k=[]
    for i in range(len(G)):
        z=q[i]&~on[i]
        if on[i].sum()>=3 and z.sum()>=8: x.append(R[i][on[i]].mean(0)-R[i][z].mean(0)); e.append(R[i][on[i]]-R[i][on[i]].mean(0)); k.append(i)
    return np.array(x),e,np.array(k)
def rule(P,Q,S0,c):
    """P, Q = (x, list of cells) of the two sides; Q None = ink alone"""
    cv=lambda e:(lambda a:a.T@a/len(a))(np.concatenate(e)[:,c]); bt=lambda x:np.cov(x[:,c].T); L=30.*len(c)/1360; A=S0[np.ix_(c,c)]+(.5 if Q else 1.)*(cv(P[1])+bt(P[0]))+(.5*(cv(Q[1])+bt(Q[0])) if Q else 0)+L*np.eye(len(c)); return cho_solve(cho_factor(A.astype(f4)),(P[0][:,c].mean(0)-(Q[0][:,c].mean(0) if Q else 0)).astype(f4))
def count(D,out=print,lot=False):
    """D: crops R, G, C, wind, win; ink (R, G, on, wind), seam (the same), papyrus S0"""
    M=[m for m in marks(D['R'],D['G'],D['C']) if m['kind']>=0]; w=np.array([D['wind'][m['crop']] for m in M]); v=np.array([D['win'][m['crop']] for m in M]); y=np.array([m['kind'] for m in M]); y=np.random.default_rng(99).permutation(y) if lot else y; X=np.array([m['x'] for m in M]); lo=np.array([m['loud'] for m in M]); n=np.array([m['n'] for m in M]); p=X.shape[1]; al=np.arange(p); fi=FINE if p==1360 else al[-p//4:]; I=made(*D['ink'][:3]); S=made(*D['seam'][:3]); iw,sw=D['ink'][3][I[2]],D['seam'][3][S[2]]; sc={k:np.zeros(len(M)) for k in ('RULE 1, made ink less seam','rule 2, made ink alone','rule 1, fine stages','rule 2, fine stages','at most: real less false marks')}; sc['the PLAIN net, loudness']=lo; sc['the PLAIN net, contrast']=np.array([m['con'] for m in M]); pk=lambda x,e,k:(x[k],[e[i] for i in np.flatnonzero(k)])
    rl=np.random.default_rng(7); LK=np.zeros((1000,len(M))); lots=np.array([rl.permutation(len(I[0]))>=len(S[0]) for _ in range(1000)]); XS=I[0]; wS=iw; eS=I[1]
    for a in np.unique(w):
        t=w==a; P=pk(I[0],I[1],iw!=a); Q=pk(S[0],S[1],sw!=a); k_=wS!=a; A_=D['S0']+np.cov(P[0].T)+(lambda c_:c_.T@c_/len(c_))(np.concatenate([eS[i] for i in np.flatnonzero(k_)]))+30.*p/1360*np.eye(p); KK=X[t]@cho_solve(cho_factor(A_.astype(f4)),(XS*k_[:,None]).T.astype(f4)); L_=lots&k_; LK[:,t]=((L_/np.maximum(L_.sum(1,keepdims=True),1)-(~lots&k_)/np.maximum((~lots&k_).sum(1,keepdims=True),1))@KK.T)
        for nm,c,q in (('RULE 1, made ink less seam',al,Q),('rule 2, made ink alone',al,None),('rule 1, fine stages',fi,Q),('rule 2, fine stages',fi,None)): sc[nm][t]=X[t][:,c]@rule(P,q,D['S0'],c)
        a1,a0=(np.flatnonzero(~t&(y==k)) for k in (1,0)); sc['at most: real less false marks'][t]=X[t]@rule((X[a1],[M[i]['e'] for i in a1]),(X[a0],[M[i]['e'] for i in a0]),D['S0'],al)
    con=sc['the PLAIN net, contrast']; Z_=np.stack([lo,con,np.log(n)],1); Z_=Z_-Z_.mean(0); s1=np.asarray(sc['RULE 1, made ink less seam'],float); OWN_='rule 1, its own knowledge'; ow=np.full(len(s1),np.nan)
    for q_ in np.unique(w):          # the judge, 22:58:21: slopes with a level of its own for real and for false marks, the judged winding left out; only the slopes' part is taken off
        o_=w!=q_; ow[~o_]=s1[~o_]-Z_[~o_]@np.linalg.lstsq(np.column_stack([y[o_]==1,y[o_]==0,Z_[o_]]).astype(float),s1[o_],rcond=None)[0][2:]
    assert np.isfinite(ow).all() and set(np.unique(y))<={0,1}; sc={'RULE 1, made ink less seam':s1,OWN_:ow,**{k_:v_ for k_,v_ in sc.items() if k_!='RULE 1, made ink less seam'}}; F,Rl=np.flatnonzero(y==0),np.flatnonzero(y==1); near=lambda f:(np.abs(lo[Rl]-lo[f])<=.3*lo.std())&(n[Rl]<=1.6*n[f])&(n[Rl]>=n[f]/1.6); page=[(f,q) for f in F for q in [Rl[near(f)]] if len(q)>=3]; strict=[(f,q) for f in F for q in [Rl[near(f)&(np.abs(con[Rl]-con[f])<=.5*con.std())]] if len(q)>=2]
    out(f'marks the net finds: real {len(Rl)}, false {len(F)} on {len(np.unique(v[F]))} windows and {len(np.unique(w[F]))} windings; loudness false {np.median(lo[F]):+.2f}, real {np.median(lo[Rl]):+.2f}; contrast false {np.median(con[F]):+.2f}, real {np.median(con[Rl]):+.2f}; cells false {np.median(n[F]):.0f}, real {np.median(n[Rl]):.0f}'); r=np.random.default_rng(0); uw=np.unique(w); uv=np.unique(v); W=np.array([(uw==a) for a in w],float); V=np.array([(uv==a) for a in v],float); BW=[W@np.bincount(r.integers(0,len(uw),len(uw)),minlength=len(uw)) for _ in range(1000)]; BV=[V@np.bincount(r.integers(0,len(uv),len(uv)),minlength=len(uv)) for _ in range(1000)]; one=np.ones(len(M)); R1='RULE 1, made ink less seam'; res={}
    def judge(PR,lab):
        """ranges, luck and differences on one set of pairs -> (holds, value, table)"""
        if len(PR)<20: out(f'\n{lab}: only {len(PR)} false marks have such partners'); return False,np.nan,{}
        f_=np.array([f for f,q in PR]); pf=np.concatenate([np.full(len(q),f) for f,q in PR]); pr=np.concatenate([q for f,q in PR]); po=np.concatenate([np.full(len(q),k) for k,(f,q) in enumerate(PR)]); K=len(np.unique(w[f_])); tab={}
        def stat(s,ww): h=(s[pr]>s[pf])+.5*(s[pr]==s[pf]); a=ww[pr]; den=np.bincount(po,a,len(PR)); num=np.bincount(po,a*h,len(PR)); g=den>0; u=ww[f_][g]; return float((u*num[g]/den[g]).sum()/max(u.sum(),1e-9))
        def rng(e,b,g): h=Td.ppf(.975,max(K-1,1))*np.std(b)*np.sqrt(K/max(K-1,1)); return e,(e-h,e+h),tuple(np.percentile(g,(2.5,97.5)))
        out(f'\n{lab}: {len(PR)} false marks have partners, on {K} windings')
        for nm,s in sc.items(): tab[nm]=(stat(s,one),np.array([stat(s,x) for x in BW]),np.array([stat(s,x) for x in BV])); q=rng(*tab[nm]); un=float(np.mean(s[Rl][:,None]>s[F][None])); out(f'  {nm:32s} {q[0]:.2f} [{q[1][0]:.2f}, {q[1][1]:.2f}] by windings [{q[2][0]:.2f}, {q[2][1]:.2f}] by windows | all marks, no partners {un:.2f}')
        for p_ in ('the PLAIN net, loudness','the PLAIN net, contrast'): q=rng(tab[R1][0]-tab[p_][0],tab[R1][1]-tab[p_][1],tab[R1][2]-tab[p_][2]); out(f'  print: rule 1 less {p_[14:]:19s} {q[0]:+.2f} [{q[1][0]:+.2f}, {q[1][1]:+.2f}] by windings [{q[2][0]:+.2f}, {q[2][1]:+.2f}] by windows')
        lk=np.array([stat(s,one) for s in LK]); hi=float(np.percentile(lk,97.5)); q=rng(*tab[R1]); out(f'  LUCK: 1,000 rules of ink against ink: middle {np.median(lk):.2f}, 95 % between {np.percentile(lk,2.5):.2f} and {hi:.2f}; rule 1 stands above {np.mean(lk<q[0]):.3f} of them'); own=rng(*tab[OWN_]); return min(q[1][0],q[2][0])>.5 and q[0]>hi,q[0],dict(tab,own=min(own[1][0],own[2][0])>.5)
    a_,ea,ta=judge(page,'PAGE: as loud and as large'); b_,eb,tb=judge(strict,'STRICT: as loud, as large and as strong against the papyrus round them (the word is spoken here)')
    word='NO WORD: fewer than 20 false marks have strict partners' if len(strict)<20 else 'TELLS THEM APART' if b_ and tb['own'] and eb>=.65 else 'WEAK' if b_ and tb['own'] else 'NO MORE THAN THE PLAIN NET\'S OWN LOUDNESS AND CONTRAST TELL' if a_ or b_ else 'WORTH NOTHING AGAINST NATURAL FALSE MARKS'; out('\nWORD: '+word); res.update(word=word,page=ea,strict=eb,n=(len(page),len(strict))); return res
def stored():
    import json,bench as BE; WD=json.load(open(f'{J.H}/out/WIND.json')); BE.wind=lambda seg:WD[seg]; TA=json.load(open(f'{J.H}/out/TAUGHT_0139.json'))['taught']          # which winding a sheet belongs to: from a stored list, no web; the windings the final net was taught
    D=J.load('0139',''); R,G,kind,grp,name,cel,wind=(D[k] for k in ('R','G','kind','grp','name','cel','wind')); tw=np.isin(name,('twin','mbare')); a=np.concatenate(R[tw]); sd=a.std(0)+1e-6; R=(R/sd).astype(f4); a=np.concatenate(R[tw]); a-=a.mean(0); S0=(a.T@a/len(a)).astype(f4); k=(kind=='real')|tw; C=np.where((kind=='real')[:,None],cel,2)[k]; win=np.where(kind=='real',grp,100000+grp+1000*(kind=='fine')+2000*(kind=='mark'))[k]; g=lambda q:(R[q],G[q],cel[q]==1,wind[q]); return dict(R=R[k],G=G[k],C=C,wind=wind[k],win=win,ink=g(np.isin(name,INK)&~np.isin(wind,TA)),seam=g((name=='seam')&~np.isin(wind,TA)),S0=S0,sd=sd)
def fake(case):
    """A: false marks look like seams, real ones like made ink | B: real and false alike in every inner number | C: they differ only by loudness | D: they differ, but not along anything made strokes teach"""
    r=np.random.default_rng(ord(case)); p=160; d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(p)); u,s,x,l=d(),d(),d(),d(); n=420; R=r.normal(size=(n,36,p)); G=r.normal(-3,.8,(n,36)); C=np.full((n,36),2); w=r.integers(0,13,n); a=.45
    for i in range(n):
        m=np.zeros((6,6),bool); y,z=r.integers(0,4,2); m[y:y+3,z:z+r.integers(1,4)]=1; m=m.ravel(); real=i<220; loud=r.normal(.8,.6); G[i][m]=np.maximum(loud+r.normal(0,.2,m.sum()),T0+.01); R[i][m]+=.2*loud*l
        if real: C[i][m]=1
        R[i][m]+=a*({'A':u if real else s,'B':x,'C':0*x,'D':x if real else -x}[case])
    def st(k,mk): q=r.normal(size=(k,36,p)); g=r.normal(-3,.8,(k,36)); o=np.zeros((k,36),bool); o[:,[7,8,13,14,19]]=True; q[o]+=a*(.7*mk+.7*d()); return q.astype(f4),g,o,r.integers(0,13,k)
    return dict(R=R.astype(f4),G=G,C=C,wind=w,win=np.arange(n)//2,ink=st(200,u),seam=st(36,s),S0=np.eye(p,dtype=f4))
if __name__=='__main__':
    a=sys.argv[1]
    if a in 'ABCD': print('CASE',a,fake.__doc__.split('|')[ord(a)-65].strip()); count(fake(a),lambda x:print(x,flush=True))
    elif a=='dry': print('DRY: TRUTH BY LOT, these numbers mean nothing'); count(stored(),lambda x:print(x,flush=True),True)
    elif a=='real':
        import os; f=f'{J.H}/FILED_MARKS_PASS.txt'; assert os.path.exists(f),'the rule waits for the checker'; count(stored(),lambda x:print(x,flush=True))
