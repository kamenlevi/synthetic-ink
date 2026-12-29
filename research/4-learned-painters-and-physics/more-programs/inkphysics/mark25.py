"""mark25.py check LESSON.npz | real LESSON.npz SQUARES.npz | A | B | K | M | N | L | T | same : THE COUNT OF the test page. Can a rule taught ONLY by made strokes, my newer ink against five kinds of papyrus WITHOUT ink, tell real ink from the FINAL net's natural false marks, as loud, as large and as strong against the papyrus round them? PHerc 0139, windings the net never met. Finding marks, pairs, ranges, luck, 'own knowledge' and the five words are mark22.py's and mark20.py's, unchanged; new is only the rule that is laid on:
A made stroke's numbers are taken as a found mark's are: mean of its cells less mean of the quiet cells (under -.21) of its crop. AT EQUAL LOUDNESS: on the strokes of the other windings a straight line in the plain net's loudness, contrast and log size, with a level of its own for each of the six kinds, is fitted to every inner number; the line's part is taken off. RULE = ink less the mean of the five other kinds, each kind the same weight; noise = untouched papyrus + half the spread inside and between ink strokes + half that of the others; all 1,360 numbers, floor 30; the judged winding teaches nothing.
check  before the squares are used: winding by winding left out, how often does ink stand above each kind, at equal loudness (its line taken off the scores too)? .80 or more with both... a lower end over .60 for EVERY kind, else NO RULE and the squares stay unread
real   the word. All lesson strokes and all squares come from one machine, lab ane's inner door (the judge: never two rulers in one lesson). Beside it, no word: the rule as filed on 24 Dec (film + smooth less seams, stored card numbers), my new ink alone
A..T   known cases with invented numbers; same: with the old lesson this road gives mark20's own numbers"""
import sys,json,hashlib,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,mark20 as M,mark22 as Q; from scipy.linalg import cho_factor,cho_solve; from scipy.stats import t as Td
H=M.J.H; f4=np.float32; KIND=('none','torn','even','cracks','seam'); say=lambda x:print(x,flush=True)
src=open(M.__file__).read(); i=src.index('def count('); j=src.index('def stored():'); body=src[i:j]
def sub(a,b):
    global body
    assert body.count(a)==1,(body.count(a),a[:80]); body=body.replace(a,b)
sub("I=made(*D['ink'][:3]); S=made(*D['seam'][:3]); iw,sw=D['ink'][3][I[2]],D['seam'][3][S[2]]","I,S=D['I'],D['S']; iw,sw=D['iw'],D['sw']")
sub("sc[nm][t]=X[t][:,c]@rule(P,q,D['S0'],c)","sc[nm][t]=X[t][:,c]@D['rule'](P,q,D['S0'],c,a)")
sub("rl.permutation(len(I[0]))>=len(S[0])","rl.permutation(len(I[0]))>=min(len(S[0]),len(I[0])//2)")
NS=dict(M.__dict__); exec(compile(body,'mark20_count','exec'),NS); count=NS['count']
def stroke(R,G,on):
    """numbers of made strokes as of found marks -> x, cells' own deviations, loudness, contrast, log size, which ones hold 3 cells and 8 quiet ones"""
    x=[];e=[];z=[];k=[]
    for i in range(len(G)):
        q=(G[i]<M.T0)&~on[i]
        if on[i].sum()<3 or q.sum()<8: continue
        c=R[i][on[i]]; x.append(c.mean(0)-R[i][q].mean(0)); e.append(c-c.mean(0)); z.append((G[i][on[i]].mean(),G[i][on[i]].mean()-G[i][q].mean(),np.log(on[i].sum()))); k.append(i)
    return np.array(x),e,np.array(z),np.array(k)
class Lesson:
    """rows [n,36,p] already in one unit, logit, on, what, wind"""
    def __init__(s,R,G,on,what,wind,S0):
        x,e,z,k=stroke(R,G,on); w=what[k]; g=np.isin(w,('ink',)+KIND); ix=np.flatnonzero(g); s.x,s.e,s.z,s.k,s.w=x[ix],[e[i] for i in ix],z[ix],w[ix],np.asarray(wind)[k][ix]; s.kinds=[q for q in KIND if (s.k==q).any()]; s.S0=S0; s.n={q:int((s.k==q).sum()) for q in ['ink']+s.kinds}; s.memo={}
    def fold(s,a,c,ink=None,plain=False):
        """the weights with winding a left out; ink: another list of strokes in the ink's place (luck); plain: ink alone"""
        o=np.flatnonzero(s.w!=a); K=['ink']+s.kinds; Z=s.z[o]-s.z[o].mean(0); A=np.column_stack([(s.k[o]==q)*1. for q in K]+[Z]); B=np.linalg.lstsq(A,s.x[o][:,c],rcond=None)[0][len(K):]; X=s.x[o][:,c]-Z@B; d=lambda q:np.flatnonzero(s.k[o]==q); cv=lambda js:(lambda m:m.T@m/len(m))(np.concatenate([s.e[o[j]][:,c] for j in js])); bt=lambda js:np.cov(X[js].T); I=d('ink'); L=30.*len(c)/1360; N=s.S0[np.ix_(c,c)]+L*np.eye(len(c)); m=X[I].mean(0)
        if plain: N=N+cv(I)+bt(I)
        else: N=N+.5*(cv(I)+bt(I))+.5*np.mean([cv(d(q))+bt(d(q)) for q in s.kinds],0); m=m-np.mean([X[d(q)].mean(0) for q in s.kinds],0)
        return cho_solve(cho_factor(N.astype(f4)),m.astype(f4))
    def rule(s,P,q,S0,c,a):
        key=(a,len(c),q is None)
        if key not in s.memo: s.memo[key]=s.fold(a,c,plain=q is None)
        return s.memo[key]
    def check(s,out=say,n=2000):
        """winding by winding left out: ink above each kind at equal loudness"""
        c=np.arange(s.x.shape[1]); v=np.zeros(len(s.x))
        for a in np.unique(s.w): t=s.w==a; v[t]=s.x[t]@s.fold(a,c)
        ow=np.zeros(len(v)); K=['ink']+s.kinds
        for a in np.unique(s.w): o=s.w!=a; mu=s.z[o].mean(0); b=np.linalg.lstsq(np.column_stack([(s.k[o]==q)*1. for q in K]+[s.z[o]-mu]),v[o],rcond=None)[0][len(K):]; ow[~o]=v[~o]-(s.z[~o]-mu)@b
        u=np.unique(s.w); r=np.random.default_rng(1); good=True; f=lambda q,w:(lambda A,B,wa,wb:float((((A[:,None]>B[None])+.5*(A[:,None]==B[None]))*wa[:,None]*wb[None]).sum()/max((wa[:,None]*wb[None]).sum(),1e-9)))(ow[s.k=='ink'],ow[s.k==q],w[s.k=='ink'],w[s.k==q]); out(f'strokes that can teach: {s.n}, windings {u.tolist()}')
        for q in s.kinds:
            e=f(q,np.ones(len(v))); b=np.array([f(q,np.bincount(np.searchsorted(u,r.choice(u,len(u))),minlength=len(u))[np.searchsorted(u,s.w)].astype(float)) for _ in range(n)]); b=b[np.isfinite(b)&(b>0)] if (b>0).any() else b; h=Td.ppf(.975,len(u)-1)*b.std()*np.sqrt(len(u)/(len(u)-1)); ok=e>=.80 and e-h>.60; good&=ok; out(f'  ink above {q:7s} at equal loudness {e:.2f} [{e-h:.2f}, {min(e+h,1):.2f}]{"" if ok else "   under the bar"}')
        out('CHECK: '+('THE RULE KNOWS INK FROM ALL FIVE: the squares may be used' if good and len(s.kinds)==5 else 'NO RULE: it doesn\'t know made ink from made papyrus without ink; the squares stay unread')); return bool(good and len(s.kinds)==5)
def lesson(f):
    fi=f'{H}/big/LAY/IN_LESSON25.npz'; z=np.load(fi); o=np.load(f); assert str(o['md5_in'])==hashlib.md5(open(fi,'rb').read()).hexdigest(),'answers to another list'; assert 'reader' in o.files and str(o['reader'])=='engine','not from the inner door'; i=o['i']; assert len(np.unique(i))==len(z['v']) and np.isfinite(o['rows']).all(),'the lesson is not whole'; R=o['rows'].astype(f4); w=z['what'][i]; un=w=='untouched'; a=R[un].reshape(-1,R.shape[-1]); sd=a.std(0)+1e-6; R=R/sd; a=R[un].reshape(-1,R.shape[-1]); a=a-a.mean(0); return Lesson(R,o['logit'].astype(float),z['on'][i],w,z['wind'][i],(a.T@a/len(a)).astype(f4)),sd
def dress(D,L): D.update(I=(L.x[L.k=='ink'],[L.e[i] for i in np.flatnonzero(L.k=='ink')]),S=(L.x[L.k!='ink'],[L.e[i] for i in np.flatnonzero(L.k!='ink')]),iw=L.w[L.k=='ink'],sw=L.w[L.k!='ink'],S0=L.S0,rule=L.rule); return D
CASE=dict(A='real marks carry what parts made ink from its twins, false ones what the twins carry: TELLS THEM APART',B='real and false alike in every inner number: WORTH NOTHING',K='as loud, the papyrus round the FALSE ones louder, made ink teaches nothing but loudness: never a pass',N='as K, the inner numbers carry the net\'s loudness clearly: never a pass',M='as K, but real ones carry a mark of their own which made ink teaches: must pass',L='made ink differs from its twins by loudness ALONE: NO RULE',T='made ink and its twins alike in shape, ink adds a mark of its own; false marks carry the shape, real ones shape and ink: TELLS THEM APART')
def fake(case,nw=5,p=160):
    base={'A':'A','B':'B','K':'K','N':'N','M':'M','L':'B','T':'B'}[case]; D=Q.fake(base,nw); r=np.random.default_rng(ord(case)+77); d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(p)); g=np.random.default_rng(ord(base)+5); dd=lambda:(lambda e:e/np.sqrt((e**2).mean()))(g.standard_normal(p)); u,s,x,l=dd(),dd(),dd(),dd(); a=.45; shape=d(); own={q:d() for q in KIND}
    if case=='T':
        for i in range(len(D['G'])): on=(D['G'][i]>=M.T0); D['R'][i][on]+=a*(.8*shape+(.6*u if (D['C'][i][on]==1).any() else 0))
    R=[];G=[];O=[];W=[];K=[]
    for w_,n in [('ink',40)]+[(q,40) for q in KIND]:
        for k in range(n):
            q=r.normal(size=(36,p)); gg=r.normal(-3,.8,36); o=np.zeros(36,bool); o[[7,8,13,14,19]]=True; loud=r.normal({'ink':.8 if case=='L' else -.3}.get(w_,-.6),.7); gg[o]=loud+r.normal(0,.2,5); mark=(u if w_=='ink' and case not in 'KNL' else 0*u)+(.0 if w_=='ink' or case=='L' else 1.)*(s if case=='A' else own.get(w_,0*u)*(.5 if case!='T' else .3))+(shape if case=='T' else 0); q[o]+=a*(mark+.6*d())+ (.5*(loud+3)*l if case in 'KNL' else .15*(loud+3)*l); R.append(q); G.append(gg); O.append(o); W.append(k%nw); K.append(w_)
    return dress(D,Lesson(np.array(R,f4),np.array(G),np.array(O),np.array(K),np.array(W),np.eye(p,dtype=f4))),None
if __name__=='__main__':
    a=sys.argv[1]
    if a in CASE:
        print('CASE',a+',',CASE[a]); D,_=fake(a); L=D['rule'].__self__; ok=L.check()
        if ok or a!='L': count(D,say)
    elif a=='same':
        D=Q.fake('A'); I,S=M.made(*D['ink'][:3]),M.made(*D['seam'][:3]); res0=M.count(dict(D),lambda x:None); E=dict(D,I=I[:2],S=S[:2],iw=D['ink'][3][I[2]],sw=D['seam'][3][S[2]],rule=lambda P,q,S0,c,a:M.rule(P,q,S0,c)); NS2=dict(M.__dict__); exec(compile(body.replace("min(len(S[0]),len(I[0])//2)","len(S[0])"),'mark20_count','exec'),NS2); res1=NS2['count'](E,lambda x:None); say(('PASS' if res0==res1 else 'FAIL')+f' the old lesson through the new road gives mark20\'s own word and numbers: {res0["word"]} {res0["strict"]:.4f} / {res1["word"]} {res1["strict"]:.4f}')
    elif a in ('check','real'):
        L,sd=lesson(sys.argv[2]); ok=L.check()
        if a=='real':
            f=f'{H}/out/MARKS2_WORD.json'; assert not os.path.exists(f),'counted already'; assert os.path.exists(f'{H}/FILED_MARKS_2_PASS.txt'),'the rule waits for the checker'
            if not ok: json.dump(dict(word='NO RULE'),open(f,'w')); sys.exit()
            fi=f'{H}/big/LAY/IN_MARKS.npz'; z=np.load(fi); z={k:z[k] for k in z.files if k!='v'}; o=np.load(sys.argv[3]); assert str(o['md5_in'])==hashlib.md5(open(fi,'rb').read()).hexdigest() and str(o['reader'])=='engine','answers to another list, or not from the inner door'; R,G,C,w,v,k=Q.squares(z,o['rows'],o['logit'].astype(float),o['i'],sd); say(f'{len(G)} squares read whole'); res=count(dress(dict(R=R,G=G,C=C,wind=w,win=v),L),say); json.dump(res,open(f,'w'),default=float)
            say('\nBESIDE IT, NO WORD: the rule as filed on 24 Dec (film + smooth less seams, stored card numbers; its weights are laid on the same marks)'); E=M.stored(); R,G,C,w,v,k=Q.squares(z,o['rows'],o['logit'].astype(float),o['i'],E['sd']); E.update(R=R,G=G,C=C,wind=w,win=v); M.count(E,say)
