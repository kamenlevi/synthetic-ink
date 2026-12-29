"""judge5.py 0139|P4 TAG: THE COUNT OF the test page (after three reviewers, 24 Dec 19:10). TAG e9 = epoch 9 of the First Letters winner's net, which learned only 0814, 0841, 0009B. Can its 1,360 inner numbers be read on a strange scroll by a rule taught ONLY by calculated ink laid on that scroll's own bare papyrus, and does that rule help the net's own answer?
RULE. Every crop less its own middle, in spreads of all cells. A kind's mark = mean of (stroke less its twin). CALCULATED INK = film + smooth + light + thick, each brought to size 1, averaged. Noise S = half the spread of ALL cells of the real crops of OTHER windings (labels not used, but the crops were picked with labels) and of the bare twins, half the spread inside the strokes. r = x' (S + 30)^-1 m. Beside the net: g + .5 r. Whole windings (Paris 4: surfaces) left out, strokes on them too.
RIVALS. REAL INK = the same rule from letters of the scroll's other windings (the measure). LOUDEST TENTH = the same rule from the tenth of unlabelled cells the net itself answers loudest to: no ink made. NOUGHTS at the same places: rough (papyrus' own pattern 15 % stronger), roll (a slide that follows nothing), both together, on 0139 also seam; each against calculated ink of EQUAL number of strokes (mean over the ways to thin the places out, four at the most).
COUNT: inked against bare cells of 16 px inside a window (AUC), weighted by inked cells. Ranges: by windows (4,000 draws) and by windings (t range for so few).
NO WORD if a list isn't whole, if Paris 4 reads better by .02 with the layers turned over (and the range of that difference by crops lies above 0), or if real ink's rule alone is under .70.
WORD 1 (reads): share = (calculated - .5) / (real - .5), rule alone. PASS if .90 or more AND it beats every nought (both noises: all cells; twins only) AND the loudest tenth, all ranges above 0; FIRMLY if both lower ends of the share are .90 or more. If real ink's rule from half its windows reads over .01 less than from all, the measure isn't full and the word says so.
WORD 2 (helps): BLIND if real ink beside the net doesn't gain .008 with its range by windows above 0. HELPS if calculated ink beside the net beats the net alone (97.5 % ranges), the net with every nought (both noises) and the net with the loudest tenth, all ranges above 0. HARMS if both ranges against the net alone lie below 0.
The same two words without the kinds whose numbers were set on letters of that very scroll (0139: smooth, light; Paris 4: thick): only if they hold there too it may be called 'on a stranger'."""
import sys,json,os,glob,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge2 as J2; from scipy.linalg import cho_factor,cho_solve; from scipy.stats import t as Td
H=J2.H; C_=f'{H}/big/CARD'; L,K=30.,.5; INK=('film','smooth','light','thick'); PR=('film','smooth','light','thick','blur','flat','inkcol','str'); OWN={'0139':('smooth','light'),'P4':('thick',)}; auc=J2.auc; ways=lambda s:range(s) if s<=4 else (0,s//4,s//2,3*s//4); mid=lambda a:a-np.median(a,0)
def load(sc,tag):
    qn=lambda f:int(f.split('_')[-1][:-4]); O=lambda l:[np.load(f) for f in sorted(glob.glob(f'{C_}/OUT{l}{tag}_[0-9]*.npz'),key=qn)]; cat=lambda o,k,d:np.concatenate([q[k] for q in o]).astype(d); D=dict(sc=sc,turn=0.,lot=None); at=lambda o:np.concatenate([q['i'] for q in o]) if o and 'i' in o[0].files else np.arange(sum(len(q['logit']) for q in o)); got={}
    if sc=='0139': R,G,kind,grp,name,cel,wind=J2.load(tag); got['']=at(O(''))
    else:
        z=np.load(f'{C_}/IN4.npz'); o=O('4'); R,G=cat(o,'rows',np.float32),cat(o,'logit',float); ix=got['4']=at(o); n=len(R); kind,grp,name,cel=(z[k][ix] for k in ('kind','grp','name','cells')); nb=[int(l.split('bare places')[1].split()[0]) for l in open(f'{H}/logs/lists_e9.log') if 'bare places' in l]; ofp=np.repeat(np.arange(len(nb)),nb); wind=np.array([g//1000 if k in ('real','turn') else ofp[g] for k,g in zip(kind,grp)]); at4={int(q):k for k,q in enumerate(ix)}; pr=[(at4[int(ix[k])-1],k) for k in np.flatnonzero(kind=='turn') if int(ix[k])-1 in at4]; assert all(kind[p]=='real' and (cel[p]==cel[q]).all() and grp[p]==grp[q] for p,q in pr),'pairs'; a=lambda k:sum(auc(G[i][cel[i]==1],G[i][cel[i]==2]) for i in [p[k=='turn'] for p in pr])/max(1,sum((cel[i]==1).sum() for i in [p[k=='turn'] for p in pr])); D['turn']=a('turn')-a('real'); e=np.array([[auc(G[i][cel[i]==1],G[i][cel[i]==2]) for i in p]+[(cel[p[0]]==1).sum()] for p in pr],float); jb=np.random.default_rng(0).integers(0,len(e),(4000,len(e))); D['turn_lo']=float(np.percentile((e[jb,1]-e[jb,0]).sum(1)/e[jb,2].sum(1),2.5)); D['order']=(a('real'),a('turn')); kind=np.where(kind=='turn','other',kind); name=np.where(name=='thin','film',name)
    z=np.load(f'{C_}/IN5.npz'); o=O('5')
    if o:
        R5,G5=cat(o,'rows',np.float32),cat(o,'logit',float); ix=got['5']=at(o); zk={k:z[k][ix] for k in ('kind','grp','name','cells','sc')}; s=zk['sc']==sc; wm={int(g):w for g,w,k in zip(grp,wind,kind) if k=='made'}; q=[zk[k][s] for k in ('kind','grp','name','cells')]; R,G=np.concatenate([R,R5[s]]),np.concatenate([G,G5[s]]); kind,grp,name,cel=(np.concatenate([a,b]) for a,b in zip((kind,grp,name,cel),q)); wind=np.concatenate([wind,[wm[int(g)] for g in q[1]]])
    import need9; whole=all(l in got and np.isin(i,got[l]).all() for l,i in need9.need(sc).items())
    o=O('7') if sc=='0139' else []
    if o: z=np.load(f'{C_}/IN7.npz'); r=cat(o,'rows',np.float32); n=len(r); D['lot']=dict(R=r,G=cat(o,'logit',float),cel=z['cells'][:n],win=z['win'][:n],wind=z['wind'][:n])
    D.update(R=R,G=G,kind=kind,grp=grp,name=name,cel=cel,wind=np.asarray(wind),whole=bool(whole)); return D
class Count:
    """AUC sums a window, their ranges by windows and by windings"""
    def __init__(s,Y,w,wi,seed=0,n=4000):
        s.Y=Y; ix={u:np.flatnonzero(w==u) for u in np.unique(w)}; s.ix=[k for k in ix.values() if (Y[k]==1).any() and (Y[k]==2).sum()>=3]; s.win=np.array([w[k[0]] for k in s.ix]); s.wd=np.array([wi[k[0]] for k in s.ix]); s.den=np.array([(Y[k]==1).sum() for k in s.ix],float); r=np.random.default_rng(seed); s.JW=r.integers(0,len(s.ix),(n,len(s.ix))); s.u=np.unique(s.wd); s.of=np.array([(s.wd==x) for x in s.u],float); s.k=len(s.u); s.JG=r.integers(0,s.k,(n,s.k)); s.dc=s.of@s.den
    def __call__(s,x): return np.array([auc(x[k][s.Y[k]==1],x[k][s.Y[k]==2]) for k in s.ix])
    def val(s,q): return q.sum()/s.den.sum()
    def draws(s,q): return q[s.JW].sum(1)/s.den[s.JW].sum(1),(s.of@q)[s.JG].sum(1)/s.dc[s.JG].sum(1)
    def rng(s,f,p=2.5):
        """f: list of count vectors -> number, on (vectors' values); ranges by windows and by windings"""
        q,g=f; v=g(*[s.val(a) for a in q]); D=[s.draws(a) for a in q]; a=g(*[d[0] for d in D]); b=g(*[d[1] for d in D]); e=Td.ppf(1-p/100,s.k-1)*np.std(b)*np.sqrt(s.k/(s.k-1)); return float(v),(float(np.percentile(a,p)),float(np.percentile(a,100-p))),(float(v-e),float(v+e))
    def diff(s,a,b,p=2.5): return s.rng(((a,b),lambda x,y:x-y),p)
fm=lambda r:f'{r[0]:+.4f} [{r[1][0]:+.3f}, {r[1][1]:+.3f}] [{r[2][0]:+.3f}, {r[2][1]:+.3f}]'; up=lambda r:r[1][0]>0 and r[2][0]>0; dn=lambda r:r[1][1]<0 and r[2][1]<0
def count(D,out=print,lots=20,full=True):
    t0=time.time(); sc=D['sc']; R,G,kind,grp,name,cel,wind=(D[k] for k in ('R','G','kind','grp','name','cel','wind')); re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; bc={(kind[i],grp[i]):i for i in np.flatnonzero(name=='barecol')}; XA=np.concatenate([mid(R[i]) for i in re]); gA=np.concatenate([mid(G[i]) for i in re]); Y=np.concatenate([cel[i] for i in re]); w=np.repeat(grp[re],36); wi=np.repeat(wind[re],36); it=list(tw.values()); TB=np.concatenate([mid(R[i]) for i in it]); tb=np.repeat(wind[it],36); sd=np.concatenate([XA,TB]).std(0)+1e-6; XA=(XA/sd).astype(np.float32); TB=(TB/sd).astype(np.float32); p=XA.shape[1]; I=np.eye(p,dtype=np.float32); ARM={}
    for nm in dict.fromkeys(name[(kind!='real')&(kind!='other')&~np.isin(name,('twin','mbare','skintwin','barecol','skin'))]):
        E=[(i,(bc if nm=='inkcol' else tw).get((kind[i],grp[i])),cel[i]==1) for i in np.flatnonzero(name==nm)]; E=[e for e in E if e[1] is not None and e[2].any()]; ARM[nm]=dict(d=np.concatenate([(R[i][o]-R[t][o])/sd for i,t,o in E]),q=np.concatenate([(R[i][o]-np.median(R[t],0))/sd for i,t,o in E]),w=np.concatenate([[wind[i]]*o.sum() for i,t,o in E]),pl=np.concatenate([[int(grp[i])]*o.sum() for i,t,o in E]),g=float(np.concatenate([G[i][o]-G[t][o] for i,t,o in E]).mean()),n=len(E))
    lot=D['lot']; lot=lot and dict(X=(np.concatenate([mid(a) for a in lot['R']])/sd).astype(np.float32),g=np.concatenate([mid(a) for a in lot['G']]),Y=lot['cel'].ravel(),w=np.repeat(lot['win'],36),wi=np.repeat(lot['wind'],36)); WI=np.unique(wi); size_={x:(wi==x).sum() for x in WI}; GR=[[] for _ in range(6 if sc=='0139' else len(WI))]; [GR[int(np.argmin([sum(size_[q] for q in g_) for g_ in GR]))].append(x) for x in sorted(size_,key=lambda x:-size_[x])]; more=[x for x in np.unique(lot['wi']) if x not in size_] if lot else []; GR=GR+([more] if more else [])
    NOU=[n for n in (('rough',),('roll',),('rough','roll'),('seam',)) if all(k in ARM for k in n)]; nst=lambda nms:sum(ARM[k]['n'] for k in nms); MIX={'CALCULATED INK':INK,'without kinds set on this scroll':tuple(k for k in INK if k not in OWN[sc])} if all(k in ARM for k in INK) else {}; st={(m,n):max(1,int(round(nst(nms)/nst(n)))) for m,nms in MIX.items() for n in NOU}
    if not MIX and full and 'mr8' in ARM: MIX={'old mixture str+mr7+mr8+nf':('str','mr7','mr8','nf')}; st={(m,n):max(1,int(round(nst(nms)/nst(n)))) for m,nms in MIX.items() for n in NOU}
    S={}; SL={}; rl=np.random.default_rng(1); YX=[]
    for _ in range(lots):
        y=Y.copy()
        for u in np.unique(w): q=np.flatnonzero((w==u)&(Y>0)); y[q]=rl.permutation(Y[q])
        YX.append(y)
    hw=np.isin(w,np.unique(w)[::2]); S['g']=np.zeros(len(gA)); SL['g']=np.zeros(len(lot['g'])) if lot else None
    for f in GR:
        te=np.isin(wi,f); o=~te; tl=np.isin(lot['wi'],f) if lot else None; T_=TB[~np.isin(tb,f)]; BA=np.concatenate([XA[o],T_]); BA=BA-BA.mean(0); sg=gA[o].std(); S['g'][te]=gA[te]/sg
        if lot: SL['g'][tl]=lot['g'][tl]/sg
        def put(lab,v):
            z=float((BA@v).std()); S.setdefault(lab,np.zeros(len(gA)))[te]=XA[te]@v/z
            if lot: SL.setdefault(lab,np.zeros(len(lot['g'])))[tl]=lot['X'][tl]@v/z
        mk={}
        def mark(nm,s,k):
            if (nm,s,k) not in mk:
                a=ARM[nm]; q=~np.isin(a['w'],f)&(a['pl']%s==k); mk[nm,s,k]=None if len(np.unique(a['pl'][q]))<2 else (lambda d,x:(d,(x-x.mean(0)).T@(x-x.mean(0))/len(x)))(a['d'][q].mean(0),a['q'][q])
            return mk[nm,s,k]
        for N,B in (('A',BA),('T',T_-T_.mean(0))):
            S0=(B.T@B/len(B)).astype(np.float32); F0=cho_factor(S0+np.float32(L)*I,check_finite=False); sol=lambda m,S1:cho_solve(cho_factor(np.float32(.5)*(S0+S1.astype(np.float32))+np.float32(L)*I,overwrite_a=True,check_finite=False),m,check_finite=False)
            def made(nms,s=1,k=0):
                M=[mark(n,s,k) for n in nms]; M=[m for m in M if m is not None]; return sol(np.mean([a/np.sqrt(a@cho_solve(F0,a)) for a,_ in M],0),np.mean([b for _,b in M],0))
            for m,nms in MIX.items(): put((m,1,0,N),made(nms)); [put((m,s,k,N),made(nms,s,k)) for s in sorted({st[m,n] for n in NOU}) if s>1 for k in ways(s)]
            for n in NOU: put(('+'.join(n),1,0,N),made(n))
            if N=='A':
                spread=lambda a:(a-a.mean(0)).T@(a-a.mean(0))/len(a)
                for lab,y,h_ in [('REAL INK',Y,o),('real ink, every 2nd window',Y,o&hw)]+[(f'x{i}',y,o) for i,y in enumerate(YX)]: q=XA[h_&(y==1)]; put((lab,1,0,N),sol(q.mean(0)-XA[h_&(y==2)].mean(0),spread(q)))
                q=gA[o]; hi=XA[o][q>=np.quantile(q,.9)]; put(('LOUDEST TENTH',1,0,N),sol(hi.mean(0)-XA[o][q<=np.quantile(q,.5)].mean(0),spread(hi)))
                if full: [put((nm,1,0,N),made((nm,))) for nm in ARM if (nm,) not in NOU and (nm in PR or 'film' not in ARM)]
    c=Count(Y,w,wi); own=c(S['g']); cache={}
    def cn(key,bes,c_=c,S_=S):
        """count of a rule alone (bes 0) or beside the net (1); thinned mixtures: mean over all ways"""
        q=(key,bes,id(c_))
        if q not in cache: m,s,N=key; cache[q]=np.mean([c_((S_['g'] if bes else 0)+(K if bes else 1)*S_[m,s,k,N]) for k in ways(s)],0)
        return cache[q]
    one=lambda m,b=0,N='A',s=1,**k:cn((m,s,N),b,**k); q=c.rng(((own,),lambda a:a)); out(f'PHerc {sc}: real crops on {len(c.ix)} windows, {c.k} windings or surfaces, {int(c.den.sum())} inked cells. THE NET ALONE {q[0]:.4f} [{q[1][0]:.3f}, {q[1][1]:.3f}] [{q[2][0]:.3f}, {q[2][1]:.3f}]'+(f'; layer order as stored {D["order"][0]:.3f}, turned {D["order"][1]:.3f} (lower end of the difference {D["turn_lo"]:+.3f})' if 'order' in D else '')+f'  ({time.time()-t0:.0f}s)\n{"rule taught by":46s}strokes | alone | beside the net [by windows] [by windings]'); P={}
    for (m,s,k,N) in [q for q in S if q not in ('g',) and q[1]==1 and q[3]=='A' and not q[0].startswith('x')]: d=c.diff(one(m,1),own); P[m]=(c.val(one(m)),d); n=nst(MIX[m]) if m in MIX else nst(m.split('+')) if all(k_ in ARM for k_ in m.split('+')) else ''; out(f'{m:46s}{n!s:>7} | {P[m][0]:.4f} | {fm(d)}'+(f'  the net itself moves by {ARM[m]["g"]/gA.std():+.2f}' if m in ARM else ''))
    if lots: x=[c.val(one(f'x{i}')) for i in range(lots)]; b=[c.val(one(f'x{i}',1))-c.val(own) for i in range(lots)]; out(f'labels exchanged, {lots} lots: alone mean {np.mean(x):.3f}, {min(x):.3f} to {max(x):.3f}; beside the net mean {np.mean(b):+.3f}')
    re_,lo_='REAL INK','LOUDEST TENTH'; full_=c.val(one(re_))-c.val(one('real ink, every 2nd window')); rg=c.diff(one(re_,1),own); W={}; no='the lists are not whole' if not D['whole'] else 'Paris 4 reads better with the layers turned over' if D['turn']>.02 and D.get('turn_lo',1)>0 else 'real ink\'s own rule reads under .70' if c.val(one(re_))<.70 else ''
    if 'blur' in ARM and full: d=c.diff(one('film'),one('blur')); out(f'film less blur (no scan\'s response), alone: {fm(d)}: the scan\'s response '+('MATTERS' if up(d) else 'NOT SHOWN TO MATTER'))
    if 'flat' in ARM and full: out(f'smooth less flat (the same smoothing without matter), alone: {fm(c.diff(one("smooth"),one("flat")))}')
    def words(m,nms,c,own,p2,no,rg,**kw):
        one_=lambda m_,b=0,N='A',s=1:one(m_,b,N,s,**kw); A,Z=one_(m),one_(m,1); sh=c.rng(((A,one_(re_)),lambda a,b:(a-.5)/(b-.5))); n1={(n,N):c.diff(one_(m,0,N,st[m,n]),one_('+'.join(n),0,N)) for n in NOU for N in 'AT'}; n2={(n,N):c.diff(one_(m,1,N,st[m,n]),one_('+'.join(n),1,N)) for n in NOU for N in 'AT'}; l1,l2=c.diff(A,one_(lo_)),c.diff(Z,one_(lo_,1)); g2=c.diff(Z,own,p2); g1=c.diff(A,own); out(f'\n--- {m} = {" + ".join(nms)}\nshare of what real ink brings, alone {fm(sh)}'+('' if full_<=.01 else f'  (kind: real ink is not full, half its windows read {full_:.3f} less)')+f'\nalone, less the net alone {fm(g1)}; less the loudest tenth {fm(l1)}\nbeside the net, less the net alone {fm(g2)} ({100-2*p2:g} %); less the net with the loudest tenth {fm(l2)}')
        for n in NOU: out(f'less {"+".join(n):11s} of equal number ({nst(n)} strokes, every {st[m,n]}. place): alone {fm(n1[n,"A"])}, noise of twins only {fm(n1[n,"T"])} | beside {fm(n2[n,"A"])}, twins {fm(n2[n,"T"])}')
        b1,b2=all(up(v) for v in n1.values()),all(up(v) for v in n2.values())
        w1='NO WORD: '+no if no else 'NO WORD: no nought was read' if not NOU else 'FAIL, share under .90'+('' if b1 else ', and not shown to be the ink') if sh[0]<.9 else 'share reached, but NOT SHOWN TO BE THE INK' if not b1 else 'READS, BUT THE NET TEACHES ITSELF AS MUCH without any ink' if not up(l1) else 'PASS AGAINST TOO SMALL A MEASURE (real ink is not full, more letters would read better)' if full_>.01 else 'PASS'+(' FIRMLY' if min(sh[1][0],sh[2][0])>=.9 else ', NOT FIRM')
        w2='NO WORD: '+no if no else 'BLIND: real ink itself is not seen to help (.008)' if not (rg[0]>=.008 and rg[1][0]>0) else ('HARMS' if dn(g2) else 'NOT SHOWN') if not up(g2) else 'helps, but NOT SHOWN TO BE THE INK' if not b2 else 'helps, BUT THE NET CAN TEACH ITSELF AS MUCH without any ink' if not up(l2) else 'HELPS'
        out(f'WORD 1 (reads), {m}: {w1}\nWORD 2 (helps), {m}: {w2}'); return dict(w1=w1,w2=w2,share=sh,gain=g2,less=l2,alone=c.val(A))
    for m,nms in MIX.items(): W[m]=words(m,nms,c,own,1.25,no,rg)
    if MIX:
        m=next(iter(MIX)); s_=.5*(S[m,1,0,'A']+S[lo_,1,0,'A']); d=c(S['g']+K*s_); out(f'\nPRINT, calculated ink and loudest tenth together, half each, beside the net: {fm(c.diff(d,own))}; less the loudest tenth alone {fm(c.diff(d,one(lo_,1)))}')
    if lot and MIX:
        c7=Count(lot['Y'],lot['w'],lot['wi']); kw=dict(c_=c7,S_=SL); o7=c7(SL['g']); q=c7.rng(((o7,),lambda a:a)); out(f'\n{D.get("lotname","CROPS BY LOT on open windows (the rehearsal for the sealed ones)")}: {len(c7.ix)} windows, {c7.k} windings, {int(c7.den.sum())} inked cells. THE NET ALONE {q[0]:.4f} [{q[1][0]:.3f}, {q[1][1]:.3f}] [{q[2][0]:.3f}, {q[2][1]:.3f}]')
        for m in [*MIX,re_,lo_]+['+'.join(n) for n in NOU]: out(f'{m:46s} alone {c7.val(one(m,**kw)):.4f} | beside the net {fm(c7.diff(one(m,1,**kw),o7))}')
        W['lot']={m:words(m,nms,c7,o7,2.5,'' if c7.val(one(re_,**kw))>=.70 else 'real ink\'s own rule reads under .70',c7.diff(one(re_,1,**kw),o7),**kw) for m,nms in MIX.items()}; W['c7'],W['o7'],W['z7']=c7,o7,{m:one(m,1,**kw) for m in [*MIX,lo_,re_]}
    out(f'({time.time()-t0:.0f}s)'); return W
if __name__=='__main__':
    sc,tag=sys.argv[1],sys.argv[2]; tag='' if tag=='soft' else tag; W=count(load(sc,tag)); [W.pop(k,None) for k in ('c7','o7','z7')]; json.dump(W,open(f'{H}/out/JUDGE5_{sc}{tag}.json','w'),default=float)
