"""dev9.py: DEVELOPMENT on epoch 9's stored numbers (labels opened before; after the test page was counted): why does the calculated rule help on picked crops of 0139 but not on crops by lot? Tried: what 'normal' is (noise A = the picked crops' cells + twins, as filed; L = cells of crops BY LOT of other windings + twins; AL = both), which kinds of ink, the loudest tenth from picks or lots, and both teachers together. Every line: gain beside the net at K = .5, picks 0139 | lots 0139 | picks Paris 4 (noise A there), with 95 % ranges by windows for the lots. No label enters any rule but 'real'."""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J; from scipy.linalg import cho_factor,cho_solve
t0=time.time(); mid=J.mid; f4=np.float32
class S_:
    def __init__(s,sc):
        D=J.load(sc,'e9'); R,G,kind,grp,name,cel,wind=(D[k] for k in ('R','G','kind','grp','name','cel','wind')); re=np.flatnonzero(kind=='real'); tw={(kind[i],grp[i]):i for i in np.flatnonzero(np.isin(name,('twin','mbare')))}; s.sc=sc; it=list(tw.values()); X=np.concatenate([mid(R[i]) for i in re]); T=np.concatenate([mid(R[i]) for i in it]); l=D['lot']; XL=np.concatenate([mid(a) for a in l['R']]) if l else None; sd=np.concatenate([X,T]+([XL] if l else [])).std(0)+1e-6; s.X=(X/sd).astype(f4); s.T=(T/sd).astype(f4); s.g=np.concatenate([mid(G[i]) for i in re]); s.Y=np.concatenate([cel[i] for i in re]); s.w=np.repeat(grp[re],36); s.wi=np.repeat(wind[re],36); s.tb=np.repeat(wind[it],36); s.l=l and dict(X=(XL/sd).astype(f4),g=np.concatenate([mid(a) for a in l['G']]),Y=l['cel'].ravel(),w=np.repeat(l['win'],36),wi=np.repeat(l['wind'],36)); s.A={}
        for nm in dict.fromkeys(name[(kind!='real')&(kind!='other')&~np.isin(name,('twin','mbare'))]):
            E=[(i,tw.get((kind[i],grp[i])),cel[i]==1) for i in np.flatnonzero(name==nm)]; E=[e for e in E if e[1] is not None and e[2].any()]; s.A[nm]=((np.concatenate([(R[i][o]-R[t][o])/sd for i,t,o in E])).astype(f4),np.concatenate([(R[i][o]-np.median(R[t],0))/sd for i,t,o in E]).astype(f4),np.concatenate([[wind[i]]*o.sum() for i,t,o in E]))
        W=np.unique(np.concatenate([s.wi]+([s.l['wi']] if l else []))); n=lambda x:(s.wi==x).sum()+((s.l['wi']==x).sum() if l else 0); s.F=[[] for _ in range(7 if sc=='0139' else 8)]; [s.F[int(np.argmin([sum(n(q) for q in g) for g in s.F]))].append(x) for x in sorted(W,key=lambda x:-n(x))]; s.c=J.Count(s.Y,s.w,s.wi,n=1000); s.cl=J.Count(s.l['Y'],s.l['w'],s.l['wi'],n=1000) if l else None
    def run(s,JOBS,L=30.,keep=False):
        """JOBS: {label: (noise, [(teacher, weight)..])}; teacher: kinds joined by +, 'loudA', 'loudL', 'real'"""
        O={}; OL={}; gz=np.zeros(len(s.g)); gl=np.zeros(len(s.l['g'])) if s.l else None
        for f in s.F:
            te=np.isin(s.wi,f); o=~te; tl=np.isin(s.l['wi'],f) if s.l else None; T=s.T[~np.isin(s.tb,f)]; BA=np.concatenate([s.X[o],T]); BL=np.concatenate([s.l['X'][~tl],T]) if s.l else BA; sg=s.g[o].std(); gz[te]=s.g[te]/sg
            if s.l: gl[tl]=s.l['g'][tl]/s.l['g'][~tl].std()
            C={}; mk={}
            def cov(B): B=B-B.mean(0); return (B.T@B/len(B)).astype(f4)
            def noise(N):
                if N not in C: B={'A':BA,'L':BL,'AL':np.concatenate([BA,s.l['X'][~tl]]) if s.l else BA}[N if s.l else 'A']; S0=cov(B); C[N]=(S0,cho_factor(S0+f4(L)*np.eye(len(S0),dtype=f4)),B)
                return C[N]
            def mark(t,N):
                if t=='real': q=s.X[o&(s.Y==1)]; return [(q.mean(0)-s.X[o&(s.Y==2)].mean(0),cov(q))]
                if t in ('loudA','loudL'): X,g=(s.X[o],s.g[o]) if t=='loudA' or not s.l else (s.l['X'][~tl],s.l['g'][~tl]); q=X[g>=np.quantile(g,.9)]; return [(q.mean(0)-X[g<=np.quantile(g,.5)].mean(0),cov(q))]
                return [(s.A[k][0][~np.isin(s.A[k][2],f)].mean(0),cov(s.A[k][1][~np.isin(s.A[k][2],f)])) for k in t.split('+')]
            for lab,(N,TE) in JOBS.items():
                S0,F0,B=noise(N); a=0; la=0
                for t,wt in TE:
                    if (t,N) not in mk: M=mark(t,N); m=np.mean([m_/np.sqrt(m_@cho_solve(F0,m_)) for m_,_ in M],0); v=cho_solve(cho_factor(f4(.5)*(S0+np.mean([c for _,c in M],0))+f4(L)*np.eye(len(S0),dtype=f4)),m); mk[t,N]=v/(B@v).std()
                    v=mk[t,N]; a=a+wt*(s.X[te]@v); la=la+wt*(s.l['X'][tl]@v) if s.l else 0
                O.setdefault(lab,np.zeros(len(s.g)))[te]=a
                if s.l: OL.setdefault(lab,np.zeros(len(s.l['g'])))[tl]=la
        if keep: return O,OL,gz,gl
        own=s.c(gz); R={}; ol=s.cl(gl) if s.l else None
        for lab in JOBS: R[lab]=(s.c.val(s.c(O[lab])),s.c.diff(s.c(gz+.5*O[lab]),own))+((s.cl.val(s.cl(OL[lab])),s.cl.diff(s.cl(gl+.5*OL[lab]),ol)) if s.l else ())
        return s.c.val(own),s.cl.val(ol) if s.l else None,R
if __name__=='__main__':
    A,P=S_('0139'),S_('P4'); print(f'loaded {time.time()-t0:.0f}s',flush=True); al='film+smooth+light+thick'; JB={}
    for N in ('A','L','AL'):
        for lab,TE in (('real',[('real',1)]),('all four inks',[(al,1)]),('film+smooth',[('film+smooth',1)]),('smooth',[('smooth',1)]),('film',[('film',1)]),('seam',[('seam',1)]),('roll',[('roll',1)]),('loudest, picks',[('loudA',1)]),('loudest, lots',[('loudL',1)]),('four inks + loudest lots',[(al,.5),('loudL',.5)]),('film+smooth + loudest lots',[('film+smooth',.5),('loudL',.5)]),('seam + loudest lots',[('seam',.5),('loudL',.5)])): JB[f'{N:2s} {lab}']=(N,TE)
    own,ol,R=A.run(JB); _,_,Q=P.run({k:v for k,v in JB.items() if v[0]=='A' and 'seam' not in k}); po=P.run({'x':('A',[('film',1)])})[0]; print(f'the net alone: picks 0139 {own:.4f}, lots 0139 {ol:.4f}, picks Paris 4 {po:.4f}\nnoise, teacher                     | picks 0139: alone, beside | lots 0139: alone, beside [by windows] [windings] | Paris 4: alone, beside')
    for k in JB: a=R[k]; b=Q.get(k); r=a[3]; print(f'{k:34s} | {a[0]:.3f} {a[1][0]:+.4f} | {a[2]:.3f} {r[0]:+.4f} [{r[1][0]:+.3f}, {r[1][1]:+.3f}] [{r[2][0]:+.3f}, {r[2][1]:+.3f}] | '+(f'{b[0]:.3f} {b[1][0]:+.4f}' if b else ''))
    print(f'{time.time()-t0:.0f}s')
