"""bench.py NAME [variant ..]: LOOK (test B: 42 numbers, ink less bare, real against calculated) and TEACH (test D on the open half: reader taught by calculated ink only against reader taught by real ink; judged on real ink of windings neither saw)."""
import sys,os,glob,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,pub; from scipy import ndimage as ndi
NM=[f'{k}[{g}]' for k in ('grey','w3','w6','w12','w24','like6','like12') for g in ('0-2','3-5','6-8','9-11','12-13','14-16')]; KIND=('grey','w3','w6','w12','w24','like6','like12')
def smooth(B,ok):
    w=ndi.uniform_filter(ok.astype(np.float32),3,mode='constant')+1e-6; return np.stack([ndi.uniform_filter(B[...,i]*ok,3,mode='constant')/w for i in range(B.shape[-1])],-1)
def level(X,ok,sd=None): Z=X-X[ok].mean(0); return Z if sd is None else np.clip(Z/sd,-3,3)
def load(name,W,var):
    D=[]
    for i,r in enumerate(W):
        f=f'{P.H}/big/L_{name}/{i}.npz'
        if not os.path.exists(f): continue
        z=np.load(f); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
        if ok.sum()<200: continue
        Y,M={},{}
        for q in var:
            if 'Y_'+q in z.files: Y[q],M[q]=z['Y_'+q],z['M_'+q]
            elif os.path.exists(f'{P.H}/big/V_{q}/{i}.npz'): u=np.load(f'{P.H}/big/V_{q}/{i}.npz'); Y[q],M[q]=u['Y'],u['M']
        D.append(dict(i=i,seg=r[0],ok=ok,X=z['X'],I=z['I'],J=z['J'],full=z['full'],near=z['near'],Y=Y,M=M))
    return D
def auc_w(s,a,b):          # share of bare cells of the same window below each inked cell
    q=np.sort(s[b]); return (np.searchsorted(q,s[a],'left')+np.searchsorted(q,s[a],'right'))/2/len(q)
def wind(seg): return int(pub.segs()[seg].split('-')[1].split('_')[0][1:]) if '-w' in pub.segs()[seg] else 99
def fit(p,q,lam=.05): C=(np.cov(p.T)+np.cov(q.T))/2; K=len(C); return np.linalg.solve(C+lam*np.trace(C)/K*np.eye(K),p.mean(0)-q.mean(0))
def boot(num,den,n=4000,seed=1): r=np.random.default_rng(seed); k=len(num); j=r.integers(0,k,(n,k)); v=num[j].sum(1)/den[j].sum(1); return num.sum()/den.sum(),np.percentile(v,2.5),np.percentile(v,97.5),v
if __name__=='__main__':
    name=sys.argv[1]; var=sys.argv[2:] or ['std']; W=json.load(open(f'{P.H}/out/OPEN_WINDOWS.json')); D=load(name,W,var); bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9]) if q in d['M'] and (d['full']>.9).any() else np.zeros_like(d['ok']))
    sd=np.sqrt(np.mean([level(d['X'],d['ok'])[bare(d)].var(0) for d in D if bare(d).sum()>100],0)); [d.update(Z=smooth(level(d['X'],d['ok'],sd),d['ok']),Q={q:smooth(level(d['Y'][q],d['ok'],sd),d['ok']) for q in d['Y']}) for d in D]; g=np.array([(wind(d['seg'])-23)//4 for d in D]); print(len(D),'windows; inked cells real',sum(real(d).sum() for d in D),'calculated',{q:int(sum(made(d,q).sum() for d in D)) for q in var},'bare',sum(bare(d).sum() for d in D))
    # LOOK: real = inked less bare of the same window; calculated = same cells after less before, and painted less bare of the window
    L=lambda A,B:np.array([a.mean(0)-b.mean(0) for a,b in zip(A,B)]); R=[(d['Z'][real(d)],d['Z'][bare(d)]) for d in D if real(d).sum()>8 and bare(d).sum()>50]; lr=L(*zip(*R)); wr=np.array([len(a) for a,_ in R])**.5; mr=np.average(lr,axis=0,weights=wr); er=np.sqrt(np.average((lr-mr)**2,axis=0,weights=wr)/len(R)); cs=lambda u,v:float(u@v/np.sqrt((u@u)*(v@v)))
    print('LOOK, in spreads of a bare cell; layers 0-2 3-5 6-8 9-11 12-13 14-16'); show=lambda nm,m,e=None:[print(f'  {nm:12s} {k:7s}',' '.join(f'{v:+.2f}' for v in m[6*i:6*i+6]),('  error '+' '.join(f'{v:.2f}' for v in e[6*i:6*i+6])) if e is not None else '') for i,k in enumerate(KIND)]; show('REAL',mr,er); LK={}
    for q in var:
        K=[(d['Q'][q][made(d,q)],d['Z'][made(d,q)]) for d in D if q in d['Q'] and made(d,q).sum()>8]; lm=L(*zip(*K)); m=np.average(lm,axis=0,weights=[len(a)**.5 for a,_ in K]); LK[q]=m; show('CALC '+q,m); print(f'     likeness of the two looks {cs(m,mr):+.3f}, size {np.linalg.norm(m)/np.linalg.norm(mr):.2f}, misfit in errors of the real one {np.sqrt(np.mean(((m-mr)/er)**2)):.2f}; without grey: likeness {cs(m[6:],mr[6:]):+.3f}')
    # TEACH
    S={k:(np.zeros(len(D)),np.zeros(len(D))) for k in ['real']+list(var)+['P_'+q for q in var]+['shuffled']}; rng=np.random.default_rng(3)
    for h in np.unique(g):
        tr=[d for d,k in zip(D,g) if abs(k-h)>0]; te=[i for i,k in enumerate(g) if k==h]; ws={}; Bq=np.concatenate([d['Z'][bare(d)][::3] for d in tr]); ws['real']=fit(np.concatenate([d['Z'][real(d)] for d in tr]),Bq)
        for q in var: tq=[d for d in tr if q in d['Q'] and made(d,q).any()]; ws[q]=fit(np.concatenate([d['Q'][q][made(d,q)] for d in tq]),np.concatenate([d['Q'][q][bare(d)&~d['near']] for d in tq]+[d['Z'][bare(d)][::5] for d in tr if q not in d['Q'] or not made(d,q).any()]))
        Cb=np.cov(Bq.T); Cb=Cb+.05*np.trace(Cb)/len(Cb)*np.eye(len(Cb))
        for q in var:          # pairs: the stroke and its bare twin on the same spot
            tq=[d for d in tr if q in d['Q'] and made(d,q).any()]; ws['P_'+q]=np.linalg.solve(Cb,np.concatenate([d['Q'][q][made(d,q)]-d['Z'][made(d,q)] for d in tq]).mean(0))
        a=np.concatenate([np.concatenate([d['Q'][var[0]][made(d,var[0])] for d in tr if var[0] in d['Q']]),Bq]); pm=rng.permutation(len(a)); k=len(a)-len(Bq); ws['shuffled']=fit(a[pm[:k]],a[pm[k:]])
        for i in te:
            a,b=real(D[i]),bare(D[i])
            if a.sum()<4 or b.sum()<50: continue
            for q,w in ws.items(): S[q][0][i]=auc_w(D[i]['Z']@w,a,b).sum(); S[q][1][i]=a.sum()
    print('TEACH (judged on real ink of other windings, whole windows drawn again)'); use=S['real'][1]>0; base=None
    for q in S:
        m,lo,hi,v=boot(S[q][0][use],S[q][1][use]); base=(m,v) if q=='real' else base; r=(v-.5)/(base[1]-.5); print(f'  taught by {q:10s} ink above bare {m:.4f} [{lo:.4f}, {hi:.4f}]   share of what real ink brings above .50: {(m-.5)/(base[0]-.5):+.3f} [{np.percentile(r,2.5):+.3f}, {np.percentile(r,97.5):+.3f}]')
    np.savez(f'{P.H}/out/LOOK_{name}.npz',real=mr,err=er,sd=sd,**{'calc_'+q:v for q,v in LK.items()})
