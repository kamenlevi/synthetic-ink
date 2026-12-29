"""d2_free.py SCROLL: DEVELOPMENT. Calculated ink on the better face (D2F_<scroll>.json: its mean mark, no label) + the PLACE that 0139's real ink likes, in the numbers of free.py (is the face free, how thick ...): cells of THIS scroll get weights so that their mean shifts by 0139's numbers; no label of this scroll. Measure as in test D2: linear rule on the 42 numbers, against a rule taught by as many real cells (5,414) of the scroll's OTHER pieces. 95 % by windows."""
import sys,json,os,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,pub,rd; from scipy import ndimage as ndi
H=pub.H; A='DISK/Prizes/atra9'; NM=['has a face','face layer','dip','grey at +3','peak','roughness','thickness','grey outside','grey inside','free share']; SETS={'free (dip, grey outside)':(2,7),'free + thick':(2,7,6),'free + thick + face + rough':(0,2,5,6,7),'all ten':tuple(range(10))}
def weights(g,t,it=80):
    l=np.zeros(len(t)); g=np.clip(g,-4,4); m=g.mean(0)
    for _ in range(it): w=np.exp(g@l-(g@l).max()); w/=w.sum(); q=w@g; C=(g*w[:,None]).T@g-np.outer(q,q); l+=np.linalg.solve(C+1e-2*np.eye(len(t)),t+m-q)*.6
    return w*len(w)
def load(nm):
    """cells of a scroll: 42 numbers (levelled, smoothed), free.py's numbers (the same way), ink, bare, piece"""
    D=[]; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]
    if nm=='0139': L=[(f'y139{r[5]}',r[6],f'{H}/big/L_a/{j}.npz',r[0]) for j,r in enumerate(W)]
    else: L=[(p,i,f'{H}/big/D2/{p}_{i}.npz',r['seg']) for p in {'0841':['new0841a'],'0009B':['new0009b','new0009b2']}[nm] for i,r in enumerate(json.load(open(f'{A}/{p}/names.json')))]
    for p,i,f,sg in L:
        q=f'{H}/big/FREE/{nm}_{p}_{i}.npz'
        if not (os.path.exists(f) and os.path.exists(q)): continue
        z=np.load(f); ok=er(z['n'])
        if ok.sum()<200: continue
        I,J=FE.cells(rd.win(f'{A}/{p}/b0.npy',i)); g=np.load(q)['G'].astype(np.float64); D.append(dict(X=z['X'],ok=ok,a=ok&(I>.6)&(I+J>.9),b=ok&(J>.9)&(I<.02),g=BE.smooth(g-g[ok].mean(0),ok),seg=sg))
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); gs=np.concatenate([d['g'][d['ok']][::3] for d in D]).std(0)+1e-6
    for d in D: d['Z']=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']); d['g']=d['g']/gs; del d['X']
    return D
if __name__=='__main__':
    nm=sys.argv[1]; T=json.load(open(f'{H}/out/FREE_TARGET.json')) if os.path.exists(f'{H}/out/FREE_TARGET.json') else {}
    if '0139' not in T:
        K=[d for d in load('0139') if d['a'].sum()>8 and d['b'].sum()>50]; T['0139']=np.average([d['g'][d['a']].mean(0)-d['g'][d['b']].mean(0) for d in K],axis=0,weights=[d['a'].sum()**.5 for d in K]).tolist(); json.dump(T,open(f'{H}/out/FREE_TARGET.json','w')); del K
    t9=np.array(T['0139']); D=load(nm); U=[d for d in D if d['a'].sum()>8 and d['b'].sum()>50]; own=np.average([d['g'][d['a']].mean(0)-d['g'][d['b']].mean(0) for d in U],axis=0,weights=[d['a'].sum()**.5 for d in U]); print(f'PHerc {nm}: {len(D)} windows. Ink\'s places, spreads: known on 0139 / here (label, for the eye only):',', '.join(f'{n} {x:+.2f}/{y:+.2f}' for n,x,y in zip(NM,t9,own)))
    Z=np.concatenate([d['Z'][d['ok']][::2] for d in D]); g=np.concatenate([d['g'][d['ok']][::2] for d in D]); C=np.cov(Z.T); C=C+.05*np.trace(C)/42*np.eye(42); r=np.random.default_rng(5); O=json.load(open(f'{H}/out/D2F_{nm}.json')); R9=np.load(f'{H}/out/LOOK_a.npz')['real']; V={}
    for k in ('range, old face','range, half-way face','plates, half-way face')+tuple(q for q in O if q.startswith('new')): V['made: '+k]=np.array(O[k][2:]) if k in O else None
    V={k:v for k,v in V.items() if v is not None}; best=V['made: plates, half-way face']; PL={k:(weights(g[:,ix],t9[list(ix)])[:,None]*Z).mean(0)-Z.mean(0) for k,ix in SETS.items()}
    for k,p in PL.items(): V['place: '+k]=p
    G=np.linalg.inv(C); size=lambda v:np.sqrt(v@G@v)
    for k,p in PL.items():
        for a in (.25,.5): V[f'made x{a} + place: {k}']=a*best+p
    V["0139's real look"]=R9; V["0139's look + made x.5"]=R9+.5*best; V["0139's look + made x.5 + place x.5"]=R9+.5*best+.5*PL['free + thick + face + rough']
    seg=np.array([d['seg'] for d in D]); F=np.unique(seg); F=[F[k::5] for k in range(5)] if len(F)>5 else [[s] for s in F]; S={}
    for fo in F:
        te=np.isin(seg,fo); u=[d for d,q in zip(D,te) if not q and d['a'].sum()>8 and d['b'].sum()>50]; q=[];n=0
        for j in r.permutation(len(u)):
            q.append(u[j]); n+=u[j]['a'].sum()
            if n>=5414: break
        m=np.average([d['Z'][d['a']].mean(0)-d['Z'][d['b']].mean(0) for d in q],axis=0,weights=[d['a'].sum()**.5 for d in q]); W=dict(V,real=m)
        for i in np.flatnonzero(te):
            d=D[i]
            if d['a'].sum()<4 or d['b'].sum()<50: continue
            for k,v in W.items(): S.setdefault(k,{})[i]=BE.auc_w(d['Z']@(G@v),d['a'],d['b']).sum()
    ix=sorted(S['real']); den=np.array([D[i]['a'].sum() for i in ix],float); J=[r.integers(0,len(ix),len(ix)) for _ in range(1500)]; val=lambda q,j=slice(None):q[j].sum()/den[j].sum(); Q={k:np.array([v[i] for i in ix]) for k,v in S.items()}; ref=Q['real']; print(f'  real ink of other pieces, as many: {val(ref):.4f}')
    for k,q in Q.items():
        if k!='real': s=[(val(q,j)-.5)/(val(ref,j)-.5) for j in J]; print(f'  {k:58s} {val(q):.4f}  {(val(q)-.5)/(val(ref)-.5):.2f} of real [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}]')
