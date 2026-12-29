"""audit.py BANK.npz OUT.json HALF (P4A or P4B: one half per run): rule 1 (near copies) and rule 2 (look-alike) of PF0_SCRIPT.md fd39ff4d. Labels / outlines only."""
import sys, os, json, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stats; cv2.setNumThreads(1)
B='LABS/'; rng=np.random.default_rng(280)
def canon(K):
    K=np.asarray(K,bool); ys,xs=np.nonzero(K); C=np.zeros((192,192),np.float32); cy,cx=int(round(ys.mean())),int(round(xs.mean())); y,x=ys-cy+96,xs-cx+96; k=(y>=0)&(y<192)&(x>=0)&(x<192); C[y[k],x[k]]=1; return C.reshape(48,4,48,4).mean((1,3)).ravel()          # = variety.canon: clipped beyond 192 px, as there
def dmat(A,R):
    k=(A.max(0)>0)|(R.max(0)>0); A,R=A[:,k],R[:,k]; D=np.empty((len(A),len(R)),np.float32); sR=R.sum(1)
    for i in range(len(A)): m=np.minimum(A[i],R).sum(1); D[i]=1-m/(A[i].sum()+sR-m)
    return D
real=np.load('out/REAL_EVEN.npz'); bank=np.load(sys.argv[1]); st=np.load(f'{B}/diverse_v3/v5/out/DONORS_A.npz'); new=np.load(f'{B}/diverse_v3/v7/out/NEW.npz'); OUT={}
def own(lab,npx): return np.array([stats.centre_piece(k,n) for k,n in zip(lab,npx)])
def classes(area,side): d=json.load(open(f'{B}/diverse_v3/v7/dials/DIALS_{side}_v7new.json'))['dials']['SP']; return np.digitize(np.log(area),d['edges'])-1,np.array(d['share'])
def draw(area,side,n):
    b,sh=classes(area,side); p=np.zeros(len(area))
    for c in range(len(sh)):
        q=b==c
        if q.any(): p[q]=sh[c]/q.sum()
    return rng.choice(len(area),n,replace=False,p=p/p.sum())
RL=real['lab']; RA=real['npx']; RC=np.array([canon(k) for k in RL]); half=real['half']; pl=real['place']; BO=own(bank['lab'],bank['meta'][:,4]); BA=BO.sum((1,2)); stock=st['lab']==1; I=st['I']; _,u=np.unique(I[:,2],return_index=True); u=u[np.isin(I[u,3],json.load(open('STOCK47_INDEX.json')))]; SO=own(stock[u],I[u,9]); SO=SO[[max(np.ptp(np.flatnonzero(k.any(0))),np.ptp(np.flatnonzero(k.any(1))))<138 for k in SO]]; SA=SO.sum((1,2)); DO=np.concatenate([SO,own(new['lab'],new['meta'][:,4])]); DC=np.array([canon(k) for k in DO])
def cw(area,side):          # the filed step the first version left out: real letters reweighted to the painter's size classes
    b,sh=classes(area,side); w=np.zeros(len(area))
    for c in range(len(sh)):
        q=b==c
        if q.any(): w[q]=sh[c]/q.sum()
    return w/w.sum()*len(area)
def wst(T,w): m=(w[:,None]*T).sum(0)/w.sum(); return m,np.sqrt((w[:,None]*(T-m)**2).sum(0)/w.sum())
def rept(D,rng,n=200,k=400):          # near-copy share inside samples of 400: median and 95 % range of 200 samples
    o=[]
    for _ in range(n): i=rng.choice(len(D),k,replace=False); d=D[np.ix_(i,i)].copy(); np.fill_diagonal(d,9); o.append((d.min(1)<.1).mean())
    return np.percentile(o,[50,2.5,97.5]).round(3)
def boot(v1,g1,v2,g2,w2,n=2000):
    U1,i1=np.unique(g1,return_inverse=True); U2,i2=np.unique(g2,return_inverse=True); s1,c1=np.bincount(i1,v1),np.bincount(i1); s2,c2=np.bincount(i2,v2*w2),np.bincount(i2,w2); o=[]
    for _ in range(n): a=rng.integers(0,len(U1),len(U1)); b=rng.integers(0,len(U2),len(U2)); o.append(s1[a].sum()/c1[a].sum()-s2[b].sum()/c2[b].sum())
    return np.percentile(o,[2.5,97.5])
def turned(K): A=cv2.getRotationMatrix2D((80,80),2,1.02); return cv2.warpAffine(K.astype(np.float32),A,(160,160))>=.5
for H,O,side in [x for x in (('P4A','P4B','A'),('P4B','P4A','B')) if x[0]==sys.argv[3]]:
    h,o=half==H,half==O; ref=RC[h]; ctl=np.mean([dmat(canon(turned(k))[None],ref).min()<.10 for k in RL[h]]); g=draw(BA,side,2000); GC=np.array([canon(k) for k in BO[g]]); dg=dmat(GC,ref); dr=dmat(RC[o],ref); ng,nr=dg.min(1),dr.min(1); a,b=(ng<.10).astype(float),(nr<.10).astype(float); wo,wh=cw(RA[o],side),cw(RA[h],side); ci=boot(a,bank['meta'][g,0],b,pl[o],wo); bm=(b*wo).mean()/wo.mean()
    bg,br=BA[g]>=1000,RA[o]>=1000; q=np.percentile(nr[br],1); big=(ng[bg]<q).mean(); word='NO WORD (control)' if ctl<.9 else 'PASS' if ci[1]<=.03 and big<=.02 else 'FAIL'; s=draw(SA,side,min(600,(SA>0).sum()))
    ns=dmat(np.array([canon(k) for k in SO[s]]),ref).min(1); nd=dmat(GC,DC).min(1); nf=dmat(GC,DC[:len(SO)]).min(1); w=rept(dmat(GC,GC),rng); wr=rept(dmat(RC[h],RC[h]),rng)
    print(f'\n== {H} (ref {h.sum()} letters, {len(set(pl[h]))} places; other half {o.sum()}) == {word}'); print(f'control flagged {ctl:.3f}; near-copy share generated {a.mean():.4f}, real other half {bm:.4f}, diff {a.mean()-bm:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]; pieces >= 1000 px closer than real 1st pct ({q:.3f}): {big:.4f} (n {bg.sum()})'); print(f'NN median generated {np.median(ng):.3f}, real {np.median(nr):.3f}, stock donors {np.median(ns):.3f} (near-copy {np.mean(ns<.1):.3f}); generated to all donors: near-copy {np.mean(nd<.1):.3f}, median {np.median(nd):.3f}; to the stock letters of version 2\'s fit alone (n {len(SO)}): near-copy {np.mean(nf<.1):.3f}, median {np.median(nf):.3f}'); print(f'within samples of 400 (median, 95 % range of 200): generated {w}, real {wr}')
    R=stats.table(RL[h],RA[h]); mu,sd=wst(R,wh); PR=pl[h]; UP=np.unique(PR); sets={'generated':stats.table(BO[g],BA[g]),'stock donors':stats.table(SO[s],SA[s]),'other half real':stats.table(RL[o],RA[o])}; WT={'other half real':wo}; print(f'{"gap in real SDs":18s}',*(f'{n:>9s}' for n in stats.NAMES),'  sum d^2'); rec={}
    for n,T in sets.items():
        tw=WT.get(n,np.ones(len(T))); tm,ts=wst(T,tw); d=(tm-mu)/sd; bs=[]
        for _ in range(500): k=np.concatenate([np.flatnonzero(PR==p) for p in rng.choice(UP,len(UP))]); qi=rng.integers(0,len(T),len(T)); bs.append((((wst(T[qi],tw[qi])[0]-wst(R[k],wh[k])[0])/sd)**2).sum())
        lo,hi=np.percentile(bs,[2.5,97.5]); print(f'{n:18s}',*(f'{v:+9.2f}' for v in d),f'  {(d**2).sum():.3f} [{lo:.3f}, {hi:.3f}]'); print(f'{"  spread ratio":18s}',*(f'{v:9.2f}' for v in ts/sd)); rec[n]=dict(gap=d.tolist(),spread=(ts/sd).tolist(),sum=[(d**2).sum(),lo,hi])
    OUT[H]=dict(word=word,control=ctl,gen=a.mean(),real=bm,ci=ci.tolist(),big=big,q=q,like=rec)
json.dump(OUT,open(sys.argv[2],'w'),indent=1,default=float)
