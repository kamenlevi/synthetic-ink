"""lab ink139 read449.py: the reading of the test page from out/F449_*.npz. Filed estimator (depth/analyze.py Pool): place means weighted with root n, 4000 redraws of places, seed 59, 95 %."""
import json,glob,csv,sys,numpy as np; LB='LABS/'; O=f'{LB}/ink139/out'; f=sorted(glob.glob(f'{O}/F449_[0-9]*.npz')); Z=[np.load(x) for x in f]; g=lambda k: np.concatenate([z[k] for z in Z]); q,arm,bd,L,F,e4,hc,hf=[g(k) for k in ('q','arm','body','L','F','e4','hc','hf')]
T=np.load(f'{LB}/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True); place=T['place'].astype(str); scr=T['scroll'].astype(str); same=sum(z['same'] for z in Z); why={}
for z in Z:
    for k,v in json.loads(str(z['why'])).items(): why[k]=why.get(k,0)+len(v)
print('parts',len(f),'rows',len(q),"| bare spots TR2's own",same.tolist(),'\nleft out / trimmed:',why); N=len(place); used=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); OO=(-1,0,1,2); U=sorted(set(place[used])); rng=np.random.default_rng(59); Cd=np.stack([np.bincount(rng.integers(0,len(U),len(U)),minlength=len(U)) for _ in range(4000)]); gi=np.searchsorted(U,place); gi=np.where(used,gi,0)
def pool(M):
    """M (N, k) by letter, nan allowed -> value, draws"""
    M=np.asarray(M,float); M=M[:,None] if M.ndim==1 else M; ok=used&np.isfinite(M).any(1); n=np.bincount(gi[ok],minlength=len(U)).astype(float); PM=np.full((len(U),M.shape[1]),np.nan)
    for i in np.flatnonzero(n): 
        m=M[ok&(gi==i)]; c=np.isfinite(m).sum(0); PM[i]=np.where(c>0,np.nansum(m,0)/np.maximum(c,1),np.nan)
    fi=np.isfinite(PM); P0=np.where(fi,PM,0); w=np.sqrt(n)[:,None]*fi; v=(w*P0).sum(0)/w.sum(0); Wd=Cd@w; return v,(Cd@(w*P0))/np.where(Wd>0,Wd,np.nan)
iv=lambda v,d: f'{v:+.3f} [{np.nanpercentile(d,2.5):+.3f}, {np.nanpercentile(d,97.5):+.3f}]'
def mat(a,b,way,X=None):
    """(N, 17+) aligned rows o -3..+6 of letter minus divisor"""
    X=L if X is None else X; M=np.full((N,10),np.nan)
    for i in np.flatnonzero((arm==a)&(bd==b)):
        s,d=dict(FILED=(e4[i],1),CORRECTED=(hc[i],1),E4_FAR=(e4[i],4),PICK3=(hf[i],1))[way]
        if not np.isfinite(s): continue
        z=int(np.rint(s))+np.arange(-3,7); k=(z>=0)&(z<17); M[q[i],k]=X[i,0,z[k]]-X[i,d,z[k]]
    return M
def fix(a,b,X=None,d=1):
    X=L if X is None else X; M=np.full((N,17),np.nan); i=np.flatnonzero((arm==a)&(bd==b)); M[q[i]]=X[i,0]-X[i,d]; return M
A=('LIE','MOVED','WRONG'); WY=('FILED','CORRECTED','E4_FAR','PICK3'); R={(a,b,w): mat(a,b,w) for a in A for b in ('letter','twin') for w in WY}; o4=slice(2,6)
v,d=pool(R['LIE','letter','FILED'][:,o4]); print('\nCHECK a: LIE FILED all letters',np.round(v,4),'sum',round(v.sum(),4),'n',np.isfinite(R['LIE','letter','FILED'][:,2]).sum())
for b in ('plant','plant_off'): v,d=pool(mat('MOVED',b,'CORRECTED')-R['MOVED','twin','CORRECTED']); print('CHECK b:',b,'o -1..+3',np.round(np.expm1(v[2:7])*100,2),'%')
full=lambda M: np.isfinite(M[:,o4]).all(1); Q=np.all([full(R[a,'letter',w]) for a in A for w in ('FILED','CORRECTED')],0); Q2=np.all([full(R[a,'letter',w]) for a in A[:2] for w in ('FILED','CORRECTED')],0)
print('letters measurable: per arm',{(a,w):int(full(R[a,'letter',w]).sum()) for a in A for w in WY},'| Q',Q.sum(),'places',len(set(place[Q])),'0814',int((scr[Q]=='PHerc0814').sum()),'| two arms',Q2.sum())
S={}; print('\nSUM o -1..+2 (log), set Q; by layer; twin')
for w in WY:
    for a in A:
        M=np.where(Q[:,None],R[a,'letter',w],np.nan)[:,o4]; v,d=pool(M); sv,sd=v.sum(),d.sum(1); S[a,w]=(sv,sd,v,d); t=R[a,'twin',w]; t=np.where((full(t)&Q)[:,None],t,np.nan)[:,o4]; tv,td=pool(t); S[a,w,'t']=(tv.sum(),td.sum(1),t)
        print(f'{w:9s} {a:5s} sum {iv(sv,sd)} | '+' '.join(iv(v[j],d[:,j]) for j in range(4))+f' | shares '+' '.join(f'{v[j]/sv:.3f}' for j in range(4))+f' | TWIN {iv(tv.sum(),td.sum(1))} n {int(np.isfinite(t[:,0]).sum())} | letter-twin {iv(sv-tv.sum(),sd-td.sum(1))}')
print('\nPAIRED on Q')
for w in WY: print(f'{w:9s} MOVED-LIE {iv(S["MOVED",w][0]-S["LIE",w][0],S["MOVED",w][1]-S["LIE",w][1])} | LIE-WRONG {iv(S["LIE",w][0]-S["WRONG",w][0],S["LIE",w][1]-S["WRONG",w][1])} | factor MOVED/LIE {S["MOVED",w][0]/S["LIE",w][0]:.2f} [{np.percentile(S["MOVED",w][1]/S["LIE",w][1],2.5):.2f}, {np.percentile(S["MOVED",w][1]/S["LIE",w][1],97.5):.2f}]')
for a in A: print(f'{a:5s} CORRECTED-FILED letters {iv(S[a,"CORRECTED"][0]-S[a,"FILED"][0],S[a,"CORRECTED"][1]-S[a,"FILED"][1])} | twin {iv(S[a,"CORRECTED","t"][0]-S[a,"FILED","t"][0],S[a,"CORRECTED","t"][1]-S[a,"FILED","t"][1])}')
v,d=S['MOVED','CORRECTED'][2:4]; print('MOVED CORRECTED peak against layer -1:',' '.join(iv(v[j]-v[0],d[:,j]-d[:,0]) for j in (1,2,3)),'| shares',' '.join(f'{v[j]/v.sum():.3f} [{np.percentile(d[:,j]/d.sum(1),2.5):.2f}, {np.percentile(d[:,j]/d.sum(1),97.5):.2f}]' for j in range(4)))
print('\nFIXED LAYERS (pack 0..16 = layers 6..22), letter - N1 [twin - N1], set Q, x1000')
for a in A:
    v,d=pool(np.where(Q[:,None],fix(a,'letter'),np.nan)); tv,td=pool(np.where(Q[:,None],fix(a,'twin'),np.nan)); print(a,' '.join(f'{1000*x:+.0f}' for x in v),'| half widths',' '.join(f'{500*(np.percentile(d[:,j],97.5)-np.percentile(d[:,j],2.5)):.0f}' for j in range(17)),'| twin',' '.join(f'{1000*x:+.0f}' for x in tv))
print('\nFINE detail (half log power), mean of o -1..+2')
for w in ('FILED','CORRECTED','E4_FAR'):
    for a in A:
        m=lambda b: np.where(Q[:,None],mat(a,b,w,F),np.nan)[:,o4].mean(1); v,d=pool(m('letter')); tv,td=pool(m('twin')); S[a,w,'f']=(v[0],d[:,0]); br=S[a,w][0]/4; print(f'{w:9s} {a:5s} {iv(v[0],d[:,0])} twin {iv(tv[0],td[:,0])} | brightness alone would give {br:+.3f}')
v,d=pool(np.where(Q[:,None],fix('MOVED','letter',F),np.nan)); tv,td=pool(np.where(Q[:,None],fix('MOVED','twin',F),np.nan)); print('MOVED by fixed layer x1000',' '.join(f'{1000*x:+.0f}' for x in v),'| half widths',' '.join(f'{500*(np.percentile(d[:,j],97.5)-np.percentile(d[:,j],2.5)):.0f}' for j in range(17)),'| twin',' '.join(f'{1000*x:+.0f}' for x in tv))
print('\nSTANDS OUT (mean of the four layers, letter by letter)')
for w in ('FILED','CORRECTED'):
    for a in A: m=np.where(Q,R[a,'letter',w][:,o4].mean(1),np.nan); t=S[a,w,'t'][2].mean(1); m,t=m[np.isfinite(m)],t[np.isfinite(t)]; print(f'{w:9s} {a:5s} mean {m.mean():+.4f} / twin sd {t.std():.4f} = {m.mean()/t.std():.2f} spreads; above 0: {100*(m>0).mean():.0f} % (twin {100*(t>0).mean():.0f} %); median {np.median(m):+.4f}')
json.dump({f'{a} {w}':dict(sum=S[a,w][0],lo=float(np.percentile(S[a,w][1],2.5)),hi=float(np.percentile(S[a,w][1],97.5)),o=S[a,w][2].tolist(),twin=float(S[a,w,'t'][0])) for a in A for w in WY},open(f'{O}/READ_449.json','w'),indent=1)
