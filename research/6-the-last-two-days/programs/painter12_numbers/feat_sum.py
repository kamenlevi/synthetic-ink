"""feat_sum.py : the judge. (1) which numbers tell real ink from the bare papyrus beside it, which of them the paint has too; (2) a straight-line rule learned on real crops of half the windings, asked on the other half and on the paint. No net"""
import numpy as np
from scipy.stats import rankdata
O='TMP'; Z={k:np.load(O+f'feat_{k}.npz') for k in ('real','spread','one','none')}; nm=Z['real']['names'].astype(str); D={k:(z['I'].astype(np.float32),z['B'].astype(np.float32),z['win'].astype(str)) for k,z in Z.items()}
def aucs(I,B):
    """per crop and feature: P(ink px above bare px)"""
    n,p,f=I.shape; X=np.concatenate([I,B],1); r=np.argsort(np.argsort(X,1),1)+1.; return (r[:,:p].sum(1)-p*(p+1)/2)/p/B.shape[1]
A={k:aucs(I,B) for k,(I,B,_) in D.items()}; m={k:a.mean(0) for k,a in A.items()}; se={k:a.std(0)/np.sqrt(len(a)) for k,a in A.items()}
z=(m['real']-.5)/se['real']; o=np.argsort(-np.abs(m['real']-.5)); print('the 22 strongest single numbers, real ink (mean over crops), beside spread, dial 1, no ink')
for i in o[:22]: print(f'{nm[i]:14s} real {m["real"][i]:.3f} ({z[i]:+.1f})  spread {m["spread"][i]:.3f}  dial1 {m["one"][i]:.3f}  none {m["none"][i]:.3f}')
grp=dict(grey=[i for i,n in enumerate(nm) if n.startswith('grey1.2')],coarse=[i for i,n in enumerate(nm) if n.startswith(('grey4','grey10'))],bands=[i for i,n in enumerate(nm) if n.startswith('band')],like=[i for i,n in enumerate(nm) if n.startswith('like')],skew=[i for i,n in enumerate(nm) if n.startswith('skew')],relief=[i for i,n in enumerate(nm) if n.startswith(('relief','bump','slope'))],step=[i for i,n in enumerate(nm) if n.startswith('step')])
print('\nby group: mean |AUC - .5| over what the crops scatter by chance alone (1 = nothing but chance; own-place signs count too)')
for g,i in grp.items(): print(f'{g:7s}',' '.join(f'{k} {np.mean((A[k][:,i]-.5)**2)/np.mean((A["none"][:,i]-.5)**2):.2f}' for k in ('real','spread','one')))
I,B,w=D['real']; wd=np.array(['|'.join(q.split('|')[:2]) for q in w]); U=np.unique(wd); r=np.random.default_rng(1); r.shuffle(U); fold={u:k%5 for k,u in enumerate(U)}; fo=np.array([fold[q] for q in wd]); print('\nwindings',len(U))
def fit(I,B,idx,lam):
    a=I[:,:,idx].reshape(-1,len(idx)); b=B[:,:,idx].reshape(-1,len(idx)); X=np.concatenate([a,b]); s=X.std(0)+1e-6; X=X/s; y=np.r_[np.ones(len(a)),-np.ones(len(b))]; C=X.T@X/len(X)+lam*np.eye(len(idx)); return np.linalg.solve(C,X.T@y/len(X))/s
def pooled(x,y): q=rankdata(np.r_[x,y]); return (q[:len(x)].sum()-len(x)*(len(x)+1)/2)/len(x)/len(y)
def test(idx,lam=.03):
    sc={k:[] for k in D}; W=[]
    for k in range(5):
        c=fit(I[fo!=k],B[fo!=k],idx,lam); W.append(c); sc['real'].append((I[fo==k][:,:,idx]@c,B[fo==k][:,:,idx]@c))
    c=fit(I,B,idx,lam); o={'real':np.mean([pooled(a.ravel(),b.ravel()) for a,b in sc['real']])}
    for k in ('spread','one','none'): o[k]=pooled((D[k][0][:,:,idx]@c).ravel(),(D[k][1][:,:,idx]@c).ravel())
    return o
print('a straight-line rule, learned on real ink, windings apart: real | spread | dial 1 | none')
acc=[]
for g,i in grp.items(): v=test(np.array(i)); print(f'{g:7s} alone  {v["real"]:.3f} | {v["spread"]:.3f} | {v["one"]:.3f} | {v["none"]:.3f}')
for name,gs in (('fine statistics the painter knows (grey, bands under 16, like)',('grey','bands','like')),('all of it',tuple(grp))): v=test(np.concatenate([grp[g] for g in gs])); print(f'{name}: {v["real"]:.3f} | {v["spread"]:.3f} | {v["one"]:.3f} | {v["none"]:.3f}')
