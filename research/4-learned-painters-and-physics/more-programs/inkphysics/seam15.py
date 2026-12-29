"""seam15.py: A SEAM JUDGE FOR A SCROLL WITHOUT LETTERS: the ink side taught by REAL ink of ANOTHER scroll, the seam side by seams on the judged scroll's own papyrus. Epoch 9's stored numbers (both scrolls strangers to it). Judged: real ink of the scroll against its seams, whole strokes; the scroll's own letters are used only to count. Also with made ink on the ink side, with both, and with the other scroll's seams. .50 = guessing; 95 % by strokes."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J,glob; from scipy.linalg import cho_factor,cho_solve
f4=np.float32; r=np.random.default_rng(0); mid=J.mid; ST={'all':np.arange(1360),'640':np.arange(640),'384':np.arange(640,1024),'fine':np.arange(1024,1360)}
def auc(a,b): b=np.sort(b); return float(((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/2/len(b)).mean())
def rng(a,b): B=[auc(a[r.integers(0,len(a),len(a))],b[r.integers(0,len(b),len(b))]) for _ in range(1000)]; return f'{auc(a,b):.2f} [{np.percentile(B,2.5):.2f}, {np.percentile(B,97.5):.2f}]'
Q={}
for sc in ('0139','P4'):
    D=J.load(sc,'e9'); R,kind,name,cel,wind=(D[k] for k in ('R','kind','name','cel','wind')); seam=[(R[i],cel[i],wind[i]) for i in np.flatnonzero(name=='seam')]; real=[(R[i],cel[i],wind[i]) for i in np.flatnonzero(kind=='real')]; z=np.load(f'{J.C_}/IN10.npz'); O=[np.load(f) for f in sorted(glob.glob(f'{J.C_}/OUT10e9_[0-9]*.npz'),key=lambda f:int(f.split('_')[-1][:-4]))]; ix=np.concatenate([o['i'] for o in O]); q=np.concatenate([o['rows'] for o in O])
    if sc=='P4': seam=[(q[k].astype(f4),z['cells'][i],z['wind'][i]) for k,i in enumerate(ix) if z['kind'][i]=='seam']
    lots=[(q[k].astype(f4),z['cells'][i],z['wind'][i]) for k,i in enumerate(ix) if z['kind'][i]=='lot'+sc and (z['cells'][i]==1).sum()>=3]; made=[(R[i],cel[i],wind[i]) for i in np.flatnonzero(np.isin(name,('film','smooth')))]; tw=np.concatenate([mid(R[i]) for i in np.flatnonzero(np.isin(name,('twin','mbare')))]); Q[sc]=dict(seam=seam,real=real,lots=lots,made=made,tw=tw)
for sc,ot in (('0139','P4'),('P4','0139')):
    sd=Q[sc]['tw'].std(0)+1e-6; T=(Q[sc]['tw']/sd).astype(f4); T-=T.mean(0)
    def pack(L): L=[(((a-np.median(a,0))/sd).astype(f4),c==1,w) for a,c,w in L if (c==1).sum()>=3]; return np.array([a[o].mean(0) for a,o,_ in L]),np.concatenate([a[o]-a[o].mean(0) for a,o,_ in L]),np.concatenate([[k]*int(o.sum()) for k,(a,o,_) in enumerate(L)]),np.array([w for *_,w in L])
    seam,real,lots,made=(pack(Q[sc][k]) for k in ('seam','real','lots','made')); oreal=pack(Q[ot]['real']+Q[ot]['lots']); oseam=pack(Q[ot]['seam']); print(f'\njudged {sc}: {len(seam[0])} seams, {len(real[0])} picked crops with real ink, {len(lots[0])} by lot; borrowed: real ink of {ot} ({len(oreal[0])} crops)')
    for st,c in ST.items():
        L=f4(30.*len(c)/1360); S0=(T[:,c].T@T[:,c]/len(T)).astype(f4); o=[]
        for lab,ink,sea in (('REAL ink of the other scroll, own seams',[oreal],seam),('made ink on own papyrus, own seams',[made],seam),('both, own seams',[oreal,made],seam),('REAL other, seams of the other too',[oreal],oseam)):
            ss,sr,sl=np.zeros(len(seam[0])),np.zeros(len(real[0])),np.zeros(len(lots[0]))
            for w in np.unique(np.concatenate([seam[3],real[3],lots[3]])):
                tr=lambda x:np.ones(len(x[0]),bool) if x is oreal or x is oseam else x[3]!=w; cv=lambda x:(lambda e:e.T@e/len(e))(x[1][tr(x)[x[2]]][:,c]); mm=lambda x:x[0][tr(x)][:,c].mean(0); bt=lambda x:np.cov(x[0][tr(x)][:,c].T); mi=np.mean([mm(x) for x in ink],0); ms=mm(sea); v=cho_solve(cho_factor((S0+.5*(np.mean([cv(x)+bt(x) for x in ink],0)+cv(sea)+bt(sea))+L*np.eye(len(c))).astype(f4)),(mi-ms).astype(f4))
                for a,x in ((ss,seam),(sr,real),(sl,lots)): k=x[3]==w; a[k]=(x[0][k][:,c]-(mi+ms)/2)@v
            o.append(f'{lab}: picked {rng(sr,ss)}, by lot {rng(sl,ss)}')
        print(f'  {st:5s}',' | '.join(o),flush=True)
