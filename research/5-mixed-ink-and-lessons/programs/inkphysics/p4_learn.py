"""p4_learn.py: PHerc Paris 4 is a DEVELOPMENT scroll from 17:02 on (its labels were counted once). What does real ink do there, against what I made? Real ink's mark in the 42 numbers (inked less bare cells of the same tile), my film's (m15, m7), 'rough'; what is left; and which mixture of the marks at hand would teach. -> big/P4S/QUICK.npz for quick tests of new recipes"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,p4s_maps as PM,strange as ST; import lab4; H=PM.H; f=f'{H}/big/P4S/QUICK.npz'
if not os.path.exists(f):
    assert os.path.exists(f'{H}/out/P4_WORD.txt'),'only after the filed count'; JU=np.load(f'{H}/big/P4S/JUDGE.npz'); A=[];B=[];wa=[];wb=[];k=0; r=np.random.default_rng(0)
    for s in PM.SEGS:
        X,n=PM.surface(s); I,S=lab4.labels(s,*n.shape); sd=np.load(f'{H}/big/P4S/G_0.npz')['sd']
        for q,ok in PM.tiles(X,n):
            c=ok&JU[s][q]; a,b=c&(I[q]>.6)&(S[q]>.9),c&(S[q]>.9)&(I[q]<.02)
            if a.sum()<4 or b.sum()<50: continue
            Z=BE.smooth(BE.level(X[q],ok,sd),ok); x,y=Z[a],Z[b]; A.append(x[r.permutation(len(x))[:150]]); B.append(y[r.permutation(len(y))[:300]]); wa+=[k]*len(A[-1]); wb+=[k]*len(B[-1]); k+=1
        del X
    np.savez(f,A=np.concatenate(A).astype(np.float32),B=np.concatenate(B).astype(np.float32),wa=wa,wb=wb,sd=sd)
s=dict(np.load(f)); U=np.unique(s['wa']); ia=[np.flatnonzero(s['wa']==u) for u in U]; ib=[np.flatnonzero(s['wb']==u) for u in U]; G=np.load(f'{H}/big/P4S/G_0.npz')['G']; m=np.average([s['A'][a].mean(0)-s['B'][b].mean(0) for a,b in zip(ia,ib)],axis=0,weights=[len(a) for a in ia]); judge=lambda v:sum(((lambda a,b:(np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/2/len(b))(s['A'][a]@(G@v),np.sort(s['B'][b]@(G@v)))).sum() for a,b in zip(ia,ib))/len(s['wa']); real=judge(m); sh=lambda v:(judge(v)-.5)/(real-.5); fm=lambda m:' | '.join(' '.join(f'{x:+.2f}' for x in m[6*i:6*i+6]) for i in range(7))
if __name__=='__main__':
    print(f'{len(U)} tiles; own real ink teaches {real:.4f}\nlayers 0-2 3-5 6-8 9-11 12-13 14-16 in: grey | w3 | w6 | w12 | w24 | like6 | like12'); print('REAL INK     ',fm(m)); V={}
    for nm,t,ky in (('m15','ARMS','m15'),('m7','R7',None),('rough','ARMS','rough')):
        d=[]
        for j in range(64):
            a,b=np.load(f'{H}/big/D2/R7_P4_{j}.npz'),np.load(f'{H}/big/D2/{t}_P4_{j}.npz'); ok=PM.er(a['n']); c=ok&(a['full']>.9); c[:4]=c[-4:]=False; c[:,:4]=c[:,-4:]=False
            if c.any(): d.append((BE.smooth(BE.level(b['Y_'+ky] if ky else b['Y'],ok,s['sd']),ok)-BE.smooth(BE.level(a['X'],ok,s['sd']),ok))[c])
        V[nm]=np.concatenate(d).mean(0); print(f'{nm:13s}',fm(V[nm]),f' teaches {sh(V[nm]):.2f}')
    for nm in ('m15','rough'): d=V[nm]; a=float(d@G@m/(d@G@d)); print(f'left after {nm} x {a:.2f}',fm(m-a*d))
    print('mixtures, share of real:',{f'm7 x{a} + rough x{b}':round(sh(a*V['m7']+b*V['rough']),2) for a in (0,.25,.5,1) for b in (1,2) }); np.savez(f'{H}/out/P4_MARKS.npz',real=m,**V)
