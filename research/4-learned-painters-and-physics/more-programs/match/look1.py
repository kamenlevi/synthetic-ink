import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
H='LABS/match/out'
for S in 'AB':
    z=np.load(f'{H}/ST_{S}.npz'); o,s,fit,k=z['o'],z['s'],z['fit'],z['known']; print('SIDE',S,'surface values',np.unique(s,return_counts=True))
    b=o[:,0,0]-o[:,1,0]; f=.5*np.log(o[:,0,1]/o[:,1,1]); m=.5*np.log(o[:,0,2]/o[:,1,2]); b0=o[:,2,0]-o[:,1,0]; f0=.5*np.log(o[:,2,1]/o[:,1,1])
    for nm,v in (('bright',b),('fine',f),('mid',m)):
        print(nm,'all ',v.mean(0)); print(nm,'fit ',v[fit].mean(0)); print(nm,'test',v[~fit].mean(0))
        al=np.full((len(v),27),np.nan)
        for i in range(len(v)): al[i,13-s[i]-3:13-s[i]-3+17]=v[i]
        kk=k; print(nm,'by layer minus surface, -5..+9 (known only)',np.nanmean(al[kk],0)[5:20])
    print('spread letter-near bright',b.std(0)); print('spread far-near          ',b0.std(0)); print('spread fine letter-near  ',f.std(0)); print('spread fine far-near     ',f0.std(0))
    ex=b-b0; q=b[:,8:12].mean(1); r=f[:,8:13].mean(1); print('corr bright vs fine, letter-near',np.corrcoef(q,r)[0,1],' far-near',np.corrcoef(b0[:,8:12].mean(1),f0[:,8:13].mean(1))[0,1])
    print('letter vs near fine correlation across letters', np.corrcoef(.5*np.log(o[:,0,1,8:13].mean(1)), .5*np.log(o[:,1,1,8:13].mean(1)))[0,1])
