import numpy as np
B=np.load('LABS/match/BANK_0139_32.npz'); print({k:(B[k].shape,B[k].dtype) for k in B.files}); F=np.load('LABS/fine/big/FM_clearS.npz'); M=np.load('big/META.npz')
ST={l.split('\t')[0] for l in open('LABS/checks/work/ext2b/LIST_764.tsv').read().splitlines()[1:] if l}; at=np.flatnonzero((F['scroll'].astype(str)=='PHerc0139')&np.isin(F['win'].astype(str),sorted(ST)))
u=np.unique(B['donor']); print('at',len(at),'donor patches used',len(u),'max',u.max(),'windows',len(set(F['win'][at[u]].astype(str))),'places',len(set(B['place'].astype(str))))
mine=set(M['i'].tolist()); w=F['win'][at[u]].astype(str); print('donor patches that survive the move',sum(int(at[j]) in mine for j in u),'blocks of them',int(np.isin(at[B['donor']],list(mine)).sum()),'of',len(B['donor'])); print('patches of mine outside the donor windows',sum(x not in set(w) for x in M['win'].astype(str)))
