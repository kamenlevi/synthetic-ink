"""the judge: how strong is 'ordinary ink' (dial 1) by scroll? The painter draws its kinds out of three scrolls; the judge is PHerc 0139 alone. Numbers of the painter's own files, no net"""
import glob, numpy as np
D='DISK/Prizes/PAINTER11/'; ro=np.concatenate([np.load(f)['roll'].astype(str) for f in sorted(glob.glob(D+'stats_[0-9].npz'))]); dp=np.concatenate([np.load(f)['dp'] for f in sorted(glob.glob(D+'stats_[0-9].npz'))]); sdf=np.concatenate([np.load(f)['sdf'] for f in sorted(glob.glob(D+'stats_[0-9].npz'))])
for q in np.unique(ro):
    z=np.load(f'{D}steps_{q}.npz'); k=ro==q; print(q,'crops',k.sum(),'| the painter s middle grey step by depth',z['d'].round(1).tolist()); print('   ink less bare by layer: middle',np.median(dp[k],0).round(1).tolist(),'mean',dp[k].mean(0).round(1).tolist()); print('   fine pattern ink over bare',np.median(sdf[k],0).round(2).tolist())
