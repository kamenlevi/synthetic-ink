"""profiles by distance to the edge, letter - near and far - near, layers 8-12 (and 4-7, 13-16), from lab fine's ruler files M1 (random 240 letters a side)"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob, warnings; warnings.simplefilter('ignore')
np.set_printoptions(linewidth=200,precision=3,suppress=True); print('bins',[-99,-6,-4,-2,0,2,4,7,11,16,24])
for s in 'AB':
    p=[np.load(f) for f in sorted(glob.glob(f'{HERE}/out/M1_{s}_*.npz'))]; Z={k:np.concatenate([q[k] for q in p]) for k in ('sdmean','sdfine','sdmid')}
    for a,b in ((8,13),(4,8),(13,17)):
        for nm,f in (('bright',lambda a_:Z['sdmean'][:,a_,:,a:b].mean(-1)),('fine',lambda a_:.5*np.log(Z['sdfine'][:,a_,:,a:b].mean(-1))),('mid',lambda a_:.5*np.log(Z['sdmid'][:,a_,:,a:b].mean(-1)))):
            d=f(0)-f(1); e=f(4)-f(1); print(s,a,b,nm,'real',np.nanmean(d,0),'| se',np.nanstd(d,0)/len(d)**.5,'| paint',np.nanmean(e,0))
