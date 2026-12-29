"""by distance to the edge (all patches): letter - near and letter - mean(far); layers 8-12"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob, warnings; warnings.simplefilter('ignore'); from read_clear import Boot
print('bins -99..-6 -6..-4 -4..-2 -2..0 (0..2: hidden by the teacher fringe) 2..4 4..7 7..11 11..16 16..24')
for s in 'AB':
    p=[np.load(f) for f in sorted(glob.glob(f'{FINE}/out/C_{s}_*.npz'))]; Z={k:np.concatenate([q[k] for q in p]) for k in ('sdmean','sdfine','sdmid','place')}; B=Boot(Z['place'])
    for a,b in ((8,13),(13,17)):
        for nm,f in (('bright',lambda a_:Z['sdmean'][:,a_,:,a:b].mean(-1)),('fine',lambda a_:.5*np.log(Z['sdfine'][:,a_,:,a:b].mean(-1))),('mid',lambda a_:.5*np.log(Z['sdmid'][:,a_,:,a:b].mean(-1)))):
            d=f(0)-(f(1)+f(2)+f(3))/3; print(s,a,nm,' '.join('  --  ' if i==4 else '%+.2f(%.2f)'%(lambda q:(q[0],(q[2]-q[1])/3.92))(B(d[:,i])) for i in range(10)))
