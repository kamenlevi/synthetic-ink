"""look22.py : the checker's cheap first look at the test page's fault: this morning's answers (SKIN11) at the places whose outline lay on real ink with .8 or more of its inner px; no new cut, no word. Beside it the places where it lay beside the ink."""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,skin22 as S,choose10 as C0,form4 as A
H=S.H; z=np.load(f'{H}/big/SKIN11_AT.npz'); k,Ms=z['k'],z['m']; g=A.lo(np.load(f'{H}/big/SKIN11_ANE.npz')['p']); Q=S.places(); pl=k[k[:,1]==0,2]; import skin11 as O_
on=np.array([(lambda a,t:(a&t&A.BOX).sum()/(a&A.BOX).sum())(Ms[n],S.outline(Q[i])[8:168,8:168]) for n,i in zip(k[k[:,1]==0,0],pl)]); good=on>=.8; S.say(f'outline on ink, inner square: mean {on.mean():.2f}; {good.sum()} places of {len(on)} at .8 or more: {pl[good].tolist()}')
for less in (False,True):
    a=np.array([C0.seen(g[x],Ms[k[x,0]],less) for x in range(len(k))]); v=lambda n:a[k[:,1]==n]; no=(v(1)+v(2))/2; y=v(0)-no; S.say('INSIDE LESS OUTSIDE' if less else 'INSIDE THE OUTLINE')
    for nm,j in (('on the ink',good),('beside it',~good),('all, as told this morning',np.ones(len(on),bool))):
        s=lambda x:x[j].sum()/y[j].sum(); S.say(f'  {nm:26s} {j.sum():2d} places: real strokes {v(0)[j].mean():+.2f}, gap {y[j].mean():+.2f}; left with ink\'s relief {s((v(3)+v(4))/2-no):+.2f}, with its density {s((v(5)+v(6))/2-no):+.2f}, even face and density {s(v(9)-no):+.2f}, loose cleared {s(v(15)-no):+.2f}; on bare papyrus: ink\'s whole skin {s((v(22)-v(20)+v(23)-v(21))/2):+.2f}')
