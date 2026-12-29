"""friend22.py : the 'real ink' column of friend13.py once more, THE OUTLINE MENDED (25 Dec), on every stroke of the test page whose patch lies in the cache; no net, no claim. For each stroke: ink px (label 1, 2 px in from the edge) against bare papyrus of the same patch (label 0, 6 px off the ink), the seven numbers of friend13.numbers (averages over .1 mm); beside them the net's loud spots on bare papyrus as measured at noon (hosts 10, 19, 4; their places were right). Also by windings. -> out/FRIEND22.json"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import os,json,numpy as np,friend13 as B,skin22 as S,form3 as F,patch as P,mach as M; from scipy import ndimage as ndi
H=F.H; R={}; old=json.load(open(f'{H}/out/FRIEND13.json'))
def label(l): w=S.W22[l[5],int(l[6])]; y,x=int(l[1])+int(l[3])-int(w[3]),int(l[2])+int(l[4])-int(w[4]); L=np.pad(np.asarray(P.label(l[5],l[6])),80,constant_values=255); return L[56+y:56+y+176,56+x:56+x+176]
for i,l in enumerate(S.places()):
    if i in S.OUT or not os.path.exists(M.pf(l)): continue
    p=S.Patch(l); lab=label(l); m1=lab==1; assert (m1==S.outline(l)).all()
    if p.r<.8: continue
    a=p.mask(F.er(m1)); b=p.mask((lab==0)&~ndi.binary_dilation(m1,iterations=6)); n,good=B.numbers(p); c=B.cmp(n,a,b,good)
    if c: R[i]=dict(c,winding=F.WD[l[0]]); B.say(f'place {i} winding {F.WD[l[0]]}: skin {c["skin"][0]:+.1f}, body {c["body"][0]:+.1f}, relief {c["relief"][0]:+.1f}')
json.dump(R,open(f'{H}/out/FRIEND22.json','w')); w=np.array([v['winding'] for v in R.values()]); u=np.unique(w); r=np.random.default_rng(1); B.say(f'real ink against bare papyrus of the same patch, {len(R)} patches, {len(u)} windings; ranges: windings drawn again')
for k in B.NAMES:
    d=np.array([v[k][0] for v in R.values()]); q=np.percentile([d[np.concatenate([np.flatnonzero(w==a) for a in r.choice(u,len(u))])].mean() for _ in range(2000)],(2.5,97.5)); B.say(f'  {k:9s} ink {d.mean():+7.2f} [{q[0]:+.2f}, {q[1]:+.2f}], over 0 in {(d>0).sum()} of {len(d)}   | noon, outline beside the ink {np.mean([v[k][0] for v in old["ink"].values() if v]):+.2f} | the net\'s loud spots on bare papyrus '+' '.join(f'{old["loud"][j][k][0]:+.2f}' for j in ('10','19','4') if old['loud'].get(j)))
