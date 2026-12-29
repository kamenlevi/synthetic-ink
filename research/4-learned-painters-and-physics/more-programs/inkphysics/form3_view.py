"""form3_view.py: four places where the real pattern alone does nearly everything; the stack read one px under the smooth face; real stroke in its place, bare place, and what was laid on it"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F
from PIL import Image,ImageDraw
z=np.load(F.FI_); A=np.load(F.FO)['a']; V=z['v']; M=z['m']; arms=F.ARMS; show=['D','T','RF','RS','SI','BF']; pl=[0,3,11,16]; S=3; c=np.s_[24:136,24:136]; W=112*S; out=Image.new('L',(len(show)*(W+8),len(pl)*(W+26)),255); dr=ImageDraw.Draw(out)
for r,j in enumerate(pl):
    fT=F.flat(V[j,1])[0]
    for q,a in enumerate(show):
        k=arms.index(a); f=F.flat(V[j,0])[0] if a=='D' else fT; g=np.mean([F.cubic(V[j,k].astype('f4'),(f-u)[None])[0] for u in (0.,1.,2.)],0); lo,hi=np.percentile(g[c],(2,98)); im=np.clip((g[c]-lo)/(hi-lo)*255,0,255).astype(np.uint8); im=np.kron(im,np.ones((S,S),np.uint8)); e=(M[j]&~F.er(M[j],1))[c]; e=np.kron(e,np.ones((S,S),bool)); im[e]=np.where((np.indices(e.shape).sum(0)//3)%2==0,255,0)[e]; x,y=q*(W+8),r*(W+26)+18; out.paste(Image.fromarray(im),(x,y)); mm=F.er(M[j])[32:128,32:128]; dr.text((x+3,y-14),f'place {j}  {a}  net {A[j,k][mm].mean():+.2f}',fill=0)
out.save('LABS/inkphysics/out/form3_view.png'); print(out.size)
