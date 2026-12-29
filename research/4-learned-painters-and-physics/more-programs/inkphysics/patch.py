"""patch.py: one spot of a sheet of PHerc 0139 from all three scans, same place, with the packs' label. Open half only unless told otherwise.
grid: px centre i of the 9.362 canvas (t2) <-> mesh; i_C = ((i_F+.5)*p + 10*q)/9.362 - 10.5, p = px of the fine stack, q = voxel the mesh of that scan counts in (LABEL_OFFSETS.md; measured again here by the match itself)."""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import pub,numpy as np
H=pub.H; A='DISK/Prizes/atra9'; VC=9.362; PX={'F2':(2.399,2.399,54.0),'F1':(2.258,1.129,57.5)}   # px, mesh voxel, middle layer
def c2f(i,k): p,q,_=PX[k]; return ((i+10.5)*VC-10*q)/p-.5
def f2c(i,k): p,q,_=PX[k]; return ((i+.5)*p+10*q)/VC-10.5
_F={}
def flat(seg,k):
    if (seg,k) not in _F: _F[seg,k]=pub.Flat(seg,k)
    return _F[seg,k]
def label(pack,i,name='b0'): return np.load(f'{A}/y139{pack}/{name}.npy',mmap_mode='r')[i]
def get(seg,Y,X,y,x,n=128,m=24,kinds=('F2','F1'),tag=None):
    """patch of n px at (Y+y, X+x) of the t2 canvas with margin m; fine stacks cover the same margin"""
    f=f'{H}/big/P_{seg}_{Y+y}_{X+x}_{n}.npz'
    if os.path.exists(f): z=np.load(f); return {k:z[k] for k in z.files}
    a,b=Y+y-m,X+x-m; N=n+2*m; out=dict(C=flat(seg,'C').get(a,a+N,b,b+N),at=np.array([a,b,N,m]))
    for k in kinds:
        y0,x0=int(np.floor(c2f(a-.5,k)))-2,int(np.floor(c2f(b-.5,k)))-2; y1,x1=int(np.ceil(c2f(a+N-.5,k)))+3,int(np.ceil(c2f(b+N-.5,k)))+3
        out[k]=flat(seg,k).get(y0,y1,x0,x1); out[k+'at']=np.array([y0,x0])
    np.savez(f+'.part.npz',**out); os.replace(f+'.part.npz',f); return out
