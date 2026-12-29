"""standin.py: a stand-in for lab ownink's maker while mine is tested. NOT ink. A crude change of the greys, for the form alone; bad='...' plants a fault"""
import os, numpy as np; from scipy import ndimage as nd
BAD=os.environ.get('BAD','')
def lay(V, o, strength, kind, rng, twin=False, bank='teach', roll='0139'):
    W=V.astype(np.float32); m=nd.binary_erosion(o,iterations=2); f=nd.gaussian_filter(o.astype(np.float32),2); f[nd.distance_transform_edt(~o)>12]=0
    if BAD=='reach': f=np.ones_like(f)
    W[7:11]+=f*(4 if twin else 4+20*strength); W=np.where(V==0,0,np.clip(np.rint(W),1,255)).astype(np.uint8)
    if BAD=='empty': return V.copy(), m, {}
    if BAD=='out': m=nd.binary_dilation(o,iterations=3)
    return W, m, dict(stand_in=True)
