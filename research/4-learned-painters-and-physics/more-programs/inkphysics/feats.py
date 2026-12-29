"""feats.py: LAYOUT's 42 plain numbers a cell of 16 px (feat4.py run unchanged, chan.py's grouping), for one window of 17 layers; and labels a cell."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); sys.path.insert(1,'LABS/layout'); sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import feat4 as F4,chan
NM=[f'{k}[{g}]' for k in ('grey','w3','w6','w12','w24','like6','like12') for g in ('0-2','3-5','6-8','9-11','12-13','14-16')]
def raw(V):
    """V uint8 [17, n, n] -> [n/16, n/16, 42], valid share"""
    P=np.pad(V.astype(np.float32),((0,0),(32,32),(32,32)),mode='reflect'); o,n=F4.feats(P); A,_=chan.grouped(chan.full(o.astype(np.float32))); return A[...,:42],n
def cells(b): h=b.shape[0]//16; q=lambda m:m.reshape(h,16,h,16).mean((1,3)); return q(b==1),q(b==0)          # share of ink, share of bare
