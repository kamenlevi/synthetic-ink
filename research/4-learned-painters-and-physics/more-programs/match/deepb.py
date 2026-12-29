"""brightness's own edge curve, per side and fold -> out/WB_<side>.json. Letter minus mean of two bare spots by px inside the outline (layers 8-12, same numbers as deep2.py), made monotone, normalised to its deepest value; outside the outline half the edge value at 2 px, 0 from 4 px"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; from read_clear import Boot; from scipy.optimize import isotonic_regression
C=[-30,-23,-18,-14,-10.5,-7.5,-5,-3,-1]
for s in 'AB':
    S=Side(s); o=np.zeros((S.n,3,12,2)); o[0::2]=np.load(f'{HERE}/out/DEEP_{s}_0.npy'); o[1::2]=np.load(f'{HERE}/out/DEEP_{s}_1.npy'); d=(o[:,0]-o[:,1:3].mean(1))[:,:9,1]; R={}
    for f,sel in (('0',~S.fit),('1',S.fit),('all',np.ones(S.n,bool))):
        B=Boot(S.place[sel]); q=[B(d[sel,j]) for j in range(9)]; m=np.array([v[0] for v in q]); w=np.array([(3.92/(v[2]-v[1]))**2 for v in q]); m=np.maximum(isotonic_regression(m,weights=w,increasing=False).x,0); g=m/m[0]; R[f]=dict(px=C+[2,4],w=[round(float(v),3) for v in g]+[round(float(g[-1])/2,3),0.]); print(s,f,'|',' '.join('%+.1f[%+.1f,%+.1f]'%v[:3] for v in q),'| curve',R[f]['w'])
    json.dump(R,open(f'{HERE}/out/WB_{s}.json','w'))
