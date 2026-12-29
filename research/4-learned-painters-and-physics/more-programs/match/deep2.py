"""both halves together, per fold too. -> out/WF_<side>.json: detail's edge curve per side and fold, from fine log ratio by depth (layers 8-12), made monotone (isotonic), normalised to its deepest value; outside: 0 from 4 px"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; from read_clear import Boot; from scipy.optimize import isotonic_regression
C=[-30,-23,-18,-14,-10.5,-7.5,-5,-3,-1]
for s in 'AB':
    S=Side(s); o=np.zeros((S.n,3,12,2)); o[0::2]=np.load(f'{HERE}/out/DEEP_{s}_0.npy'); o[1::2]=np.load(f'{HERE}/out/DEEP_{s}_1.npy'); d=(o[:,0]-o[:,1:3].mean(1))[:,:9]; R={}
    for f,sel in (('0',~S.fit),('1',S.fit),('all',np.ones(S.n,bool))):
        B=Boot(S.place[sel]); q=[B(d[sel,j,0]) for j in range(9)]; b=[B(d[sel,j,1]) for j in range(9)]; m=np.array([v[0] for v in q]); w=np.array([(3.92/(v[2]-v[1]))**2 for v in q]); m=np.maximum(isotonic_regression(m,weights=w,increasing=False).x,.01); g=np.exp(m)-1; g=g/g[0]; R[f]=dict(px=C+[2,4],w=[round(float(v),3) for v in g]+[round(float(g[-1])/2,3),0.])
        print(s,f,'fine',' '.join('%+.3f'%v[0] for v in q),'| curve',R[f]['w'],'| bright',' '.join('%+.1f'%v[0] for v in b))
    json.dump(R,open(f'{HERE}/out/WF_{s}.json','w'))
