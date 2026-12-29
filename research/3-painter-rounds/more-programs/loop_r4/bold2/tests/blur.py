import sys; sys.path[:0]=['LABS/loop_r4/bold2']; import dv, numpy as np, scipy.ndimage as nd
class X: 
    w_fe=staticmethod(lambda K: np.where(K,W,0.))
r=np.random.default_rng(0); B=nd.gaussian_filter(r.normal(0,1,(17,160,160)),(.6,1.7,1.7)); B=128+30*B/B.std(); K=np.zeros((160,160),bool); K[20:140,20:140]=1
for W in (.25,.5,.75,1.):
    a=B+dv.sink(B,K,1.,X,True); b=B+dv.sink(B,K,1.,X,False); c=lambda x:[round(float(np.corrcoef(x[i][K],x[i+1][K])[0,1]),2) for i in (0,1,7,14,15)]
    print('move',W,'bare',c(B),'ink',c(a),'blank',c(b),'sd by layer 0,1,8,16 ink',[round(float(a[i][K].std()),1) for i in (0,1,8,16)],'blank',[round(float(b[i][K].std()),1) for i in (0,1,8,16)])
