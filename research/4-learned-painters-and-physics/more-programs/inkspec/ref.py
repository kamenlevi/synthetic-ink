"""writes REF.json: moved real ink's own values (own minus near) on the TUNE half"""
import numpy as np, json; M='LABS/inkspec'; z=[np.load(f'{M}/out/STATS_0_{p}.npz') for p in range(6)]; r=np.concatenate([q['r'] for q in z]); c=[str(x) for x in z[0]['cols']]; j=[str(x) for x in z[0]['arms']].index('own'); v=r[:,j]
D=dict(what='moved real ink minus its untouched host, Paris 4 side B, TUNE half',letters=len(v),mean=dict(zip(c,map(float,v.mean(0)))),spread=dict(zip(c,map(float,v.std(0,ddof=1)+1e-3))))
import paintcheck; use=[c.index(p) for _,_,P in paintcheck.LINES for p in P]; z_=np.abs((v-v.mean(0))/(v.std(0,ddof=1)+1e-3))[:,use].max(1); D['far']=float(np.quantile(z_,.95)); D['far_share']=.05
S='LABS/seen/out/R1_%d_%d.npz'; P={}; Y=[]
for e in (511,512,513):
    p=[np.load(S%(e,k)) for k in range(3)]; q=np.concatenate([x['r'] for x in p]); n=[str(x) for x in p[0]['names']]; b=np.sort(q[:,[n.index(a) for a in ('near','far1','far2')]].ravel()); P[e]=[float(x) for x in np.quantile(b,np.linspace(0,1,2001))]; k=lambda a:(lambda s:(np.searchsorted(b,s,'left')+np.searchsorted(b,s,'right')).mean(-1)/2/len(b))(q[:,n.index(a)]); Y.append(k('own')-k('own_t'))
D['pool']=P; D['yardstick']=float(np.mean(Y)); json.dump(D,open(f'{M}/REF.json','w')); print('yardstick',D['yardstick'],'letters',D['letters'])
