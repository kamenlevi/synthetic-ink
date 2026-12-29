"""does the detail grow with the letter's strength? strength = teacher value in the core (tcore) and the letter's own brightness; thirds, layers 8-12; letter - mean of three bare spots. Also: spread between letters, letter - far against far - far."""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob; from read_clear import Boot
for s in 'AB':
    o=np.load(f'{HERE}/out/ST_{s}.npz')['o']; S=Side(s); p=[np.load(f) for f in sorted(glob.glob(f'{FINE}/out/C_{s}_*.npz'))]; ix=np.concatenate([q['idx'] for q in p]); t=np.concatenate([q['tcore'] for q in p])[np.argsort(ix)]
    f=.5*np.log(o[:,:,1,8:13].mean(-1)); b=o[:,:,0,8:13].mean(-1); ef=f[:,0]-f[:,1:].mean(1); eb=b[:,0]-b[:,1:].mean(1); q=np.nanquantile(t,[1/3,2/3])
    for nm,m in (('weak',t<q[0]),('mid',(t>=q[0])&(t<q[1])),('strong',t>=q[1])): B=Boot(S.place[m]); print(s,nm,'teacher',np.nanmean(t[m]).round(0),'bright %+.2f [%+.2f, %+.2f]'%B(eb[m])[:3],'fine %+.3f [%+.3f, %+.3f]'%B(ef[m])[:3])
    a=np.array([(S.sd[i]<=0).sum() for i in range(S.n)]); dp=np.array([-S.sd[i][BOX].min() for i in range(S.n)]); q=np.quantile(dp,[1/3,2/3])
    for nm,m in (('thin',dp<q[0]),('mid',(dp>=q[0])&(dp<q[1])),('thick',dp>=q[1])): B=Boot(S.place[m]); print(s,nm,'depth inside',dp[m].mean().round(1),'bright %+.2f [%+.2f, %+.2f]'%B(eb[m])[:3],'fine %+.3f [%+.3f, %+.3f]'%B(ef[m])[:3])
    sp=lambda v:v.std(); print(s,'spread of fine: letter-far',sp(f[:,0]-f[:,2]).round(3),'near-far',sp(f[:,1]-f[:,2]).round(3),'| bright',sp(b[:,0]-b[:,2]).round(2),sp(b[:,1]-b[:,2]).round(2))
