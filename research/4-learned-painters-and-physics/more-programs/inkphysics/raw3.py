"""raw3.py: the scan's own noise from its raw frames. Consecutive flats and consecutive projections (second difference takes the turning sample out near the axis). -> out/RAWNOISE.npz: power spectrum of the noise in -log(I/I0), a px, along rows and columns."""
import sys; sys.path.insert(0,'code'); import pub,numpy as np
D='PHerc0139/projections/PLACE/{0}/SCROLLS_HEL_4.681um_113keV_1.2m_binmean_2_PHerc_0139_{0}_0001'; W,R,O=2208,1104,40152; r0,nr=452,192
def frames(scan,sub,f,i0,n):
    fr=W*R*2
    def one(i): o=O+i*fr+r0*W*2; return np.frombuffer(pub.web(f'{D.format(scan)}/{sub}/det3_{f:04d}.h5',f'{o}-{o+nr*W*2-1}'),np.uint16).reshape(nr,W).astype(np.float32)
    return np.stack(list(pub.EX.map(one,range(i0,i0+n))))
dark=frames('HA','scan0002',1,0,12).mean(0); fl=frames('HA','scan0003',1,0,40)-dark; pr=frames('HA','scan0004',40,20,40)-dark; I0=fl.mean(0)
print('dark',dark.mean().round(1),'flat',I0.mean().round(0),'flat by column',I0.mean(0)[::184].round(0)); T=(pr/I0).mean((0,1)); print('transmission by column',T[::92].round(3))
def nps(x):          # x: (n, rows, cols) noise pictures of unit weight -> mean 2-D power a px (white noise of variance s2 gives s2 everywhere)
    n,a,b=x.shape; w=np.outer(np.hanning(a+2)[1:-1],np.hanning(b+2)[1:-1]); w/=np.sqrt((w**2).mean()); return (np.abs(np.fft.fft2((x-x.mean((1,2),keepdims=True))*w))**2).mean(0)/(a*b)
q=fl/I0; q=q/q.mean((1,2),keepdims=True); nf=(q[1:-1]-(q[:-2]+q[2:])/2)/1.5**.5; p=np.log(np.maximum(pr/I0,1e-3)); np_=(p[1:-1]-(p[:-2]+p[2:])/2)/1.5**.5; ax=957
print('noise of a flat px (share of I0) by column',nf.std((0,1))[::184].round(5)); print('noise of -log T by column',np_.std((0,1))[::92].round(5))
c=range(192,2016,192); S={}
for nm,x in (('flat',nf),('proj',np_)): S[nm]=np.stack([nps(x[:,:,k:k+192]) for k in c])
f=np.fft.fftfreq(192); r=np.hypot(f[:,None],f[None])
for nm in S: print(nm,'noise power by wave (white = flat line), column block at the axis',[f'{S[nm][3][(r>=a)&(r<a+.05)].mean()/S[nm][3].mean():.2f}' for a in np.arange(0,.5,.05)],'all blocks: mean variance',S[nm].mean((1,2)).round(7))
np.savez('out/RAWNOISE.npz',flat=S['flat'],proj=S['proj'],cols=np.array(list(c)),T=T,I0=I0.mean(0)); print(f'{pub.flush():.2f} GB')
