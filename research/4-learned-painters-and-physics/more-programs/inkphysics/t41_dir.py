"""Is the skin's pattern still striped along the fibres under ink? Fine scan: direction strength (structure tensor coherence, 0 = none, 1 = pure stripes) of the skin's pattern in windows of 115 um; ink less bare; written and other face; three wave bands."""
import sys,glob; sys.path.insert(0,'code'); import numpy as np; from scipy import ndimage as ndi
F=sorted(glob.glob('TMP')); R={}
for f in F:
    z=np.load(f); V=z['V'].astype(np.float32)/2; ok=np.isfinite(z['top'])&(z['bot']<V.shape[0]-14)&(z['top']>6)&(z['bot']-z['top']>8); lab=z['lab']; y,x=np.indices(ok.shape); n=36; I=ndi.uniform_filter((lab==1)*1.,n); B=ndi.uniform_filter((lab==0)*1.,n); O=ndi.uniform_filter(ok*1.,n)
    for q,(face,sg) in enumerate(((z['bot'],-1),(z['top'],1))):
        g=np.where(ok,face,0); w=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3)
        def sl(um): o=0; [o:=o+(lambda zz,i:V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))(np.clip(g+sg*u/2.399,0,len(V)-1.001),np.clip(g+sg*u/2.399,0,len(V)-1.001).astype(int)) for u in um]; return o/len(um)
        for dn,um in (('skin',(3,5.5,8)),('below',(16,19,22))):
            a=sl(um)
            for bn,s1,s2 in (('19-38',.9,1.8),('38-77',1.8,3.6),('77-154',3.6,7.2)):
                p=w(a,s1)-w(a,s2); gx,gy=np.gradient(p,axis=1),np.gradient(p,axis=0); u=lambda v:ndi.uniform_filter(np.where(ok,v,0),n); J=(u(gx*gx),u(gy*gy),u(gx*gy)); c=np.sqrt((J[0]-J[1])**2+4*J[2]**2)/(J[0]+J[1]+1e-6); s=(slice(18,-18,12),)*2; i,b,o=(I[s]>.9)&(O[s]>.9),(B[s]>.95)&(O[s]>.9),0
                if i.sum()>7 and b.sum()>15: R.setdefault((q,dn,bn),[]).append((c[s][i].mean(),c[s][b].mean()))
for k in sorted(R): a=np.array(R[k]); d=a[:,0]-a[:,1]; print(('WRITTEN','OTHER  ')[k[0]],f'{k[1]:6s} waves {k[2]:7s} um: direction strength bare {a[:,1].mean():.3f}, ink {a[:,0].mean():.3f}, difference {d.mean():+.3f} +-{d.std()/len(d)**.5:.3f} ({len(d)} patches)')
