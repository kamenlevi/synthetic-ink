import sys; sys.path.insert(0,'LABS/inkphysics/code'); import pub,json,numpy as np
A='DISK/Prizes/atra9'; N=json.load(open(f'{A}/y139a/names.json')); v=np.load(f'{A}/y139a/v.npy',mmap_mode='r'); r=N[0]; print(r)
w=v[0][:,300:428,300:428]
for k in ('C','C1'):
    f=pub.Flat(r['seg'],k); print(k,f.shape)
    for nm,(y,x) in {'y0x0':(r['y0'],r['x0']),'YX':(r['Y'],r['X'])}.items():
        g=f.get(y+300,y+428,x+300,x+428); best=max((np.corrcoef(g[l:l+17].ravel().astype(float),w.ravel().astype(float))[0,1],l,int(np.abs(g[l:l+17].astype(int)-w).max())) for l in range(g.shape[0]-16)); print('  ',k,nm,'best r %.4f at first layer %d, biggest difference %d'%best)
print('GB',pub.flush())
