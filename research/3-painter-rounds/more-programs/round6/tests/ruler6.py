"""ruler6.py SIDE: r6mix's paint for lab fine's ruler: 150 random clear outlines of the side's own training half on their near bare spots, painted by look6 with a crop seed of its own each (as in training), and the same letters at m = 0 (Paris 4's look alone). For ruler.py measure / read. No reader. Crop seeds 924500 + i."""
import sys,json,hashlib,numpy as np,importlib.util as iu; s=sys.argv[1]; R='LABS/'; H=f'{R}/round6'; md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); q=iu.spec_from_file_location('l6',f'{H}/look6.py'); L=iu.module_from_spec(q); q.loader.exec_module(L); tab=f'{H}/tables/MIXTEST_{s}.json'; tm=md(tab); t=L.table(tab,tm)
M=np.load(f'{R}/fine/big/FM_clear{s}.npz'); sd=M['sd']; A=np.load(f'{R}/fine/big/F_clear{s}.npy',mmap_mode='r'); I=np.sort(np.random.default_rng([620,1]).choice(len(sd),150,False)); XS,YS=(-7,-5,-3,-1,1,3,5,7,11),(1,.833,.769,.667,.583,.500,.389,.269,0); p0=next(k for k in range(920500,924500) if L.mix(t,k)==0); X={'mix':[],'p4':[]}; m=[]
for i in I:
    B=np.array(A[i,1]); K=sd[i]<=0; w=np.interp(sd[i],XS,YS); w[sd[i]>=11]=0
    for n,k in (('mix',924500+int(i)),('p4',p0)): X[n].append(np.clip(np.rint(B+L.paint(B,K,w,8,1.,int(i),tab,tm,crop=k)),0,255).astype(np.uint8))
    m.append(L.mix(t,924500+int(i)))
for n in X: np.savez(f'{H}/out/RULER_{n}_{s}.npz',idx=I,X=np.stack(X[n]))
print(s,'150 letters; share m = 0',round(float(np.mean(np.array(m)==0)),2),'m = 1',round(float(np.mean(np.array(m)==1)),2),'mean m',round(float(np.mean(m)),2))
