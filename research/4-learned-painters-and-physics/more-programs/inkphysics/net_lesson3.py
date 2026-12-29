"""lessons for the small pixel net from the SECOND generator: crops of 128 px of the host patches (coarse stack) with calculated ink and without; same form as net_lesson.py -> big/N/calc2_x.npy"""
import sys,glob,json; import numpy as np
H='LABS/inkphysics'; rng=np.random.default_rng(2); X=[];Y=[];M=[]; lo=float(sys.argv[1]) if len(sys.argv)>1 else 0.; name=sys.argv[2] if len(sys.argv)>2 else 'calc3'
for f in sorted(glob.glob(f'{H}/big/HOST3/*.npz')):
    z=np.load(f)
    if 'bad' in z.files: continue
    for v in range(3):
        if float(z[f'share{v}'])<lo: continue
        full=z[f'm{v}'].reshape(11,16,11,16).mean((1,3)); on=full>.9; bare=full==0; n=0
        for a,b in rng.permutation([(i,j) for i in range(4) for j in range(4)]):
            y=on[a:a+8,b:b+8]; k=y[1:7,1:7].sum()
            if k<2: continue
            mk=(y|bare[a:a+8,b:b+8]).astype(np.float32); s=np.s_[:,a*16:a*16+128,b*16:b*16+128]; X.append(z[f'V{v}'][s]); Y.append(y.astype(np.float32)); M.append(mk); X.append(z['C'][s]); Y.append(y*0.); M.append(mk); n+=1
            if n==6: break
np.save(f'{H}/big/N/{name}_x.npy',np.array(X,np.uint8)); np.savez(f'{H}/big/N/{name}_y.npz',Y=np.array(Y,np.float32),M=np.array(M,np.float32)); print(name,len(X),'crops, inked cells',int(np.sum(Y)))
