"""lab ink139 look.py: lab fine's measure() on the four versions and the common bare spots. arms: 0 LIE 1 MOVED 2 M88 3 WRONG | 4 near 5 far1 6 far2 | 7 near + 8 grey inside the moved outline, layers 4 to 7 (planted, soft edge 1 px).
look.py go K N -> out/L_K.npz ; edge profile and brightness by px from the outline for all arms too"""
import sys; sys.path[:0]=['LABS/fine/code']; from meas import *; import warnings; warnings.simplefilter('ignore'); H='LABS/ink139'
E=[-99,-30,-22,-18,-15,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,15,20,30]; mg=np.zeros((128,128),bool); mg[8:-8,8:-8]=1; box=np.zeros((128,128),bool); box[32:96,32:96]=1
def go(K,N):
    M=np.load(H+'/big/META.npz'); sd,bad=M['sd'],M['bad']; X=[np.load(f'{H}/big/X_{v}.npy',mmap_mode='r') for v in ('LIE','MOVED','M88','WRONG')]; B=np.load(H+'/big/X_bare.npy',mmap_mode='r'); I=np.arange(len(sd))[K::N]; R={}
    for i in I:
        b=np.array(B[i]); s=G(np.where(sd[i]<=0,1.,0.).astype(np.float32),1.); pl=b[0].astype(np.float32); pl[4:8]+=8*s; A=[np.array(x[i]) for x in X]+[*b,np.clip(np.rint(pl),0,255).astype(np.uint8)]; q=np.where(box,sd[i],999.)
        for k,z in measure(A,q<=0,q,bad[i]).items(): R.setdefault(k,[]).append(z)
        ok=mg&~bad[i]; P=np.full((len(A),len(E)-1,17),np.nan,np.float32)
        for j in range(len(E)-1):
            k=(sd[i]>E[j])&(sd[i]<=E[j+1])&ok
            if k.sum()>=40:
                for a,v in enumerate(A): P[a,j]=v[:,k].mean(1)
        R.setdefault('prof',[]).append(P)
    np.savez(f'{H}/out/L_{K}.npz',idx=I,**{k:np.stack(v) for k,v in R.items()}); print(K,len(I))
if __name__=='__main__': go(int(sys.argv[2]),int(sys.argv[3]))
