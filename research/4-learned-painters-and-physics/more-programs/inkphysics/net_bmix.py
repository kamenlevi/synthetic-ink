"""net_bmix.py S: CONTROL for net_mix.py: the same crops of bare host papyrus WITHOUT ink (every made stroke replaced by its bare twin, label 0). A small pixel net on real lot S AND the second generator's lesson together, with as many steps as the real nets had (4 rounds over twice the crops). -> big/N/net_mix_S.pt"""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,patch as P
H=P.H; s=int(sys.argv[1]); ep=int(sys.argv[2]) if len(sys.argv)>2 else 4; A,B=(np.load(f'{H}/big/N/{n}_x.npy',mmap_mode='r') for n in (f'real{s}','calc2')); za,zb=(np.load(f'{H}/big/N/{n}_y.npz') for n in (f'real{s}','calc2')); na=len(A)//2*2
class Two:
    def __len__(s_): return na+len(B)
    def __getitem__(s_,i): o=np.empty((len(i),)+A.shape[1:],np.uint8); m=i<na; o[m]=A[i[m]]; o[~m]=B[(i[~m]-na)//2*2+1]; return o
n=NN.train(Two(),np.concatenate([za['Y'][:na],zb['Y']*0]),np.concatenate([za['M'][:na],zb['M']]),seed=s,epochs=ep,pairs=True,log=f'bmix_{s}'); torch.save(n.state_dict(),f'{H}/big/N/net_bmix_{s}.pt')
