import sys; sys.path.insert(0,'LABS/match/code'); from base import *; from read_clear import Boot
np.set_printoptions(linewidth=220,precision=2,suppress=True)
for s in 'AB':
    S=Side(s); o=np.load(f'{HERE}/out/ST_{s}.npz')['o'][:,:,0]; B=Boot(S.place)
    for nm,v in (('near',o[:,0]-o[:,1]),('all3',o[:,0]-o[:,1:4].mean(1))): q=np.array([B(v[:,l]) for l in range(17)]); print(s,nm,q[:,0]); print('   se',(q[:,2]-q[:,1])/3.92)
