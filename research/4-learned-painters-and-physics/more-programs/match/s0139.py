"""bare papyrus and clear ink of 0139 from lab fine's saved statistics (no px opened), beside Paris 4: grey level by layer, spread between bare spots, letter-to-letter spread"""
import sys; sys.argv=['x']; sys.path.insert(0,'LABS/fine/code'); import read_clear as R, numpy as np; np.set_printoptions(linewidth=200,precision=2,suppress=True)
S=R.load('S'); sc=np.load(R.O.replace('/out','/big')+'/FM_clearS.npz')['scroll'].astype(str); m=sc=='PHerc0139'; D={'0139':{k:v[m] for k,v in S.items()},'P4 A':R.load('A'),'P4 B':R.load('B')}
for n,z in D.items():
    M=z['mean'][:,:,0]; b=M[:,1:4]; print(n,'bare grey',b.mean((0,1))); print('   sd between bare spots',b.std((0,1))); print('   letter - near',(M[:,0]-M[:,1]).mean(0)); print('   letter - mean bare',(M[:,0]-b.mean(1)).mean(0)); e=z['mean'][:,:,1]; 
    q=(M[:,0]-M[:,1])[:,3:9].mean(1); p=(M[:,2]-M[:,3])[:,3:9].mean(1); print('   layers 3-8: sd over letters of letter - near %.2f, far - far %.2f'%(q.std(),p.std()), 'mid sd', np.sqrt(z['mid'][:,1:4,0].mean((0,1))))
