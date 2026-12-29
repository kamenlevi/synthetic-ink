"""apply211.py JUDGE NAME SEED .. : stored small readers (run/W211_NAME_SEED.pt) answer on a further place; nothing is taught, no score is printed, answers stored as reader211.py stores them"""
import os,sys; os.environ['OMP_NUM_THREADS']='1'; os.environ['VECLIB_MAXIMUM_THREADS']='1'; import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); J,n=sys.argv[1:3]; x=np.load(f'{R}R211_{J}.npz')['x']
for k in sys.argv[3:]:
    m=N(); m.load_state_dict(torch.load(f'{R}W211_{n}_{k}.pt',weights_only=True)); m.eval()
    with torch.no_grad(): P=np.concatenate([m(prep(x[i:i+4])).numpy() for i in range(0,len(x),4)]).astype(f4)
    np.save(f'{R}A211_{n}_{J}_{k}.npy',P.astype(np.float16)); print(n,k,'answered on',J,len(x),'windows',flush=True)
