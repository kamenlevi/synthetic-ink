import json,numpy as np
A='DISK/Prizes/atra9'; R=[]
S=sorted({r['seg'] for p in 'abcd' for r in json.load(open(f'{A}/y139{p}/names.json'))}); OPEN=set(S[0::2])
for p in 'abcd':
    N=json.load(open(f'{A}/y139{p}/names.json')); b=np.load(f'{A}/y139{p}/b0.npy',mmap_mode='r')
    for i,r in enumerate(N):
        if r['seg'] not in OPEN: continue          # labels of the shut half stay shut
        q=np.asarray(b[i][::4,::4]); R.append((r['seg'],r['y0'],r['x0'],r['Y'],r['X'],p,i,float((q==1).mean()),float((q==0).mean()),float((q==255).mean()),r['letters'],r['clear_marks']))
json.dump(R,open('out/OPEN_WINDOWS.json','w'))
from collections import defaultdict
D=defaultdict(list); [D[r[0]].append(r) for r in R]
for s in sorted(D): q=D[s]; print(s,len(q),'windows; rows',sorted({r[1] for r in q}),'ink %.3f bare %.3f unknown %.3f'%tuple(np.mean([r[k] for r in q]) for k in (7,8,9)),'clear',sum(r[11] for r in q))
