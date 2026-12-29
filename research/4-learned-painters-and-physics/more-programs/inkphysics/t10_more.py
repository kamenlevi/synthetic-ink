import sys,time; sys.path.insert(0,'code'); import json,patch as P,pub
S=json.load(open('out/FIRST12.json')); t=time.time()
for l in S[3:]: P.get(l[0],int(l[1]),int(l[2]),int(l[3]),int(l[4])); print(l[0],l[1:5],f'{time.time()-t:.0f}s {pub.flush():.2f} GB',flush=True)
