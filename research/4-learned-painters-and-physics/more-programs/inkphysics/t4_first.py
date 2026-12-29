import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,pub
L=json.load(open('out/PATCHES.json')); rng=np.random.default_rng(1); G=[l for l in L if .22<l[7]<.5 and l[8]>.35 and l[9]==0]; rng.shuffle(G); used=set(); S=[]
for l in G:
    if l[0] in used: continue
    used.add(l[0]); S.append(l)
    if len(S)==12: break
json.dump(S,open('out/FIRST12.json','w'))
for l in S[:3]:
    t=time.time(); d=P.get(l[0],int(l[1]),int(l[2]),int(l[3]),int(l[4])); print(l[0],l[1:5],'ink %.2f bare %.2f'%(l[7],l[8]),{k:d[k].shape for k in ('C','F2','F1')},{k:round(float(d[k].mean()),1) for k in ('C','F2','F1')},'zeros',{k:round(float((d[k]==0).mean()),4) for k in ('C','F2','F1')},f'{time.time()-t:.0f}s',f'{pub.flush():.2f} GB',flush=True)
