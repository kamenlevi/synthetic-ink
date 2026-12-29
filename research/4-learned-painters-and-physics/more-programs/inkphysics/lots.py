"""lots.py: the lots of real ink for test D3, drawn once and stored (out/LOTS_D3.json): windows of the open half by lot until n inked cells are reached; n = 1,440 (as many cells as the .325 cm2 of ink known on PHerc 0211) or 5,414 (as in D1). A window with over .6 of a small lot is passed over. Same lots for both readers."""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=BE.load('a',W,['m10b1']); A=[(d['i'],int((d['ok']&(d['I']>.6)&(d['I']+d['J']>.9)).sum())) for d in D if (d['ok']&(d['I']>.6)&(d['I']+d['J']>.9)).sum()>8 and (d['ok']&(d['J']>.9)&(d['I']<.02)).sum()>50]; O={}
for n,k in ((1440,8),(5414,8)):
    O[str(n)]=[]
    for s in range(k):
        c=0;q=[]
        for j in np.random.default_rng(1000+s).permutation(len(A)):
            if A[j][1]>n*.6 and n<2000: continue
            q.append(A[j][0]); c+=A[j][1]
            if c>=n: break
        O[str(n)].append(dict(windows=q,cells=c))
json.dump(O,open(f'{H}/out/LOTS_D3.json','w')); print(len(A),{n:[(len(x['windows']),x['cells']) for x in v] for n,v in O.items()})
