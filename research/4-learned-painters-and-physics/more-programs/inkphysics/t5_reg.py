import sys,time; sys.path.insert(0,'code'); import json,numpy as np,reg as G,patch as P
S=json.load(open('out/FIRST12.json'))
for l in S[:int(sys.argv[1])]:
    d=np.load(f'big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_128.npz'); C=d['C']
    for k in ('F2','F1'):
        for st in ((2.399,) if k=='F2' else (1.129,2.258)):
            t=time.time(); G.STEP[k]=st; s=G.spline(G.lowpass(d[k],k,5.)); sh,r,h=G.find(C,s,d['at'],d[k+'at'],k,lay=range(4,24) if k=='F2' or st>2 else range(8,20)); print(l[0],k,'layer step',st,'whole-px start',h[0],'-> shift z,y,x (coarse px)',sh.round(3),'likeness (Gauss 5 um) %.4f'%r,f'{time.time()-t:.0f}s',flush=True)
