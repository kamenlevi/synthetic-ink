"""look9.py SPEC K N: test B on PHerc 0009B: calculated ink at the random strokes of big/D2 (no label read), 42 numbers, against LAYOUT's stored look of real ink there"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,ink,fast,pub,bench as BE; from scipy import ndimage as ndi
H=pub.H; A='DISK/Prizes/atra9'; sp=json.load(open(sys.argv[1])); v=np.load(f'{A}/new0009b/v.npy',mmap_mode='r'); idx=[3,21,40,62,85,101,120,144]; real=np.array([.05,.19,.25,.02,-.11,-.09,-.07,0,.18,.17,.04,-.04,-.08,.02,.26,.24,.07,0,-.05,.08,.36,.38,.15,.06,.01,.13,.39,.46,.20,.10,-.18,-.37,-.58,-.53,-.30,-.19,-.29,-.48,-.72,-.60,-.36,-.22]); s=lambda m:' | '.join(' '.join(f'{x:+.2f}' for x in m[6*i:6*i+6]) for i in range(7)); print('grey | w3 | w6 | w12 | w24 | like6 | like12'); print(f'{"REAL (LAYOUT)":12s}',s(real)); Z={i:np.load(f'{H}/big/D2/new0009b_{i}.npz') for i in idx}; ok={i:ndi.binary_erosion(z['n']>.9) for i,z in Z.items()}; sd=np.sqrt(np.mean([BE.level(z['X'],ok[i])[ok[i]].var(0) for i,z in Z.items()],0))
for q,par in sp.items():
    o=[];n=0;g=[]
    for i,z in Z.items():
        m=np.unpackbits(z['m'])[:1<<20].reshape(1024,1024).astype(bool); c=ok[i]&(z['full']>.9)
        if c.sum()<5: continue
        V=np.asarray(v[i]); d,M,fc=ink.change(V,m,fast.tup(par),seed=i); Y,_=FE.raw(np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8)); o.append((BE.smooth(BE.level(Y,ok[i],sd),ok[i])-BE.smooth(BE.level(z['X'],ok[i],sd),ok[i]))[c].sum(0)); n+=c.sum(); g.append(d[:,m].mean(1))
    m=np.sum(o,0)/n; print(f'{q:12s}',s(m),f'  likeness {m@real/np.sqrt((m@m)*(real@real)):+.2f} size {np.sqrt((m@m)/(real@real)):.2f}',flush=True)
