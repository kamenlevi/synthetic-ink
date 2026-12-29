"""Which of real ink's traits change AT the stroke's edge? 42 numbers a cell by distance of the cell to the nearest ink px, less those of bare cells 60 to 130 px away in the same window."""
import sys; sys.path.insert(0,'code'); import numpy as np,json,patch as P,bench as BE; from scipy import ndimage as ndi
W=json.load(open('out/OPEN_WINDOWS.json')); D=BE.load('a',W,[]); E=[-999,-12,0,14,22,32,46,60,90,130]; T=[[] for _ in E[:-1]]; N=[[] for _ in E[:-1]]; sd=np.load('out/LOOK_a.npz')['sd']
for d in D:
    r=W[d['i']]; b=np.asarray(P.label(r[5],r[6])); ink=b==1
    if ink.sum()<3000: continue
    dist=np.where(ink,-ndi.distance_transform_edt(ink),ndi.distance_transform_edt(~ink)).reshape(64,16,64,16).mean((1,3)); Z=BE.level(d['X'],d['ok'],sd); ref=d['ok']&(dist>60)&(dist<130)
    if ref.sum()<60: continue
    m=Z[ref].mean(0)
    for j in range(len(E)-1):
        s=d['ok']&(dist>E[j])&(dist<=E[j+1])
        if s.sum()>10: T[j].append(Z[s].mean(0)-m); N[j].append(s.sum()**.5)
M=np.array([np.average(t,axis=0,weights=n) for t,n in zip(T,N)]); ER=np.array([np.std(t,0)/len(t)**.5 for t in T]); print('distance bins (px)',[f'{a}..{b}' for a,b in zip(E[:-1],E[1:])],'windows',[len(t) for t in T])
for nm in ('grey[3-5]','grey[6-8]','grey[9-11]','w3[3-5]','w3[6-8]','w3[9-11]','w12[6-8]','w24[6-8]','w24[9-11]','like6[3-5]','like6[6-8]','like6[9-11]','like6[12-13]','like12[3-5]','like12[6-8]','like12[9-11]','like12[12-13]'): i=BE.NM.index(nm); print(f'{nm:13s}',' '.join(f'{v:+6.2f}' for v in M[:,i]),'  error',f'{ER[1,i]:.2f}')
