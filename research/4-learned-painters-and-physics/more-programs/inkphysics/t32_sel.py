"""The sheet's shape in cells called ink (real) and in bare cells that a film could lie on: does 'ink needs a face to lie on' explain why real ink sits on thicker, wholer sheet?"""
import sys,os,json; sys.path.insert(0,'code'); import numpy as np,bench as BE
W=json.load(open('out/OPEN_WINDOWS.json')); D=[d for d in BE.load('a',W,[]) if os.path.exists(f'big/G/{d["i"]}.npz')]; gi=['share with sheet','bottom','top','thickness','rough bottom','rough top','thin','mass','holes']; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); R={k:[] for k in ('real','s50','s80','s90','s95','s90t')}; w=[]
for d in D:
    G=np.load(f'big/G/{d["i"]}.npz')['G']; b,a=bare(d),real(d)
    if a.sum()<8 or b.sum()<100: continue
    m=G[b].mean(0); w.append(a.sum()**.5); R['real'].append(G[a].mean(0)-m)
    for k,s in (('s50',.5),('s80',.8),('s90',.9),('s95',.95)): q=b&(G[...,0]>s); R[k].append(G[q].mean(0)-m if q.sum()>5 else np.zeros(9))
    q=b&(G[...,0]>.9)&(G[...,8]<.02); R['s90t'].append(G[q].mean(0)-m if q.sum()>5 else np.zeros(9))
sd=np.concatenate([np.load(f'big/G/{d["i"]}.npz')['G'][bare(d)] for d in D]).std(0); print(len(w),'windows; spreads of a bare cell'); print(' '*22,*[f'{g[:9]:>10s}' for g in gi])
for k in R: print(f'{dict(real="REAL INK CELLS",s50="face in >50 % of cell",s80="face in >80 %",s90="face in >90 %",s95="face in >95 %",s90t="and no hole")[k]:22s}',*[f'{v:10.2f}' for v in np.average(R[k],axis=0,weights=w)/sd])
print('share of real inked cells with a face in > 50, 80, 90, 95 % of their columns',[round(float(np.mean(np.concatenate([np.load(f"big/G/{d["i"]}.npz")["G"][real(d)][:,0] for d in D])>s)),3) for s in (.5,.8,.9,.95)],'bare',[round(float(np.mean(np.concatenate([np.load(f"big/G/{d["i"]}.npz")["G"][bare(d)][:,0] for d in D])>s)),3) for s in (.5,.8,.9,.95)])
