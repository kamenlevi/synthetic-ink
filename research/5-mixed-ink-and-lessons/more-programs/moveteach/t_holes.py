import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/moveteach/code'); import food_0139 as G, numpy as np; F=G.F; S=G.Stock(); print('window | px empty in all layers % | in some but not all % | which layers (share of px 0 in each, those px only)')
part={}
for w in F.WIN:
    V=S.cut(w,0,0,1024,1024); z=V==0; a=z.all(0); p=z.any(0)&~a; part[w]=p
    print(w, round(100*a.mean(),2), round(100*p.mean(),2), np.round(z[:,p].mean(1),2).tolist() if p.any() else '', 'sure bare px with some layer missing %', round(100*(p&S.bare[w]).sum()/max(S.bare[w].sum(),1),2))
n=[]
for k,l in S.L.items():
    y,x,h,b=l['box']; K=S.C[l['win']][y:y+h,x:x+b]==l['c']; n.append(part[l['win']][y:y+h,x:x+b][K].mean())
n=np.array(n); print('letters: share of px with some layer missing: none',(n==0).sum(),'under 1 %',((n>0)&(n<.01)).sum(),'1 to 10 %',((n>=.01)&(n<.1)).sum(),'over 10 %',(n>=.1).sum())
import json; st=json.load(open(f'{F.KIT}/STORES.json'))['stores']; V=np.load(f'{F.KIT}/sv_0.npy',mmap_mode='r'); r=np.random.default_rng(0); q=[]
for i in r.permutation(180)[:25]: z=np.array(V[i,:,::4,::4])==0; q.append(100*(z.any(0)&~z.all(0)).mean())
print('PARIS 4, 25 windows: px with some layer missing %, middle and most', np.median(q), max(q))
