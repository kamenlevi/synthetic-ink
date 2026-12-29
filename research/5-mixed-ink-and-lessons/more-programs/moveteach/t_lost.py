import sys; NAME=sys.argv[1]; sys.argv=['x',NAME,'none','1'] if 0 else ['x',NAME]; sys.path.insert(0,'LABS/moveteach/code'); import food_pack as G, numpy as np, cv2; F=G.F; S=G.Stock(); W=1024; o=[]
z=np.zeros(4,int)
for k,l in S.L.items():
    y,x,h,b=l['box']; p=9; a,c=max(y-p,0),max(x-p,0); e,d=min(y+h+p,W),min(x+b+p,W); K=S.C[l['win']][a:e,c:d]==l['c']; far=cv2.distanceTransform((~K).astype(np.uint8),2,5); bad,hole=S.bad[l['win']][a:e,c:d],S.hole[l['win']][a:e,c:d]
    z[0 if not bad[far<6].any() else 1 if hole[far<6].any() else 2]+=1
    if bad[far<6].any(): o.append((k,round(float(bad[K].mean()),3),round(float(bad[far<6].mean()),3),l['px']))
print(NAME,'marks clean',z[0],'touch a blank px',z[1],'touch only missing layers',z[2]); q=np.array([v[1] for v in o]); print('of those: bad share of the mark itself, middle',np.median(q),'none',(q==0).sum(),'under 5 %',(q<.05).sum())
