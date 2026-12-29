"""pack_kinds.py : export12.py's numbers -> the public package's own files (8 bits) + places.csv"""
import sys,json,csv,numpy as np; Q='LABS/PUBLISH_DEC/ink-painter'; sys.path[:0]=[Q]; from ink_painter import kinds as KI; O='DISK/Prizes/PAINTER11/public/'; z=np.load(O+'steps.npz'); A=np.load(O+'own_f16.npy').astype(np.float32); ro=z['roll'].astype(str); R=np.unique(ro)
KI.write(KI.HERE,ro,z['dl'],z['trace'],A,{r:z[f'mean_{r}'][0] for r in R},{r:z[f'mean_{r}'][1] for r in R},{r:z[f'msteps_{r}'] for r in R},parts=4)
N={}; rows=[]
for k,(r,w) in enumerate(zip(ro,z['win'].astype(str))):
    p,i,y,x=w.split('|'); N.setdefault(p,json.load(open(f'DISK/Prizes/atra9/{p}/names.json'))); n=N[p][int(i)]; rows.append((k,'PHerc '+r,n['seg'],n['y0']+int(y),n['x0']+int(x)))
with open(KI.HERE+'/places.csv','w',newline='') as f: c=csv.writer(f); c.writerow(['stroke','scroll','segment','y','x']); c.writerows(rows)
print(len(rows),'strokes on',len({(a[1],a[2]) for a in rows}),'segments',{r:int((ro==r).sum()) for r in R})
