"""learned.py LISTFOLDER (lab copy, 27 Dec; the test rules, point 6): every window K128 learns from -> LISTFOLDER/LEARNED.tsv
made / kept windows: roll, square, side (0 as it lies, 1 turned back), the middle's scan z y x, the update; kept ones never teach and are marked so. Known rolls: pack, window, corner y x. Prints sums and the highest middle per roll"""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import numpy as np, big as G
d=os.path.abspath(sys.argv[1]); out=os.path.dirname(d); P=np.load(d+'/PLAN.npy'); z=np.load(out+'/PLACES.npz'); Q=G.K.squares(); import json; J=json.load(open(d+'/LIST.json')); N=[(p['name'],p['roll']) for p in J['pools']]; X={}; kept=z['kept']>0; first=np.flatnonzero(~kept); last=np.flatnonzero(kept); hi={}
def line(what,j,up):
    s,b=int(z['square'][j]),int(z['back'][j]); q=Q[s]; X.setdefault(s,G.xyz(q)); y,x=z['corner'][j]+G.B//2; a,e=G.tofront(q,b,int(y),int(x)); m=X[s][a//4,e//4]; return what,q['roll'],q['id'],b,*(round(float(v),1) for v in m),up
rows=[]; made=P[:,0]==5
for k in np.flatnonzero(made): r=line('made',first[P[k,1]],k//16); rows.append(r); hi[r[1]]=max(hi.get(r[1],0),r[4])
n=len(rows); rows+=[line('kept, never teaches',j,'') for j in last]
rows+=[('known writing',N[P[k,0]][1],f'{N[P[k,0]][0]} window {P[k,1]}','',*('corner',int(P[k,2]),int(P[k,3])),k//16) for k in np.flatnonzero(~made)]
f=d+'/LEARNED.tsv'
with open(f,'w') as h: h.write('what\troll\tsquare or pack\tside\tz\ty\tx\tupdate\n'); h.writelines('\t'.join(map(str,r))+'\n' for r in rows)
assert n==made.sum()==len(set(P[made,1])) and len(rows)==len(P)+len(last) and all(hi[r]<G.K.LIM[r] for r in hi); print('LEARNED.tsv',G.md5(f),'made',n,'kept',len(last),'known',int((~made).sum()),'highest middle taught',hi)
