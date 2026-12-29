import sys; sys.path.insert(0,'.'); from read import *          #
J=json.load(open(sys.argv[1]))['tasks']; h=sys.argv[2]; pl=np.load(f'r1/F_REAL_{h}.npz')['place']; hit=np.load(f'r1/F_PLANT_{h}.npz')['planted']; B=Boot(np.unique(pl))
for f in sys.argv[3:]:
    z=np.load(f); L={}; print(f)
    for t in J:
        if t['id'] in z.files:
            n,fr,_=t['id'].split('|'); y=np.r_[np.zeros(len(t['ia'])),np.ones(len(t['ib']))]; p=z[t['id']]; b=np.array(t['ib']); c=np.r_[np.ones(len(t['ia']),bool),hit[b]] if 'PLANT' in t['B'] else y>-1; L.setdefault((n,fr),[]).append((y,p,np.r_[pl[t['ia']],pl[t['ib']]],float(wauc(y[c],p[c],np.ones((1,c.sum())))[0])))
    for k,l in L.items(): print(' ',*k,Cell([q[:3] for q in l],B).d(),'cut letters alone',[round(q[3],3) for q in l])
