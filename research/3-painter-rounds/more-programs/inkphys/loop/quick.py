import sys; sys.path.insert(0,'.'); from read import *          # quick look at finished tasks of a running mock is not possible; reads a finished file
J=json.load(open(sys.argv[1]))['tasks']; z=np.load(sys.argv[2]); pl=np.load('mock/m0.npz')['place']; B=Boot(np.unique(pl)); L={}
for t in J:
    if t['id'] in z.files: n,fr,s=t['id'].split('|'); L.setdefault((n,fr),[]).append((np.r_[np.zeros(len(t['ia'])),np.ones(len(t['ib']))],z[t['id']],np.r_[pl[t['ia']],pl[t['ib']]]))
for k,l in sorted(L.items()): print(*k, Cell(l,B).d())
