import sys; sys.path.insert(0,'.'); from read import *; import fit as FT
for h in ('P4A','P4B'):
    t=next(t for t in json.load(open(f'r1/TASKS_{h}_v2.json'))['tasks'] if t['id']=='v2|crop|0'); a,b=np.array(t['ia']),np.array(t['ib']); pl=np.r_[FT.load(t['A'],'place')[a],FT.load(t['B'],'place')[b]]; don=np.r_[donors(t['A'],a),donors(t['B'],b)]; fo=FT.folds(pl,t['seed']); y=don>=0
    for k in np.unique(fo): tr=apart(fo,k,don); te=fo==k; assert not (tr&te).any() and not set(don[tr&y])&set(don[te&y]) and not set(pl[tr])&set(pl[te]) and (tr|te)[~y].all()
    print(h,'donor and place guards hold; painted training letters kept in the last fold',round(tr[y].sum()/(~te)[y].sum(),3),'donors',len(set(don[y])))
    B=Boot(sorted(set(pl)),donors=sorted(set(don[y]))); p=np.random.default_rng(1).normal(size=len(y))+y*.5; print('  SE places only %.4f, places x donors %.4f'%(Cell([(y*1.,p,pl,don*0-1)],B).se,Cell([(y*1.,p,pl,don)],B).se))
