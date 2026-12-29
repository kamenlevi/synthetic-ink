import os,glob,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); Z=[np.load(f) for f in sorted(glob.glob(R+'steps_[0-9].npz'))]; y,ln=(np.concatenate([z[k] for z in Z]) for k in ('y','line')); O={k:[] for k in '0JMGHB'}
for rd,line in ((sys.argv[1],'PLACE_A_3'),(sys.argv[2],'PLACE_A_1')):          # the reader of line 1 is asked on line 3 and the other way round
    m=N(); m.load_state_dict(torch.load(f'{R}W211_{rd}_1.pt',weights_only=True)); m.eval(); i=np.flatnonzero(ln==line)
    for k in O:
        x=np.concatenate([z['w'+k] for z in Z])[i]
        with torch.no_grad(): p=np.concatenate([m(prep(x[a:a+4])).numpy() for a in range(0,len(x),4)])
        O[k].append([v[w].mean() for v,w in zip(p,y[i])])
O={k:np.concatenate(v) for k,v in O.items()}; e=lambda q:f'{q.mean():+.2f} ({q.std()/len(q)**.5:.2f})'; print('readers',sys.argv[1:3],len(O['0']),'pieces of the line they never met | at home',e(O['0']),'| the same ink after:',{n:e(O[k]-O['0']) for k,n in zip('JMGHB',('joined only','moved','moved, new greys','moved, greys, roughness','bent'))})
