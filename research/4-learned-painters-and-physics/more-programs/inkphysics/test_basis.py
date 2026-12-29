import sys,time,json; sys.path.insert(0,'code'); import numpy as np,mach as M,pickle
D=pickle.load(open('TMP','rb')); o=D[1]; d=np.load(M.pf(o['l']))
t=time.time(); sh,r,_=M.rough(d,'F2',(0,0,0)); print('shift',sh.round(3),'before',o['F2']['sh'].round(3),'r %.4f'%r,f'{time.time()-t:.1f}s'); t=time.time(); B=M.basis(d,'F2',o['F2']['sh']); print('basis',f'{time.time()-t:.1f}s','largest gap to the full computation (grey), by width',np.abs(M.inner(B)-M.inner(o['F2']['B'])).max((1,2,3)).round(3),'spread',np.abs(M.inner(B)-M.inner(o['F2']['B'])).std((1,2,3)).round(4))
