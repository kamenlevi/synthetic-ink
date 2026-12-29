"""lab ink139 t_ties.py: made-up bank of 200 equal deep blocks (value = block number) + 40 edge blocks: how many different ones does a wide stroke get, old and repaired painter; paint and bare in step?"""
import sys,os; sys.path[:0]=['LABS/match/code','LABS/ink139/code']; import numpy as np,hashlib,inkquilt as O,inkquilt_ties as N
f='LABS/ink139/big/toy.npz'; v=np.arange(240,dtype=np.int16)[:,None,None,None]; I=np.broadcast_to(v,(240,17,36,36)).copy(); s=np.full((240,64),-8,np.float32); s[200:]=3; np.savez(f,ink=I,bare=I,sd8=s,place=np.array(['p%d'%(i%9) for i in range(240)]),block=32); md=hashlib.md5(open(f,'rb').read()).hexdigest(); B=np.full((17,300,300),100,np.uint8); K=np.zeros((300,300),bool); K[40:260,40:260]=1
for nm,m in (('old',O),('repaired',N)):
    seen=set(); same=[]; pl=set()
    for q in range(20):
        a=m.paint(B,K,K*1.,8,1.,q,f,md); same.append(np.array_equal(a,m.bare(B,K,K*1.,8,1.,q,f,md)) and np.array_equal(a,m.paint(B,K,K*1.,8,1.,q,f,md))); c=a[3,60:240,60:240]; seen|=set(np.unique(c[np.abs(c-np.rint(c))<1e-6].astype(int)))
    x=m.paint(B,K,K*1.,8,1.,1,f,md,not_place='p3'); y=x[3,60:240,60:240]; y=np.unique(y[np.abs(y-np.rint(y))<1e-6].astype(int)); print(nm,'different deep blocks in 20 strokes:',len({z for z in seen if z<200}),'of 200 | paint and bare in step, repeatable:',all(same),'| own place never used:',not (set(y%9)&{3}))
os.remove(f)
