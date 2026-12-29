"""fake23.py : a dry run of the three counting programs and of no16.py on MADE-UP answers, in the scratch folder, before any true answer exists (made-up answers = a number an arm inside the outline, noise on top; nothing filed is touched)."""
import sys,os,shutil,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,skin22 as S,smooth22 as T,pair23 as P
H=F.H; N='TMP'; shutil.rmtree(N,ignore_errors=True); [os.makedirs(f'{N}/{d}') for d in ('big','out','logs')]; [shutil.copy(f'{H}/{f}',f'{N}/{f}') for f in ('logs/skin22_cut.log','out/SKIN_PLACES.json','out/SMOOTH22_RULER.json','out/PAIR23_marks.json')]; [os.symlink(f'{H}/big/{f}',f'{N}/big/{f}') for f in ('S21_AT.npz','S21_ANE.npz','SKIN22_AT.npz','SMOOTH22_AT.npz','PAIR23_AT.npz')]
r=np.random.default_rng(0); Ms=np.load(f'{H}/big/SKIN22_AT.npz')['m']; k0=np.load(f'{H}/big/SKIN22_AT.npz')['k']; pl=r.normal(0,.5,60); bump={0:1.5,1:.1,2:.1,3:.4,4:.4,5:.7,6:.7,22:.9,23:.9,24:.3,25:.3,26:.5,27:.5,28:.1,29:.1,60:.76,61:.76,62:.05,63:.05,64:.5,65:.5,40:.9,41:.9,42:1.,43:1.,44:.5,45:.5,50:.9,51:.9}; same={}
for name in ('SKIN22','SMOOTH22','PAIR23'):
    k=np.load(f'{H}/big/{name}_AT.npz')['k']; p=np.empty((len(k),96,96),np.float32)
    for x,(n,a,*_) in enumerate(k):
        if (int(n),20)==(int(n),int(a)) and name!='SKIN22': p[x]=same[int(n)]; continue
        L=-1.5+pl[n]*.3+r.normal(0,.15)+r.normal(0,.3,(96,96)); L=L+bump.get(int(a),0.)*(1+r.normal(0,.3))*Ms[n][32:128,32:128]; p[x]=1/(1+np.exp(-L))
        if name=='SKIN22' and a==20: same[int(n)]=p[x]
    np.savez(f'{N}/big/{name}_ANE.npz',p=p)
c=np.load(f'{H}/big/PAIR23_AT.npz')['k']; F.say('controls of PAIR23 (place number in the pack, place): '+str([(int(q[0]),int(q[2])) for q in c if q[1]==20])); S.H=T.H=P.H=N
for t,w in (('SKIN',S.word),('SMOOTH',T.word),('PAIR',P.word)): F.say('==== '+t); w()
