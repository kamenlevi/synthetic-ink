"""dev9c.py: DEVELOPMENT, epoch 9's stored numbers, stage 384 alone: the controls there (rough, roll, both, seam), every ink, equal numbers by thinning the ink's strokes, and calculated ink in stage 384 beside the loudest tenth from the finer stages."""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,dev9 as D; t0=time.time(); A,P=D.S_('0139'),D.S_('P4'); c=np.arange(640,1024); full=(A.X,A.T,A.l['X'],A.A,P.X,P.T,P.A)
def cut(c): f=lambda A_:{k:(a[:,c],b[:,c],w) for k,(a,b,w) in A_.items()}; A.X,A.T,A.l['X'],A.A=full[0][:,c],full[1][:,c],full[2][:,c],f(full[3]); P.X,P.T,P.A=full[4][:,c],full[5][:,c],f(full[6])
cut(c); T=['real','film','smooth','light','thick','film+smooth','film+smooth+light','film+smooth+light+thick','rough','roll','rough+roll','seam','loudA','loudL']; JB={k:('L',[(k,1)]) for k in T}
for L in (3.,8.5,30.,100.):
    own,ol,R=A.run(JB,L); po,_,Q=P.run({k:v for k,v in JB.items() if 'seam' not in k},L); print(f'--- stage 384, floor {L:g}; the net alone {own:.4f} / {ol:.4f} / {po:.4f}\n'+'\n'.join(f'{k:26s} picks {R[k][0]:.3f} {R[k][1][0]:+.4f} | lots {R[k][2]:.3f} {R[k][3][0]:+.4f} [{R[k][3][1][0]:+.3f}, {R[k][3][1][1]:+.3f}] | Paris 4 '+(f'{Q[k][0]:.3f} {Q[k][1][0]:+.4f}' if k in Q else '') for k in (T if L==8.5 else ('real','film+smooth','film+smooth+light+thick','roll','rough','seam'))),flush=True)
print(f'{time.time()-t0:.0f}s')
