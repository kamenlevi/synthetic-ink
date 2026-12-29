"""skin_probe.py OUT: do nets that learned REAL ink take the learned skin for ink? Answer inside the stroke, with ink less its twin (same drawing, no ink); the twin less the untouched papyrus (must be near 0); grey in the coarse layers"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,probe as PB,ink,patch as P; H=P.H; R=[]
for f in sorted(os.listdir(f'{H}/big/{sys.argv[1]}')):
    z=np.load(f'{H}/big/{sys.argv[1]}/{f}')
    if 'bad' in z.files or 'part' in f: continue
    c0=PB.ask(z['C0']); fc=ink.face(z['C0'].astype(np.float32)); ok=np.isfinite(fc); u=np.round(np.where(ok,fc,-99)[None]-np.arange(17)[:,None,None])
    for v in range(3):
        m=z[f'm{v}']; fu=m.reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
        if fu.sum()<3: continue
        a,b=PB.ask(z[f'V{v}']),PB.ask(z[f'T{v}']); d=z[f'V{v}'].astype(float)-z[f'T{v}']; R.append(np.concatenate([(a-b)[:,fu].mean(1),(b-c0)[:,fu].mean(1),[d[(u==q)&(m&ok)[None]].mean() for q in (-1,0,1,2,3)]]))
R=np.array(R); e=lambda x:x.std()/len(x)**.5; print(len(R),f'strokes: with ink less twin {R[:,:4].mean():+.3f} +-{e(R[:,:4].mean(1)):.3f} by net {R[:,:4].mean(0).round(2).tolist()}; twin less untouched {R[:,4:8].mean():+.3f} +-{e(R[:,4:8].mean(1)):.3f}; grey -1..3 px in {" ".join("%+.1f"%x for x in R[:,8:].mean(0))} (real ink -1.4 -.1 +2.1 +2.1 +2.4)')
