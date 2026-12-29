"""hosts5.py [arms, default ink,none,torn,even] [processor seconds at most] : THE LESSON OF THE NEW INK. The bare patches, the strokes' outlines and their places are those of hosts3.py (the lesson of film B), so that only the ink differs: the test page's frozen plates (out/S21_form.json: .35 mm wide, 8 um thick, top in the levelled face, cover .70, density 112), laid with the fine scan. Four arms a stroke:
 ink   the plates            none  the same plates, no matter added in all (the skin only evened out)
 torn  the same plates torn out (air, no ink)            even  the whole stroke made even, no matter added in all
-> big/HOST5/<j>.npz: C (untouched), X (its 42 numbers a cell), m0..m2, win; for every arm and stroke V<arm><v> (the coarse stack) and Y<arm><v> (its 42 numbers a cell). No net, no label. It can be stopped and started again at any patch."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,forms10 as X,choose10 as C0,sheet21 as Q,feats as FE,form3 as F
real_machine=X.machine
def once(h,seed,torn,rho):
    """sheet21.plates and Host.made in one go: the scan's response is straight, so base + density x slope is sent through it once, not twice (0 of 526,592 px differ, tried on patch 15)"""
    X.machine=lambda q,*a:q
    try: q=Q.plates(h,FZ['share'],FZ['top'],seed,torn)
    finally: X.machine=real_machine
    dC=X.machine((q[0]+np.float32(rho)*q[1]).astype(np.float32),h.b[0],2*h.b[2],2*h.b[4],h.at,h.fat,h.sh); return np.where(h.C>0,np.clip(np.rint(h.C+dC),1,255),0).astype(np.uint8)
H=F.H; OUT=f'{H}/big/HOST5'; os.makedirs(OUT,exist_ok=True); LB=json.load(open(f'{H}/out/BARE92.json')); FZ=json.load(open(f'{H}/out/S21_form.json')); t=time.time(); n=off=0; B=[]; ARM=(sys.argv[1] if len(sys.argv)>1 else 'ink,none,torn,even').split(','); MAX=float(sys.argv[2]) if len(sys.argv)>2 else 1e9
for j in [int(q) for q in np.random.default_rng(26).permutation(len(LB))]:          # by lot, so that an early stop leaves a fair part
    if time.process_time()>MAX: F.say(f'stopped at {MAX:.0f}s of processor'); break
    f=f'{OUT}/{j}.npz'
    if os.path.exists(f): continue
    z=np.load(f'{H}/big/HOST3/{j}.npz')
    if 'bad' in z.files: np.savez(f,bad=1); continue
    try:
        old=None; O=dict(C=z['C'],X=z['X'],win=z['win']); b_=[]
        for v in range(3):
            m=z[f'm{v}']; J=m[8:168,8:168]; O[f'm{v}']=np.pad(J,8)
            if J.sum()<256: O[f'm{v}'][:]=False; continue          # hardly in the inner square: this stroke teaches nothing
            h=C0.Host(LB,j,J,old); h.fine=h.fine if old is None else old.fine; old=h; assert (h.C==z['C']).all(),'another stack than film B was laid on'
            sd=11000+10*j+v; d=Q.plates(h,FZ['share'],FZ['top'],sd) if 'none' in ARM else None; Y={a:dict(ink=lambda:once(h,sd,False,FZ['rho']),none=lambda:h.made(d,-d[0].sum()/d[1].sum()),torn=lambda:once(h,sd,True,X.AIR),even=lambda:Q.evened(h))[a]() for a in ARM}
            for a,V in Y.items(): O[f'V{a}{v}']=V; O[f'Y{a}{v}']=FE.raw(V)[0].astype(np.float32)
            i=h.i; g=lambda V:float((V[4:14].astype(np.float32)-h.C[4:14])[:,8:168,8:168][:,J].sum(0).mean()); b_.append([g(Y[a]) for a in Y])
        np.savez(f+'.part.npz',**O); os.replace(f+'.part.npz',f); B.append(np.mean(b_,0)); n+=1
        if n%5==0: F.say(f'{n} patches (j {j}): grey added a px inside the outline: '+' '.join(f'{a} {q:+.1f}' for a,q in zip(ARM,np.mean(B,0)))+f'  {time.time()-t:.0f}s, {time.process_time():.0f}s of processor')
    except Exception as e: off+=1; F.say(f'patch {j}: {type(e).__name__} {str(e)[:90]}: left out'); np.savez(f,bad=1); off<4 or sys.exit('four patches left out: something is wrong')
F.say(f'DONE {n} patches  {time.time()-t:.0f}s, {time.process_time():.0f}s of processor')
