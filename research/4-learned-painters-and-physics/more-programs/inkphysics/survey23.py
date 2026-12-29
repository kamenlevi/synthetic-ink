"""survey23.py: only places and labels of OPEN windows of 0139 on windings the final net never learned: how many squares of 18 x 18 cells (288 px) are bare, how many hold letters; and which stored answers of the final net on 0139 other labs keep."""
import json,os,sys,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,rd,feats as FE,time; H='LABS/inkphysics'; LE={16,17,28,29,35,39,40,41,43,44,45,46}; WD=json.load(open(f'{H}/out/WIND.json')); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; t=time.time(); n=dict(win=0,bare=0,ink=0); W=set(); sw=np.lib.stride_tricks.sliding_window_view
for a,i in [('y',i) for i in range(len(O)) if os.path.exists(f'{H}/big/L_a/{i}.npz')]+[('u',j) for j in range(len(U)) if U[j][0] not in shut]:
    wd=WD[O[i][0]] if a=='y' else U[i][2]
    if wd in LE: continue
    if a=='y': z=np.load(f'{H}/big/L_a/{i}.npz'); I,J,ok=z['I'],z['J'],z['n']>.9
    else: I,J=FE.cells(rd.win('DISK/Prizes/atra9/new139up/b0.npy',U[i][0])); ok=np.load(f'{H}/big/U/{i}.npz')['n']>.9
    ink=(I>.6)&(I+J>.9)&ok; bare=(J>.9)&(I<.02)&ok; b=sw(bare,(18,18)).mean((2,3)); k=sw(ink,(18,18)).sum((2,3)); any_=sw(I>.02,(18,18)).any((2,3)); n['win']+=1; W.add(wd); n['bare']+=int(((b>=.95)&~any_)[1:-1:9,1:-1:9].sum()); n['ink']+=int(((k>=15)&(b>=.3))[1:-1:9,1:-1:9].sum())
print(n,'windings',sorted(W),f'{time.time()-t:.0f}s')
for d in ('DISK/Prizes/faint','DISK/Prizes/OWNINK','DISK/Prizes/OWNINK/look','LABS/mark'):
    for f in sorted(glob.glob(d+'/*.npz'))[:60]:
        try: z=np.load(f); print(os.path.basename(d),os.path.basename(f),{k:z[k].shape for k in z.files if k in ('p','w','y','x','m','win','at')})
        except Exception as e: pass
