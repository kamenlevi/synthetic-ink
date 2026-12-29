"""hand11.py TAG .. : only the painted windows and their controls go to the engine (real ink and untouched papyrus are the same in every row and were answered once, row a_base)"""
import sys,glob,os,numpy as np; B='DISK/Prizes/SAMEINK/B139T/'; O='LABS/sameink/run/b13T-'
for t in sys.argv[1:]: Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; W=np.concatenate([np.concatenate([z[k] for z in Z]) for k in ('ours','twin')]); np.save(f'{O}{t}_win.t.npy',W); os.replace(f'{O}{t}_win.t.npy',f'{O}{t}_win.npy'); print(t,len(W)//2,'strokes handed over',flush=True)
