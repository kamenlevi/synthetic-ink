"""towin.py TAG .. : hands the windows of a made row to the engine (run/b211-TAG_win.npy), order real, ours, twin, none"""
import sys,glob,os,numpy as np; B='DISK/Prizes/SAMEINK/B211/'; O='LABS/sameink/run/'
for t in sys.argv[1:]: Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; ks=('real','ours','twin','none'); W=np.concatenate([np.concatenate([z[k] for z in Z]) for k in ks]); f=f'{O}b211-{t}_win'; np.save(f+'.t.npy',W); os.replace(f+'.t.npy',f+'.npy'); print(t,W.shape)
