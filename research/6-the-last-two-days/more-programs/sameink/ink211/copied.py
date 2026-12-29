"""copied.py TAG .. : how much of a made window is voxel for voxel the picture of its main piece at home (the checker's question): of the whole window, of the px that are scored; and how alike the rest is"""
import sys,glob,numpy as np,cv2; B='DISK/Prizes/SAMEINK/B211/'
for t in sys.argv[1:]:
    Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; w=[];s=[];c=[]
    for z in Z:
        for k in range(len(z['mask'])): d=np.abs(z['ours'][k].astype(int)-z['real'][k].astype(int)).max(0)<=2; m=z['mask'][k]; w.append(d.mean()); s.append(d[m].mean()); a,b=z['ours'][k][:,m].astype(float),z['real'][k][:,m].astype(float); c.append(np.corrcoef((a-a.mean(1,keepdims=True)).ravel(),(b-b.mean(1,keepdims=True)).ravel())[0,1])
    print(t,len(w),'same picture: of the window',round(float(np.mean(w)),2),'of the scored ink px',round(float(np.mean(s)),2),'| likeness of the ink px with home',round(float(np.mean(c)),2))
