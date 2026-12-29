import sys, time, numpy as np, cv2; sys.path.insert(0,'LABS/ownink/maker7'); import maker7 as M, test7 as T
H=np.load('DISK/Prizes/OWNINK/NT3/twin_low.npy',mmap_mode='r'); g=np.random.default_rng(4); R=[]; b=M.bank(); us=set(); t0=time.process_time(); n=0
for i in (5,40,90,150):
    V=np.pad(np.asarray(H[i]),((0,0),(24,24),(24,24)),mode='reflect'); o=T.outline(g)
    while not 1000<o.sum()<2600: o=T.outline(g)
    row=[V]; ls=[o]
    for bk,rl,tw in (('teach','0139',0),('teach','0139',1),('teach','0009B',0),('teach','0841',0),('kept','0139',0),('kept','0009B',1)):
        W,l,inf=M.lay(V,o,1.,'A',np.random.default_rng(i),twin=bool(tw),bank=bk,roll=rl); d=inf['donor']; assert d<0 or (b['bank'][d]==bk and b['roll'][d]==rl),(d,bk,rl); row.append(W); ls.append(l); n+=1; print(bk,rl,tw,inf)
    a=[]
    for W,l in zip(row,ls): x=np.clip((W[6:10].astype(float).mean(0)-20)*1.6,0,255).astype(np.uint8); x=cv2.cvtColor(cv2.resize(x,None,fx=2,fy=2),cv2.COLOR_GRAY2BGR); m=cv2.resize(l.astype(np.uint8),None,fx=2,fy=2,interpolation=0); cv2.drawContours(x,cv2.findContours(m,0,1)[0],-1,(0,160,255),1); a.append(x)
    R.append(np.hstack(a))
print('s a laying',(time.process_time()-t0)/n); cv2.imwrite('TMP',np.vstack(R)[:, :])
