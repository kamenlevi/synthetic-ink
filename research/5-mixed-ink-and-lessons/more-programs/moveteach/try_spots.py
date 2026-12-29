import sys, time; sys.path.insert(0,'LABS/loop0211/code'); import own as O, numpy as np, cv2, json
cv2.setNumThreads(1); E=O.letters(); st=json.load(open(f'{O.KIT}/STORES.json'))['stores']; R={k:O.rows(f'{O.KIT}/{k}_0.npy') for k in ('pap','t')}; mm=np.load(f'{O.KIT}/sv_0.npy',mmap_mode='r'); allow=O.bare_rule(); G=O.G
P=O.picks(E)[511]; wins=sorted(set(E['win'])); B={}; CC={}; t0=time.time()
for w in wins:
    i=st[w][1]; p=np.unpackbits(R['pap'](i),axis=-1).astype(bool); t=R['t'](i); b=allow(t,p); B[w]=cv2.resize(b.astype(np.float32),(256,256),interpolation=cv2.INTER_AREA); CC[w]=np.pad(cv2.connectedComponents((t>=128).astype(np.uint8),connectivity=8)[1],G)
print('windows',len(wins),f'{time.time()-t0:.0f} s','bare share',np.round(np.percentile([b.mean() for b in B.values()],[0,25,50,75,100]),2)); t0=time.time(); n=[]; dist=[]
for k in P['S50']:
    y,x=E['yx'][k]+G; C=CC[E['win'][k]]; c=C[y,x]; K=C[y-120:y+120,x-120:x+120]==c; D=cv2.dilate(K.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); d=cv2.resize(D.astype(np.float32),(60,60),interpolation=cv2.INTER_AREA); tot=d.sum(); q=0; cells=0
    for w in sorted(set(E['win'][P['S50']])):
        if w==E['win'][k]: continue
        m=cv2.matchTemplate(B[w],d,cv2.TM_CCORR)/tot; g=m>=.95; q+=g.sum(); cells+=cv2.resize(g.astype(np.uint8),(14,14),interpolation=cv2.INTER_AREA if 0 else cv2.INTER_NEAREST).sum()
    n.append(q); dist.append((K.sum(),cells))
print(f'{time.time()-t0:.0f} s'); o=np.argsort(n); print('candidates per letter (4 px grid), sorted:',np.array(n)[o].tolist()); print('ink px of cut',np.array(dist)[o,0].tolist()); print('64 px cells',np.array(dist)[o,1].tolist())
