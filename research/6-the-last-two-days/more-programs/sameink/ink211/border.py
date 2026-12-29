"""border.py : stored answers of the two counted looks only, nothing asked anew. Where do our strokes teach worse? Ink against bare papyrus by its distance from the ink: right beside it (8 to 20 px) and further off. In all made foods so far no bare px nearer than 20 px carried a label (pack211b.py, ring 20); at home they do from 8 px on."""
import numpy as np,cv2; from scipy.stats import rankdata; R='LABS/sameink/run/'; auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b])); BN=((8,12),(12,20),(20,32),(32,200))
for pre,foods,J in (('F',('own','ownv','made'),('own_PLACE_B','own_PLACE_C')),('G',('own','ownv','syn90'),('own_PLACE_D',))):
    Z=[np.load(f'{R}R211_{j}.npz') for j in J]; y=np.concatenate([z['y'] for z in Z]); d=np.stack([cv2.distanceTransform((q!=1).astype(np.uint8),cv2.DIST_L2,5) for q in y]); o={}
    print(' + '.join(J),'| share of the bare px by distance from the ink:',[round(float(((y==0)&(d>=a)&(d<b)).sum()/(y==0).sum()),2) for a,b in BN])
    for f in foods:
        P=np.mean([np.concatenate([np.load(f'{R}A211_{pre}{f}_{j}_{s}.npy').astype(np.float32) for j in J]) for s in (1,2,3,4,5)],0); ink=P[y==1][::7]; o[f]=[auc(ink,P[y==0][::7])]+[auc(ink,P[(y==0)&(d>=a)&(d<b)][::5]) for a,b in BN]; print(f'  {f:6s} all {o[f][0]:.3f} |',' | '.join(f'{a}-{b if b<200 else "":}px {v:.3f}' for (a,b),v in zip(BN,o[f][1:])))
    k=foods[2]; print('  ours less own:',[round(a-b,3) for a,b in zip(o[k],o['own'])],'less own varied:',[round(a-b,3) for a,b in zip(o[k],o['ownv'])])
