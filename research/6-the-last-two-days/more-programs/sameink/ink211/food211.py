"""food211.py PLACE : food for the small readers of the test page 3.3, one teaching place at a time (PLACE_A or PLACE_B); nothing of the other place is opened for the made food.
 own   = the place's real strokes at home (1 ink, 0 bare, 255 unknown, as the packs label them)
 made  = ONE mixed food, named before any count: 'full' of lay7.py, real ink moved and added to, on the fitted papyrus of ground0211; per stroke its bare twin with the same outline, so that a seam never tells ink from bare. Ink = 2 px or more inside, a ring of 20 px outside is unknown (the ink reaches some 10 to 15 px beyond its label, at home the packs leave 26 px open), papyrus beyond it bare
 other = the real strokes of 0139, 0009B, 0841 of today's lessons (T_real, T_more of the test page: no closed name, no judging window)
 -> run/F211_PLACE_KIND.npz x uint8 [n,16,128,128], y ; sources of every made stroke beside it. The judge = real crops at home of the OTHER place (kind 'own' of that place)."""
import sys,glob; sys.path[:0]=['LABS/sameink/ink211']; import lay3 as L,numpy as np,cv2; from scipy import ndimage as nd; pl=sys.argv[1]; O='LABS/sameink/run/'; assert pl in ('PLACE_A','PLACE_B')
D=L.Donors(pl); assert all(str(p).startswith(pl) for p in D.z['place'][D.who]); c=np.s_[16:144,16:144]; X=[];Y=[];W=[]
for i in D.who: R=np.asarray(D.R[i])[c]; X.append(np.asarray(D.V[i])[:16][(slice(None),)+c]); Y.append(np.where(R==1,1,np.where(R==2,0,255)).astype(np.uint8)); W.append(D.z['win'][i])
np.savez(O+f'F211_{pl}_own.npz',x=np.stack(X),y=np.stack(Y),win=np.array(W),piece=D.z['piece'][D.who]); print(pl,'own',len(X))
X=[];Y=[];S=[]
for f in sorted(glob.glob(f'{L.B}food_{pl}_*_[0-9].npz')):
    z=np.load(f); assert all(str(p).startswith(pl) for p in z['place'])
    for k in range(len(z['mask'])):
        m=z['mask'][k]; di,do=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)
        for kind,v in (('ours',1),('twin',0)): V=z[kind][k]; y=np.where(di>=2,v,np.where(do<=20,255,0)).astype(np.uint8); y=np.where((V>0).all(0),y,255).astype(np.uint8); X.append(V); Y.append(y); S.append(f'{kind} | '+str(z['sources'][k]))
if X: np.savez(O+f'F211_{pl}_made.npz',x=np.stack(X),y=np.stack(Y),sources=np.array(S)); print(pl,'made',len(X),'ink share',round(float((np.stack(Y)==1).mean()),3))
