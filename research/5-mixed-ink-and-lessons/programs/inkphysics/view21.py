"""view21.py [answers]: the pack of the test page to the eye: for five places (one a winding) the plane 1 px under the found face of the untouched host, for each arm in the same grey window; orange = outline of the stroke. With 'answers' (only after out/S21_WORD.json stands) the net's log odds beneath. -> out/view21.png"""
import sys,json,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,cv2,form3 as F,choose10 as C0; from scipy import ndimage as ndi
H=F.H; ans=len(sys.argv)>1; assert not ans or os.path.exists(f'{H}/out/S21_WORD.json'); v=np.load(f'{H}/big/S21_PACK.npz')['v']; k=np.load(f'{H}/big/S21_AT.npz')['k']; L=json.load(open(f'{H}/out/S21_FINAL.json')); Ms,_,_=C0.outlines(); A=((-1,'untouched'),(0,'CALCULATED INK'),(6,'same plates, no ink'),(14,'same plates torn out'),(15,'bare, made even'),(9,'cracknet120'),(1,'my old film'),(2,"real strokes' pattern")); Z=3; rows=[]; seen=set()
if ans: p=np.load(f'{H}/big/S21_ANE.npz')['p']; p=np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
for n in np.unique(k[:,0]):
    j=np.flatnonzero(k[:,0]==n); w=L[k[j[0],1]][7]
    if w in seen: continue
    seen.add(w); V={int(k[i,3]):v[i].astype(np.float32) for i in j}; m=Ms[k[j[0],2]]; f=np.asarray(F.flat(V[-1])[0],np.float32); f=np.where(np.isfinite(f),f,np.nanmedian(f)); f=ndi.gaussian_filter(f,1.); z=np.clip(f-1,0,14.99); a,b=np.indices(z.shape); q=z.astype(int); sl=lambda V_:V_[q,a,b]*(1-z+q)+V_[q+1,a,b]*(z-q); lo,hi=np.percentile(sl(V[-1]),(1,99.5)); out=[]
    c=np.zeros((128,128),np.uint8); c[:]=m[16:144,16:144]
    for arm,nm in A:
        im=cv2.resize(np.clip((sl(V[arm])-lo)/(hi-lo)*255,0,255).astype(np.uint8)[16:112,16:112],(96*Z,96*Z),interpolation=cv2.INTER_CUBIC); im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR); cl,_=cv2.findContours(cv2.resize(c[16:112,16:112],(96*Z,96*Z),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cl,-1,(0,150,255),1)
        if ans: g=p[j[[int(k[i,3])==arm for i in j]][0]]; g=cv2.applyColorMap(cv2.resize(np.clip((g+4)/8*255,0,255).astype(np.uint8),(96*Z,96*Z),interpolation=cv2.INTER_CUBIC),cv2.COLORMAP_VIRIDIS); cv2.drawContours(g,cl,-1,(255,255,255),1); im=np.vstack([im,g])
        if not rows: cv2.putText(im,nm,(5,14),0,.45,(0,255,255),1)
        out.append(np.pad(im,((2,2),(2,2),(0,0)),constant_values=70))
    print(w,n,L[k[j[0],1]][5:7],m.shape,flush=True); rows.append(np.hstack(out))
cv2.imwrite(f'{H}/out/view21{"_answers" if ans else ""}.png',np.vstack(rows)); print(np.vstack(rows).shape)
