"""gaps0_view.py: nine open windows' outlines (labels only, no scan) with the ends the finder sees -> scratch picture"""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,cv2,rd,gaps1 as G
H=G.H; O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); r=np.random.default_rng(3); c=[i for i in range(len(O)) if O[i][7]>.05]; pick=r.permutation(c)[:9]; T=[]; W=[];N=[]
for i in pick:
    lab=np.asarray(rd.win(f'{G.A}/y139{O[i][5]}/b0.npy',O[i][6])); E,st,l=G.ends(lab==1); im=np.where(lab==1,255,np.where(lab==0,60,120)).astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    for e in E: a=np.array(e['tip'])[::-1]; b=a+np.array(e['dir'])[::-1]*40; cv2.circle(im,tuple(int(v) for v in a),9,(0,0,255),3); cv2.line(im,tuple(int(v) for v in a),tuple(int(v) for v in b),(0,0,255),3); W.append(e['w']*G.PX)
    q=np.unique(lab); N.append((int(i),q.tolist(),len(E),int(l.max()))); T.append(cv2.resize(im,(340,340),interpolation=cv2.INTER_AREA))
cv2.imwrite('TMP',np.vstack([np.hstack(T[k:k+3]) for k in (0,3,6)])); print(N); print('stroke widths at ends, mm:',np.percentile(W,(10,50,90)).round(2) if W else None)
