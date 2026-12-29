"""parts.py TAG .. : the net's answer on the untouched main piece, on the pieces added to it, and at the main piece's same px at home"""
import sys,glob; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,numpy as np,cv2; from scipy.stats import rankdata; D=L.Donors('PLACE_A'); O='LABS/sameink/run/b211-'
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
for t in sys.argv[1:]:
    Z=[np.load(f) for f in sorted(glob.glob(f'{L.B}{t}_[0-9].npz'))]; m=np.concatenate([z['mask'] for z in Z]); I=np.concatenate([z['info'] for z in Z])[:,0]; n=len(m); y=np.load(f'{O}{t}_out.npy').reshape(4,n,96,96); A=dict(main=[],added=[],home=[],rest=[]); sh=[]
    c=np.s_[32:128,32:128]
    for k in range(n):
        R=np.asarray(D.R[I[k]]); ij=(cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8))>0)[c]; mm=m[k][16:112,16:112]; q=mm&ij; a=mm&~ij; A['main'].append(y[1][k][q]); A['added'].append(y[1][k][a]); A['home'].append(y[0][k][q]); A['rest'].append(y[0][k][(R==1)[c]&~q]); sh.append(q.sum()/max(1,mm.sum()))
    no=np.concatenate([y[3][k][m[k][16:112,16:112]] for k in range(n)])[::5]; print(t,'share of the stroke that is the main piece',round(float(np.mean(sh)),2),{k:(round(float(auc(np.concatenate(v)[::5],no)),3),round(float(np.mean(np.concatenate(v))),2)) for k,v in A.items()},'no ink',round(float(no.mean()),2))
