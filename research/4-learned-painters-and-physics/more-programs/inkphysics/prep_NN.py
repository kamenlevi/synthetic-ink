"""prep_NN.py K N: SCAN ONLY, no label file is opened: for the NN shut windows (copied scan layers big/XNN.npy) the 42 numbers (big/UNN/<j>.npz) and free.py's ten numbers of the face (big/FREE/sNN_<j>.npz)."""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,pub,rd,face2 as F2; H=pub.H; c=lambda a:a.reshape(64,8,64,8).mean((1,3)); thr=78.
def free(v):
    hole=(v==0).any(0).reshape(512,2,512,2).any((1,3)); u=v.reshape(17,512,2,512,2).mean((2,4),dtype=np.float32); u[:,hole]=0; fc,dp=F2.half(u,thr,blur=(.5,.9,.9)); bk,_=F2.half(u,thr,side=-1,blur=(.5,.9,.9)); ok=np.isfinite(fc); s=c(ok*1.)+1e-3; m=lambda a:c(np.where(ok,np.nan_to_num(a),0))/s; y,x=np.indices(fc.shape); at=lambda z:(lambda z,i_:u[i_,y,x]*(1-z+i_)+u[i_+1,y,x]*(z-i_))(*(lambda z:(z,z.astype(int)))(np.clip(z,0,15.999))); g=np.where(ok,fc,0); b=m(fc); o2=ok&np.isfinite(bk)&(fc>bk)
    return np.stack([s,b,m(dp),m(at(g+3)),m(at(g-2.5)),np.sqrt(np.maximum(m(fc**2)-b*b,0)),c(np.where(o2,fc-np.nan_to_num(bk),0))/(c(o2*1.)+1e-3),m((at(g+2)+at(g+3)+at(g+4))/3),m((at(g-1)+at(g-2)+at(g-3)+at(g-4))/4),m((dp>25)*1.)],-1)
if __name__=='__main__':
    k,n=int(sys.argv[1]),int(sys.argv[2]); os.makedirs(f'{H}/big/UNN',exist_ok=True)
    if k==0: import json; r=json.load(open(f'{H}/out/OPEN_WINDOWS.json'))[0]; q=free(rd.win(f'DISK/Prizes/atra9/y139{r[5]}/v.npy',r[6])); w=np.load(f'{H}/big/FREE/0139_y139{r[5]}_{r[6]}.npz')['G']; print('same as free.py on an open window:',float(np.abs(q-w).max()))
    for j in range(k,NN,n):
        f,g=f'{H}/big/UNN/{j}.npz',f'{H}/big/FREE/sNN_{j}.npz'; v=None
        if not os.path.exists(f): v=rd.win(f'{H}/big/XNN.npy',j); X,nn=FE.raw(v); np.savez(f,X=X.astype(np.float32),n=nn.astype(np.float32))
        if not os.path.exists(g): v=rd.win(f'{H}/big/XNN.npy',j) if v is None else v; np.savez(g,G=free(v).astype(np.float32),pk='sNN',i=j)
    print('DONE',k)
