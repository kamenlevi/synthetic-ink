"""make.py K N NAME [variant ..]: for the open half's windows, LAYOUT's 42 numbers a cell of the window as it is, and of the same window with calculated ink on its BARE papyrus. -> big/L_NAME/<i>.npz
variant = NAME of VAR below. Labels are read only to know what is bare (paint) and, for the other arm, what is ink."""
import sys,os,time,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,feats as FE,ink,strokes as ST
VAR={'std':{},'thick3':dict(mass=75.),'half':dict(mass=12.5),'even':dict(vary=0.),'flat':dict(K=(('c',0.),)),'nophase':dict(K=(('c',0.),('db',0.),('true',0.))),'blur2':dict(K=(('sb',2.2),)),'wrongside':dict(side=-1,mid=8.5)}
def windows(half='open'): return json.load(open(f'{P.H}/out/OPEN_WINDOWS.json')) if half=='open' else json.load(open(f'{P.H}/out/LIST_378.json'))
if __name__=='__main__':
    k,n,name=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; todo=sys.argv[4:] or ['std']; out=f'{P.H}/big/L_{name}'; os.makedirs(out,exist_ok=True); W=windows(); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; t=time.time()
    for i in range(k,len(W),n):
        f=f'{out}/{i}.npz'
        if os.path.exists(f): continue
        r=W[i]; V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); rng=np.random.default_rng([7,i]); X,nn=FE.raw(V); I,J=FE.cells(b); free=(b==0)&(V.min(0)>0); m,ns=ST.lay(free,rng,want=.05*1024*1024); o=dict(X=X.astype(np.float32),n=nn.astype(np.float32),I=I.astype(np.float32),J=J.astype(np.float32),m=np.packbits(m),ns=ns)
        for q in todo:
            d,M,fc=ink.change(V,m,VAR[q],seed=i); Q=np.where(V>0,np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)),0).astype(np.uint8); Y,_=FE.raw(Q); o['Y_'+q]=Y.astype(np.float32); h=M.reshape(64,16,64,16).mean((1,3)); o['M_'+q]=h.astype(np.float32); o['near']=(ST.cv2.dilate(m.astype(np.uint8),np.ones((33,33),np.uint8)).reshape(64,16,64,16).max((1,3))>0); o['full']=m.reshape(64,16,64,16).mean((1,3)).astype(np.float32)
        np.savez(f+'.part.npz',**o); os.replace(f+'.part.npz',f)
        if (i-k)//n%10==0: print(i,ns,'strokes',f'{time.time()-t:.0f}s',flush=True)
    print('DONE',k,f'{time.time()-t:.0f}s')
