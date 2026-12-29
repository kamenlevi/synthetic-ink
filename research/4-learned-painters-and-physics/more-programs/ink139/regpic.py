"""lab ink139 regpic.py: picture against picture. The 1.129 um surface volume (level 3) laid on the 9.362 um one by 'same relative place' (what a resize of the label does, counted from px index 0), and moved until the two scans' papyrus texture matches best. No ink, no label, no reader. Expected, filed: 8.79 minus the local rest of the old registration (cause.py). Controls: a planted move comes back; the picture turned by 180 degrees finds nothing."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from cause import *; import os
FP='LABS/first_painters/data/cgen5/pack'; sys.path.insert(0,'LABS/fine/code'); I=J('SV1_L3.json'); Z=np.load(P+'SV1_L3.npz'); st=json.load(open(FP+'/STORES.json'))['stores']; W={w['win']:w for w in json.load(open(FP+'/MANIFEST_V5.json'))['windows']}
def rows(f): A=np.load(f,mmap_mode='r'); off,sh=A.offset,A.shape[1:]; del A; n=int(np.prod(sh)); return lambda i: np.fromfile(f,np.uint8,n,offset=off+i*n).reshape(sh)
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s); bp=lambda a: G(a,2.)-G(a,10.)
R=24
def peak(a,b):
    """a: fixed (n,n); b: moving, larger by R each side; -> (dy,dx,ncc): the content of a at y is found in b at y+dy"""
    c=cv2.matchTemplate(b.astype(np.float32),a.astype(np.float32),cv2.TM_CCOEFF_NORMED); y,x=np.unravel_index(c.argmax(),c.shape); f=lambda m,z,p: 0 if m-2*z+p==0 else .5*(m-p)/(m-2*z+p)
    sy=f(c[y-1,x],c[y,x],c[y+1,x]) if 0<y<c.shape[0]-1 else 0; sx=f(c[y,x-1],c[y,x],c[y,x+1]) if 0<x<c.shape[1]-1 else 0; return y+sy-R,x+sx-R,float(c.max())
if __name__=='__main__':
    O={}; part=sys.argv[1]
    for s,v in ([] if part=='read' else [list(I.items())[int(q)] for q in part.split(',')]):
        w=v['win']; v9=rows(f'{FP}/sv_{st[w][0]}.npy')(st[w][1])[:,256:768,256:768].astype(np.float32); f1=Z[s].astype(np.float32); H1,W1=J(s+'/sv1.json')['shape'][1:]; H9,W9=J(s+'/sv9.json')['shape'][1:]; n=512; a0=R
        yy=((np.arange(n)+v['y0'])*H1/H9-3.5)/8-v['box'][0]; xx=((np.arange(n)+v['x0'])*W1/W9-3.5)/8-v['box'][2]; mx,my=np.meshgrid(xx.astype(np.float32),yy.astype(np.float32)); lay=lambda c: (57.5+(c-13.5)*9.362/2.258)
        def slab(z): k=lay(z); q=np.arange(max(0,int(k-3)),min(116,int(k+4))); return f1[q].mean(0) if len(q) else None
        best=[]                                  # depth first, on the middle layers' mean, then the move
        A={l:bp(v9[l]) for l in range(2,15,2)}; T={}
        for dz in (-3,-2,-1,0,1,2,3):
            for flip in ((0,1) if dz==0 else (0,)):          # layer order turned: tried at one depth
                r=[]
                for l in (4,6,8): m=slab((l+6 if not flip else 27-(l+6))+dz); m=bp(cv2.remap(m,mx,my,1,borderMode=cv2.BORDER_REPLICATE)); r.append(peak(A[l][2*R:-2*R,2*R:-2*R],m[R:-R,R:-R]))
                T[dz,flip]=np.mean(r,0)
        (dz,fl),b=max(T.items(),key=lambda t:t[1][2]); L=[]; sl=lambda l: bp(cv2.remap(slab((l+6 if not fl else 27-(l+6))+dz),mx,my,1,borderMode=cv2.BORDER_REPLICATE)); S=np.mean([sl(l) for l in (4,6,8)],0); F=np.mean([A[l] for l in (4,6,8)],0)
        loc=[]
        for y in range(48,n-48-127,72):
            for x in range(48,n-48-127,72): loc.append((y+64,x+64,*peak(F[y:y+128,x:x+128],S[y-R:y+128+R,x-R:x+128+R])))
        loc=np.array(loc); al0=peak(F[2*R:-2*R,2*R:-2*R],S[R:-R,R:-R]); g=loc[(loc[:,4]>.4)&(abs(loc[:,2:4]-np.array(al0[:2])).max(1)<4)]; ctl=peak(F[2*R:-2*R,2*R:-2*R][::-1,::-1],S[R:-R,R:-R]); pl=np.roll(S,(3,-5),(0,1)); pt=peak(F[2*R:-2*R,2*R:-2*R],pl[R:-R,R:-R]); al=peak(F[2*R:-2*R,2*R:-2*R],S[R:-R,R:-R])
        D=field(s); q=lambda y,x: D['D1'][int(round((v['y0']+y)/20)),int(round((v['x0']+x)/20))]; pr=np.array([q(y,x) for y,x in g[:,:2]]) if len(g) else np.zeros((0,3)); e=np.c_[8.79-pr[:,0],8.79-pr[:,1]]; r=g[:,2:4]-e if len(g) else np.zeros((0,2))
        O[s]=dict(win=w,depth=int(dz),flip=int(fl),all=al,blocks=len(g),expect=np.nanmedian(e,0).tolist(),got=np.median(g[:,2:4],0).tolist() if len(g) else None,rest_sd=np.nanstd(r,0).tolist(),raw_sd=np.std(g[:,2:4],0).tolist() if len(g) else None,normal=float(np.nanmedian(pr[:,2])) if len(g) else None,turned=ctl,planted=[pt[0]-al[0],pt[1]-al[1]])
        o=O[s]; print(s,'depth',dz,'flip',fl,'ncc %.2f'%al[2],'| got (%.2f, %.2f)'%al[:2],'blocks',len(g),np.round(o['got'],2) if len(g) else '','expected',np.round(o['expect'],2),'| spread of blocks',np.round(o['raw_sd'],2) if len(g) else '','after local prediction',np.round(o['rest_sd'],2),'normal',np.round(o['normal'],2) if len(g) else '','| turned ncc %.2f'%ctl[2],'planted (3,-5) ->',np.round(o['planted'],2),flush=True)
        json.dump(O[s],open(f'LABS/ink139/out/regpic_{s}.json','w'),default=float)
    if part=='read':
        O={s:json.load(open(f'LABS/ink139/out/regpic_{s}.json')) for s in I}
        json.dump(O,open('LABS/ink139/out/REGPIC.json','w'),indent=1,default=float); a=np.array([o['got'] for o in O.values() if o['blocks']>=6]); e=np.array([o['expect'] for o in O.values() if o['blocks']>=6]); print('pieces',len(a),'got mean',a.mean(0).round(2),'sd',a.std(0,ddof=1).round(2),'| got - expected',(a-e).mean(0).round(2),'sd',(a-e).std(0,ddof=1).round(2))
