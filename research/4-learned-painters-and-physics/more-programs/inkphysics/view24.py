"""view24.py : A LOOK BY EYE, no word: what do the strokes look like in the 2.4 um scan whose skin is loud to the net on every host, and those whose skin is silent? For each stroke, levelled on the slow height of its own sheet: matter 0-8 um under the level, 8-16 um under it, and the coarse scan 1 to 2 px under the face; the outline of the ink is drawn. -> out/view24_loud.png, out/view24_silent.png"""
import sys,json,os; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,skin22 as S,mach as M; from scipy import ndimage as ndi; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Q=S.places(); L=json.load(open('out/LOUD24.json'))['real skin']; loud={}; [loud.setdefault(int(r[0]),[]).append(r[2]) for r in L]; o=sorted(loud,key=lambda i:-np.mean(loud[i])); PX,LP=S.PX,S.LP; have=[i for i in o if os.path.exists(M.pf(Q[i]))]; print('strokes, loudest first:',[(i,round(float(np.mean(loud[i])),2),i in have) for i in o],flush=True)
def maps(i):
    p=S.Patch(Q[i]); m=p.mask(S.outline(Q[i])); c=54.; E=S.shift(p.R,p.lvl-c); lay=lambda a,b:E[int(round(c-b/PX)):int(round(c-a/PX))+1].mean(0); f=F.flat(p.C[:,8:168,8:168])[0]; f=np.pad(f,8,mode='edge'); co=F.cubic(p.C.astype(np.float32),(f[None]-np.array([1.,2.])[:,None,None]).astype(np.float32)).mean(0); cm=S.outline(Q[i]); return lay(0,8),lay(8,16),m,co,cm,p.ok
for name,sel in (('loud',have[:6]),('silent',have[-6:])):
    fig,ax=plt.subplots(3,len(sel),figsize=(4*len(sel),12.3))
    for k,i in enumerate(sel):
        a,b,m,co,cm,ok=maps(i); 
        for r,(im,mk,vm) in enumerate(((a,m,(60,135)),(b,m,(60,135)),(co,cm,(np.percentile(co,2),np.percentile(co,98))))): x=ax[r,k]; x.imshow(im,cmap='gray',vmin=vm[0],vmax=vm[1]); x.contour(mk,[.5],colors='orange',linewidths=.8); x.set_xticks([]); x.set_yticks([])
        ax[0,k].set_title(f'stroke {i}, winding {F.WD[Q[i][0]]}: {np.mean(loud[i]):+.2f}',fontsize=13); print(name,i,'done',flush=True)
    for r,t in enumerate(('matter 0-8 um under the level','8-16 um under it','coarse scan, 1-2 px under the face')): ax[r,0].set_ylabel(t,fontsize=12)
    plt.tight_layout(); plt.savefig(f'out/view24_{name}.png',dpi=62); plt.close()
