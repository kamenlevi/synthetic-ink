"""trans2.py N: WHICH part of real ink's skin makes the winner's net say ink? The difference 'real inked skin less the target's own bare skin' in face coordinates is laid on the bare target in parts: only its slow part (Gauss 3 px and wider), only its fine part, only under 1.2 px fine; only outside the face, only inside; the slow part as one flat number a depth (the stroke's mean). -> big/TRANS2"""
import sys; exec(open('LABS/inkphysics/code/transplant.py').read().split("t=time.time()\nfor j")[0]); out=f'{H}/big/TRANS2'; os.makedirs(out,exist_ok=True)
def part(T,ft,A,fa,m,u0,u1,how):
    l=np.arange(17)[:,None,None]; u=ft[None]-l; z=np.clip(fa[None]-u,0,15.999); k=z.astype(int); y,x=np.indices(m.shape); B=A[k,y,x]*(1-z+k)+A[k+1,y,x]*(z-k); w=1/(1+np.exp(-(u-u0)/.25))/(1+np.exp((u-u1)/.25)); D=(B-T)
    # slow and fine are taken in face coordinates: at equal depth, not at equal layer
    U=np.arange(-3,6.01,.5); z2=np.clip(ft[None]-U[:,None,None],0,15.999); k2=z2.astype(int); F=D[k2,y,x]*(1-z2+k2)+D[k2+1,y,x]*(z2-k2); mm=(m>.5).astype(np.float32); g=lambda s:np.stack([ndi.gaussian_filter(q*mm,s)/(ndi.gaussian_filter(mm,s)+1e-3) for q in F])
    G={'all':F,'slow':g(3.),'fine':F-g(3.),'finest':F-g(1.2),'mean':np.broadcast_to(((F*mm).sum((1,2))/mm.sum())[:,None,None],F.shape)}[how]; zz=np.clip((u+3)/.5,0,len(U)-1.001); k3=zz.astype(int); E=G[k3,y[None],x[None]]*(1-zz+k3)+G[k3+1,y[None],x[None]]*(zz-k3); return np.clip(np.rint(T+w*m[None]*E),1,255)
t=time.time()
for j in range(int(sys.argv[1])):
    f=f'{out}/{j}.npz'
    if os.path.exists(f): continue
    I,li,fi,ai=place('ink'); T,_,ft,at=place('bare'); B,_,fb,ab=place('bare'); m=ndi.gaussian_filter((li==1).astype(np.float32),2); q=(li==1)[32:128,32:128]; o=dict(m=q); s=[]
    for nm,(h,a,b) in {'all':('all',-2.,2.5),'slow':('slow',-2.,2.5),'fine':('fine',-2.,2.5),'finest':('finest',-2.,2.5),'mean':('mean',-2.,2.5),'outside':('all',-2.,.2),'inside':('all',.2,2.5)}.items(): o[nm]=ask(part(T,ft,I,fi,m,a,b,h)); s.append(f'{nm} {o[nm][q].mean():+.2f}')
    o['bare']=ask(T); o['bfine']=ask(part(T,ft,B,fb,m,-2.,2.5,'fine')); np.savez(f,**o); print(j,ai,f'bare {o["bare"][q].mean():+.2f} | '+' | '.join(s)+f' | control: bare fine {o["bfine"][q].mean():+.2f}',f'{time.time()-t:.0f}s',flush=True)
