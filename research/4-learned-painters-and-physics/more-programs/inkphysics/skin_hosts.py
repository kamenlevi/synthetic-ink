"""skin_hosts.py NET OUT HOSTS|K/N: made strokes with the LEARNED skin on bare host patches. The outer skin of the whole patch is drawn anew twice with the same chance: with 'ink' inside the stroke, and nowhere (the bare twin). Both go through the scan's response as a change of the real fine scan and are added to the real coarse stack -> big/<OUT>/<j>.npz, same form as big/HOST (C = the twin). Also stored: C0 = the untouched coarse stack."""
import sys,os,json,time,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,skin as SK,mach as M,patch as P,surf as SF; from scipy import ndimage as ndi
torch.set_num_threads(1); H=P.H; net,out=sys.argv[1],sys.argv[2]; L=json.load(open(f'{H}/out/BARE92.json')); J=range(int(sys.argv[3].split('/')[0]),len(L),int(sys.argv[3].split('/')[1])) if '/' in sys.argv[3] else [int(k) for k in sys.argv[3].split(',')]; n=SK.Net(); n.load_state_dict(torch.load(f'{H}/big/SKIN/net_{net}.pt',weights_only=False)['n']); n.eval(); os.makedirs(f'{H}/big/{out}',exist_ok=True); t=time.time(); FEAT='nofeat' not in sys.argv
if FEAT: import feats as FE
for j in J:
    f=f'{H}/big/{out}/{j}.npz'; g=f'{H}/big/HOST/{j}.npz'
    if os.path.exists(f) or not os.path.exists(g): continue
    z=np.load(g)
    if 'bad' in z.files: np.savez(f,bad=1); continue
    d=np.load(M.pf(L[j])); F=d['F2']; h,w=F.shape[1]//4*4,F.shape[2]//4*4; V=SF.binned(F[:,:h,:w].astype(np.float32)); sh=z['sh'][:3]; top,bot=SF.faces(V,68.,54.-sh[0]*9.362/2.399); ok=np.isfinite(bot)&(bot<V.shape[0]-10)&(top>4); fs=SK.smoothface(bot,ok); A=SK.two(SK.read(V,fs,SK.US)); D=(SK.two(SK.read(V,fs,SK.UD))-SK.SM)/SK.SS; f2=SK.two2(fs); o2=ndi.gaussian_filter((SK.two2(ok*1.)>.7).astype(np.float32),1.); yy,xx=(np.clip(np.round(P.f2c(np.arange(s)*4+1.5+d['F2at'][a],'F2')-sh[a+1]-d['at'][a]).astype(int),0,175) for a,s in ((0,h//4),(1,w//4))); C=z['C']
    def stack(ink,seed): S=SK.draw(n,D,ink,seed); dC=SK.coarse(SK.lay(S-A,f2,len(V))*o2[None],d['at'],d['F2at'],sh); return np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.uint8)
    q=dict(C0=C,win=z['win'],sh=z['sh']); none=np.zeros(f2.shape,np.float32)
    for v in range(3):
        m=z[f'm{v}']; ink=ndi.gaussian_filter(m[np.ix_(yy,xx)].astype(np.float32),.6); q[f'm{v}'],q[f'share{v}'],q[f'V{v}']=m,1.,stack(ink,1000*j+v); q[f'T{v}']=stack(none,1000*j+v)
        if FEAT: q[f'Y{v}']=FE.raw(q[f'V{v}'])[0].astype(np.float32); q[f'XT{v}']=FE.raw(q[f'T{v}'])[0].astype(np.float32)
    q['C']=q['T0']
    if FEAT: q['X']=q['XT0']
    np.savez(f+'.part.npz',**q); os.replace(f+'.part.npz',f); print(j,f'{time.time()-t:.0f}s',flush=True)
