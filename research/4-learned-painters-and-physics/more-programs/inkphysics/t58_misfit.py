"""t58_misfit.py: DOES THE FINE HEIGHT OF AN INKED SURFACE FOLLOW THE FIBRES BENEATH LESS THAN BARE PAPYRUS DOES? (lab mark's open question, net-free.) 28 patches of PHerc 0139, open half, real strokes, the 2.4 um scan and the coarse scan of the same place. h = height of the written face, G(d) = grey on the smoothed face let down by d um: what lies beneath. Likeness (correlation) of h with G(d), by wave band, inside strokes (3 px in) and on bare papyrus (10 px and more away) of the same patch; ink less bare, mean and standard error over patches. Plant: bare papyrus whose height is mixed with another patch's (0, .5, 1). Also the size of h."""
import sys; src=open('LABS/inkphysics/code/t43_fit.py').read(); exec(src.split("if __name__=='__main__':")[0]); import time
BA=((4.3,8.5),(8.5,17.),(17.,34.)); DE=(4,8,14,20,28,38,50); t0=time.time()
def bp(A,ok,u,v,q): w=lambda s:ndi.gaussian_filter(np.where(ok,A,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); return w(u*.187*q)-w(v*.187*q)
def at(V,z): y,x=np.indices(z.shape); z=np.clip(z,0,len(V)-1.001); i=z.astype(int); return V[i,y,x]*(1-z+i)+V[i+1,y,x]*(z-i)
def cor(a,b): a,b=a-a.mean(),b-b.mean(); return float((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean()+1e-9))
def marks(V,f,ok,sels,q,um,depths):
    """-> for each sel: [bands, depths] likeness of the height with the greys beneath; [bands] log size of the height"""
    g=np.where(ok,f,0); s=ndi.gaussian_filter(np.where(ok,f,0),24*.187*q)/(ndi.gaussian_filter(ok*1.,24*.187*q)+1e-3); o2=ok&(ndi.gaussian_filter(ok*1.,3*q)>.75); G=[at(V,s-d/um) for d in depths]; R=[([],[]) for _ in sels]
    for u,v in BA:
        H=bp(g,ok,u,v,q); B=[bp(x,ok,u,v,q) for x in G]
        for r,sl in zip(R,sels): k=sl&o2; r[0].append([cor(H[k],b[k]) for b in B] if k.sum()>200 else [np.nan]*len(depths)); r[1].append(np.log(H[k].std()*um+1e-6) if k.sum()>200 else np.nan)
    return [(np.array(a),np.array(b)) for a,b in R]
if __name__=='__main__':
    out={'fine':[],'coarse':[]}; keep=None; plant=[]
    for l in S:
        d=np.load(M.pf(l)); c=f'{CA}/{os.path.basename(M.pf(l))}'
        if not os.path.exists(c): continue
        z=np.load(c); F=d['F2']; h,w_=F.shape[1]//2*2,F.shape[2]//2*2; V=SF.binned(F[:,:h,:w_].astype(np.float32)); mid=54.-z['sh'][0]*9.362/2.399; top,bot=SF.faces(V,68.,mid); ok=np.isfinite(top)&(bot<V.shape[0]-12)&(top>4)&(bot-top>10); lab=z['lab'][:V.shape[1],:V.shape[2]]; q=9.362/4.798; ink=ndi.distance_transform_edt(lab==1)>3*q; bare=(lab==0)&(ndi.distance_transform_edt(lab!=1)>10*q); r=marks(V,bot,ok,(ink,bare),q,2.399,DE); out['fine'].append(r)
        if keep is not None and keep[0].shape==bot.shape:
            for a in (.5,1.): f2=(1-a)*np.where(ok,bot,0)+a*(np.where(keep[1],keep[0],0)); o2=ok&keep[1]; s_=lambda A,o:ndi.gaussian_filter(np.where(o,A,0),24*.187*q)/(ndi.gaussian_filter(o*1.,24*.187*q)+1e-3); f2=s_(bot,ok)+(1-a)*(np.where(ok,bot,0)-s_(bot,ok))+a*(np.where(keep[1],keep[0],0)-s_(keep[0],keep[1])); plant.append((a,marks(V,f2,o2,(bare,),q,2.399,DE)[0][0]-r[1][0]))
        keep=(bot,ok); C=d['C'].astype(np.float32); t_,b_=SF.faces(C,78.,7.5+.0,reach=6,blur=(.5,.6,.6)); ok=np.isfinite(t_)&(b_<len(C)-2)&(b_-t_>2); L=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; ink=ndi.distance_transform_edt(L==1)>3; bare=(L==0)&(ndi.distance_transform_edt(L!=1)>10); mid=len(C)/2; t_,b_=SF.faces(C,78.,mid,reach=6,blur=(.5,.6,.6)); ok=np.isfinite(t_)&(b_<len(C)-2)&(b_-t_>2); out['coarse'].append(marks(C,b_,ok,(ink,bare),1.,9.362,(0,9,19,28,37)))
    for k,R in out.items():
        D=[(a[0]-b[0],a[1]-b[1],b[0]) for a,b in R]; n=len(D); dp=DE if k=='fine' else (0,9,19,28,37); print(f'\n{k} scan, {n} patches; likeness of the face\'s height with the grey beneath, um under the smoothed face:',*[f'{x:13d}' for x in dp])
        for j,(u,v) in enumerate(BA):
            A=np.array([x[0][j] for x in D]); B=np.array([x[2][j] for x in D]); s=np.array([x[1][j] for x in D]); m=np.nanmean(A,0); e=np.nanstd(A,0,ddof=1)/np.sqrt(np.isfinite(A).sum(0)); print(f'  waves {u*9.362:4.0f} to {v*9.362:4.0f} um  bare',' '.join(f'{x:+.2f}         ' for x in np.nanmean(B,0))); print('                   ink less bare',' '.join(f'{x:+.3f}+-{y:.3f}' for x,y in zip(m,e)),f'| size of the height, log {np.nanmean(s):+.2f}+-{np.nanstd(s,ddof=1)/np.isfinite(s).sum()**.5:.2f}')
    for a in (.5,1.): print(f'\nplant, fine scan: bare height mixed with a strange one by {a}:'); X=np.array([p for x,p in plant if x==a]); [print('    ',' '.join(f'{x:+.3f}' for x in np.nanmean(X[:,j],0))) for j in range(3)]
    print(f'{time.time()-t0:.0f}s')
