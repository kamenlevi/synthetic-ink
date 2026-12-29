import sys,time; what=sys.argv[1]; h=int((sys.argv+['0'])[2]); sys.argv=['x','none']; src=open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]; exec(src)
S=side(); q=tabs()
if what=='size':
    for i in S.J[:3]:
        n,V,full,k,Kc,cov=crops(S,i,q,2); D=dict(zip(n,V)); A=S.x(i); f=sum(D['in_'+a].astype(float)-A[1] for a in SIZ); e=abs(f-(D['own']-A[1].astype(float))); lo=np.any([D['in_'+a]==0 for a in SIZ],0)&(A[1]>0); hi=np.any([D['in_'+a]==255 for a in SIZ],0); print('letter',i,'host empty %.5f, a band arm at 0 %.5f, at 255 %.5f; worst mismatch elsewhere %.1f'%((A[1]==0).mean(),lo.mean(),hi.mean(),e[~lo&~hi].max()),flush=True)
else:
    cr=lambda C:C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    for i in S.J[2*h:2*h+2]:
        L=np.moveaxis(S.x(i)[0].astype(np.float32),0,-1); k=(S.sd[i]<=0)&BOX; t=time.time(); g=[gauss(L,k,e) for e in range(24)]; t=(time.time()-t)/24; o=[]
        for b in SIZ: c1=np.cov(part(L,b,k)[k].T); c2=np.mean([np.cov(part(z,b,k)[k].T) for z in g],0); r=np.sqrt(np.diag(c2)/np.diag(c1)); o.append(f'{b} x{r.min():.2f}-{r.max():.2f} link {abs(cr(c1)-cr(c2)).max():.2f}')
        print(i,'%.2f s a draw |'%t,' | '.join(o),flush=True)
