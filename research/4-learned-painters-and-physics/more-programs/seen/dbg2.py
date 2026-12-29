import sys,time; r=int(sys.argv[1]); sys.argv=['x','none']; src=open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]; exec(src)
S=side()
for i in S.J[:2]:
    L=np.moveaxis(S.x(i)[0].astype(np.float32),0,-1); k=(S.sd[i]<=0)&BOX; t=time.time(); s=gauss(L,k,1,r); t=time.time()-t
    print('rounds',r,'sec',round(t,2),'| '+' | '.join(f"{b} strength {np.sqrt(np.diag(a2)/np.diag(a1)).min():.2f}-{np.sqrt(np.diag(a2)/np.diag(a1)).max():.2f} link gap {abs(np.corrcoef(part(L,b,k)[k].T)-np.corrcoef(part(s,b,k)[k].T)).max():.2f}" for b in SIZ for a1,a2 in [[np.cov(part(z,b,k)[k].T) for z in (L,s)]]))
