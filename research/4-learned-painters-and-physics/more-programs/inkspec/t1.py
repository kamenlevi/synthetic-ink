from build import *; import time, resource
S,J=letters(); lib=Lib(S,J); t=time.process_time(); T=learn(S,J[:16],True); print('learn on',T['n'],round(time.process_time()-t,1),'s; d ratios',T['lam_d'][:6].round(2),'v',T['lam_v'][:6].round(2),flush=True)
i=J[0]
for n,f in (('pieces8',lambda:pieces(S,lib,i,8,np.random.default_rng(1))),('pieces64',lambda:pieces(S,lib,i,64,np.random.default_rng(1))),('setk',lambda:setk(T['v'],*get(S,i)[:2],300)),('links',lambda:links(get(S,i)[0],S.sd[i]<=0)),('am',lambda:amounts(get(S,i)[0],S.sd[i]<=0,get(S,i)[1],(S.sd[i]<=0)&BOX))):
    t=time.process_time(); r=f(); print(n,round(time.process_time()-t,2),'s', r[2] if n[:2]=='pi' else '',flush=True)
print('peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9)
