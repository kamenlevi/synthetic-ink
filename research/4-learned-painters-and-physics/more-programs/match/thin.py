""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import clearink as I, cpaint as P, hashlib; from read_clear import Boot
s,tag=sys.argv[1:3]; M=np.load(f'{C2.OUT}/FM_{s}.npz'); K=M['K']; fn=f'{C2.OUT}/F_{s}.npy'; A=np.load(fn,mmap_mode='r'); off,sh=A.offset,A.shape[1:]; del A; sz=int(np.prod(sh)); f=f'{HERE}/out/T{tag}_{s}_all.json'; md=hashlib.md5(open(f,'rb').read()).hexdigest(); J=np.random.default_rng([900070,ord(s)]).permutation(len(K))[:100]; o=[]; dp=[]
for i in J:
    B=np.fromfile(fn,np.uint8,sz,offset=off+int(i)*sz).reshape(sh)[1]; sd=I.signed(K[i]); m=sd<=-2; m=m if m.sum()>=40 else sd<=0; w=P.weight(sd); a=np.clip(np.rint(B+I.paint(B,K[i],w,8,1.,int(i),f,md)),0,255); t=np.clip(np.rint(B+C2.today(B.astype(np.float32),K[i],sd,8)),0,255); r=[]
    for v in (B,a,t): x=np.moveaxis(v,0,-1).astype(np.float32); r.append(np.r_[.5*np.log((((x-P.G(x,2.))[m])**2).mean(0)[8:13].mean()),x[m].mean(0)[8:13].mean()])
    o.append(np.stack(r)); dp.append(-sd.min())
o=np.stack(o); b=Boot(M['place'][J]); print(s,'faint outlines: deepest px inside, median %.1f, 90 %% %.1f'%(np.median(dp),np.quantile(dp,.9)))
for nm,k in (('new paint',1),('DVA4 rule',2)): print('  ',nm,'fine %+.3f [%+.3f, %+.3f]'%b(o[:,k,0]-o[:,0,0])[:3],'brightness %+.2f [%+.2f, %+.2f]'%b(o[:,k,1]-o[:,0,1])[:3])
