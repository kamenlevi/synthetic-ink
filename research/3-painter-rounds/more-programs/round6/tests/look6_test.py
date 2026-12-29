""""""
import sys, json, time, hashlib, resource, importlib.util as iu, numpy as np, cv2; cv2.setNumThreads(1); T=time.time(); s=sys.argv[1]; R='LABS/'; H=f'{R}/round6'; tabf=sys.argv[2] if len(sys.argv)>2 else f'{H}/tables/MIXTEST_{s}.json'; md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest()
def load(n,p): q=iu.spec_from_file_location(n,p); m=iu.module_from_spec(q); q.loader.exec_module(m); return m
L=load('look6',f'{H}/look6.py'); tm=md(tabf); t=L.table(tabf,tm); fails=[]
def say(q,ok,more=''): print(f'{s} {q}:','PASS' if ok else 'FAIL',more,flush=True); ok or fails.append(q)
u=np.array([L.mix(t,k) for k in range(920500,924500)]); say('(1) shares of the two ends as filed',abs((u==0).mean()-t['p0'])<.03 and abs((u==1).mean()-t['p1'])<.03,f'm = 0 {(u==0).mean():.3f}, m = 1 {(u==1).mean():.3f}, between mean {u[(u>0)&(u<1)].mean():.2f}')
M=np.load(f'{R}/fine/big/FM_clear{s}.npz'); sd=M['sd']; A=np.load(f'{R}/fine/big/F_clear{s}.npy',mmap_mode='r'); XS,YS=(-7,-5,-3,-1,1,3,5,7,11),(1,.833,.769,.667,.583,.500,.389,.269,0); pick={v:next(k for k in range(920500,924500) if (L.mix(t,k)==v if v in (0,1) else .4<L.mix(t,k)<.6)) for v in (0,1,.5)}; a_,b_=(load('m'+q,t[q]['path']) for q in 'ab'); c=dict(end0=True,end1=True,mid=True,out=True,emp=True,rep=True); D={0:[],1:[],.5:[]}
for i in range(0,len(sd),max(len(sd)//40,1)):
    B=np.array(A[i,1]); K=sd[i]<=0; w=np.interp(sd[i],XS,YS); w[sd[i]>=11]=0; z=[m.paint(B,K,w,8,1.,i,tab=t[q]['tab'],tab_md5=t[q]['tab_md5']) for m,q in ((a_,'a'),(b_,'b'))]; o={v:L.paint(B,K,w,8,1.,i,tabf,tm,crop=k) for v,k in pick.items()}; h=L.mix(t,pick[.5])
    c['end0']&=np.array_equal(o[0],z[0]); c['end1']&=np.array_equal(o[1],z[1]); c['mid']&=np.allclose(o[.5],(1-h)*z[0]+h*z[1],atol=1e-9); c['out']&=not any(x[:,w==0].any() for x in o.values()); c['emp']&=not any(x[B==0].any() for x in o.values()); c['rep']&=np.array_equal(o[.5],L.paint(B,K,w,8,1.,i,tabf,tm,crop=pick[.5]))
    m=sd[i]<=-6
    if m.sum()>100: [D[v].append(x[:,m].mean(1)) for v,x in o.items()]
for q,n in (('end0','(2) m = 0 is look a, byte for byte'),('end1','(3) m = 1 is look b, byte for byte'),('mid','(4) between: the blend'),('out','(5) nothing outside the reach'),('emp','(6) nothing on empty scan px'),('rep','(7) same seeds, same bytes')): say(n,c[q])
for f,why in ((dict(t,side='B' if s=='A' else 'A'),'wrong side'),(dict(t,p0=.8,p1=.5),'shares over 1')):
    p=f'{H}/tests/_bad.json'; json.dump(f,open(p,'w'))
    try: L.table(p,md(p)); bad=False
    except AssertionError: bad=True
    say(f'(8) refuses: {why}',bad)
import os; os.remove(f'{H}/tests/_bad.json')
for v in D: print(f'{s} grey added 6 px or more inside, m = {v}:',np.mean(D[v],0).round(1).tolist())
print(f'{s} DONE {"ALL PASS" if not fails else "FAILS "+str(fails)}; {time.time()-T:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB')
sys.exit(1 if fails else 0)
