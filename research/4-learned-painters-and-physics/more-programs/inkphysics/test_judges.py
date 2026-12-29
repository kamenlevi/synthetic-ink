"""test_judges.py: a KNOWN CASE for judge2.py and judge_take.py: made-up inner numbers and answers with a planted mark (what is planted stands in the first comment); its files are removed again."""
# a known case for both judges: real ink moves 1,360 numbers along u + w; the net reads w only; mr8 moves them along u + w, str along u, seam along v + w. Giving the tie back takes .6 from ink and seam, .05 from bare; the moved slide takes .05 from all.
import numpy as np,os,sys,subprocess,time; WHICH=sys.argv[1:] or ['judge_take','judge2']; H='LABS/inkphysics'; z=np.load(f'{H}/big/CARD/IN.npz'); y=np.load(f'{H}/big/CARD/IN2.npz'); n=len(z['kind']); r=np.random.default_rng(0); u,v,w=r.standard_normal((3,1360))/1360**.5; R=r.standard_normal((n,36,1360)).astype(np.float32); ink=z['cells']==1; t=time.time()
for i in range(n):
    k,nm=str(z['kind'][i]),str(z['name'][i]); a,b=(1.2,1.) if k=='real' or nm=='mr8' else (1.2,0) if nm=='str' else (0,1.) if nm=='seam' else (0,0); R[i][ink[i]]+=(a*u+b*w).astype(np.float32)
    if nm=='seam': R[i][ink[i]]+=(1.2*v).astype(np.float32)
L=(R@w.astype(np.float32))*1.; m=len(y['i']); B=L[y['i']].copy(); arm=y['arm']
for k in range(m):
    i=y['i'][k]; hot=ink[i]&(str(z['kind'][i])=='real' or str(z['name'][i]) in ('seam','U2'))
    if arm[k]=='R2': B[k]-=.05+.55*hot
    if arm[k] in ('lr','ud','r180'): B[k]=(B[k]*.6+r.standard_normal(36)*.8); B[k]=(B[k].reshape(6,6)[:,::-1] if arm[k]=='lr' else B[k].reshape(6,6)[::-1] if arm[k]=='ud' else B[k].reshape(6,6)[::-1,::-1]).ravel()
    B[k]+=.05*r.standard_normal(36)
for a in range(0,n,100): np.savez(f'{H}/big/CARD/OUTfake_{a//100}.npz',rows=R[a:a+100].astype(np.float16),logit=L[a:a+100])
for a in range(0,m,100): np.savez(f'{H}/big/CARD/OUT2fake_{a//100}.npz',logit=B[a:a+100])
P=[subprocess.Popen([sys.executable,'-W','ignore','-B',f'{H}/code/{c}.py','fake'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=dict(os.environ,OMP_NUM_THREADS='1',MallocLargeCache='0')) for c in WHICH]
for c,p in zip(WHICH,P): o,e=p.communicate(); print('=====',c,'\n',o[-5200:],e[-700:],f'{time.time()-t:.0f}s',flush=True)
[os.remove(f'{H}/big/CARD/{f}') for f in os.listdir(f'{H}/big/CARD') if 'fake_' in f]
if os.path.exists(f'{H}/out/JUDGE2fake.npz'): os.remove(f'{H}/out/JUDGE2fake.npz')
