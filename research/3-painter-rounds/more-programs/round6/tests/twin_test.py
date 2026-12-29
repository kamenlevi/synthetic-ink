"""twin_test.py SIDE: dv6b.py's bare twin, on small.py's six real windows (its own loading lines are run as they stand, up to 'import gc'). A made-up pasted look: SEAMS (a pattern of 16 px blocks, all layers) + INK (10 grey, layers 7-11); its bare() gives the seams alone.
(1) a look without bare(): dv6b = dv.py byte for byte. (2) where one view says ink and the other blank, the two views differ by the ink alone. (3) control: without the twin the seams give the ink away, so (2) can fail. (4) nothing else moves: labels, spots, letters. No reader, no score. Draws k 924600-924640."""
import sys,os,json; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src=open(f'{H}/tests/small.py').read(); os.environ['DV6']=f'{H}/dv6b.py'; sys.argv=['small.py',sys.argv[1]]; __file__=f'{H}/tests/small.py'; exec(compile(src[:src.index('import gc\n')],'small-head','exec'))
import tempfile,shutil; T=tempfile.mkdtemp(dir=f'{H}/tests'); Q=load('dv6',f'{H}/dv.py'); body='''import numpy as np
def table(p,m): return {}
def seam(K,w,seed): g=np.random.default_rng(seed); q=np.kron(g.integers(-12,13,(17,10,10)),np.ones((16,16))); return q*w
def paint(B,K,w,s,k,seed,tab,tab_md5): O=seam(K,w,seed); O[7:12]+=10*w; return O*1.
'''; two='def bare(B,K,w,s,k,seed,tab,tab_md5): return seam(K,w,seed)*1.\n'
def look(n,txt): f=f'{T}/{n}.py'; open(f,'w').write(txt); j=f'{T}/{n}.json'; open(j,'w').write('{}'); return dict(Ci=dict(path=f,md5=md(f),tab=j,tab_md5=md(j)))
try:
    A,B_=look('nobare',body),look('withbare',body+two); mixf=f'{H}/tables/MIXTEST_{side}.json'; L6=dict(Ci=dict(path=f'{H}/look6.py',md5=md(f'{H}/look6.py'),tab=mixf,tab_md5=md(mixf))); pg=D5['r5page']; wh=dict(pg,Pg=dict(pg['Pg'],whole=[1500,12500],cap=2500,capb=2500)); ink0=dict(D5['r5page']); eqv=lambda x,y: all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(x[:5],y[:5])); c=(slice(16,144),)*2
    for n,D in (('r5page',pg),('r6whole',wh)):
        ks=range(924600,924608); ok=all(eqv(a[0],b[0]) for q in ({},L6,A) for a,b in zip(run(Q,dict(D,**q),ks),run(N,dict(D,**q),ks))); say(f'(1) {n}: looks without bare() (none, look6, made-up): dv6b = dv.py byte for byte',ok,'3 x 8 pairs')
        def gaps(E):
            o=[]; i=[]
            for z,e in E:
                for v in (0,1):
                    m=(z[2+v]==1)&(z[3-v]==0); W=np.zeros((160,160))          # W: the ink's own edge fade at each px, summed over this view's letters
                    for q in e['letters']:
                        if (q[0]%2==v) if 'ID1' in e else ((0 if q[0]%2 else 1)==v): W+=N.w_dv((e['ID1'] if v else e['ID'])==q[0]//2 if 'ID1' in e else e['ID']==q[0],q[5]['g'],X15)
                    if not m.any(): continue
                    u=[np.asarray(e[q],float)[(slice(None),)+c][:,m] for q in ('ua','ub')]; B0=np.asarray(e['B'],float)[(slice(None),)+c][:,m]; safe=((B0>30)&(B0<220)).all(0); d=(u[v]-u[1-v])[:,safe]; i.append((d[7:12]-10*W[c][m][safe]).ravel()); o.append(np.abs(np.delete(d,range(7,12),0)).ravel())
            return np.concatenate(i),np.concatenate(o)
        E1,E0=run(N,dict(D,**B_),range(924610,924626)),run(N,dict(D,**A),range(924610,924626)); i1,o1=gaps(E1); i0,o0=gaps(E0)
        say(f'(2) {n}: ink minus its blank twin is the ink alone',np.abs(i1).max()<=1.01 and abs(i1.mean())<.1 and o1.max()<=1.01,f'ink layers: 10 x the edge fade, off by {i1.mean():+.3f} on average and {np.abs(i1).max():.2f} at most (rounding to whole greys allows 1), other layers at most {o1.max():.0f} grey off, {len(i1)//5} px'); say(f'(3) {n}: control, without the twin the seams show',o0.max()>5,f'up to {o0.max():.0f} grey in layers with no ink')
        say(f'(4) {n}: labels, spots and letters are the same with and without the twin',all(np.array_equal(a[0][2],b[0][2]) and np.array_equal(a[0][3],b[0][3]) and a[1]['tyx']==b[1]['tyx'] and a[1]['w']==b[1]['w'] and [q[:5] for q in a[1]['letters']]==[q[:5] for q in b[1]['letters']] for a,b in zip(E1,E0)))
        say(f"(5) {n}: outside every stroke's reach nothing changes",all(np.array_equal(e[q][:,~(e['Sa']|e['Sb'])],e['B'][:,~(e['Sa']|e['Sb'])]) for _,e in E1 for q in ('ua','ub')))
finally: shutil.rmtree(T)
print(f'{side} DONE {"ALL PASS" if not fails else "FAILS "+str(fails)}; {time.time()-T0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB'); sys.exit(1 if fails else 0)
