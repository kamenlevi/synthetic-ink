"""quilt_test.py SIDE: 'real ink on new shapes' (0139 bank) inside round 6's painter, on small.py's six real windows (made-up strengths, which this look ignores). No reader, no score. Draws k 924700-924760.
(1) spots, letters and labels are r5page's. (2) at a px that is ink in one view and blank in the other, both views carry the same donor blocks: their difference is exactly paint() minus bare(), nothing else. (3) nothing outside the strokes' reach. (4) the same draw twice gives the same bytes. (5) report only: ink minus twin by the stroke's half width, layers 5 to 9; lab match's test had real outlines of 48 px and wider, a page has thinner ones. Printed for the judge: donor letters, and how often one block comes back."""
import sys,os,json; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src=open(f'{H}/tests/small.py').read(); os.environ['DV6']=f'{H}/dv6b.py'; sys.argv=['small.py',sys.argv[1]]; __file__=f'{H}/tests/small.py'; exec(compile(src[:src.index('import gc\n')],'small-head','exec'))
import collections,tempfile; MA='LABS/match'; BK=f'{MA}/BANK_0139_32.npz'; QM=f'{MA}/code/inkquilt.py'; tb=f'{H}/tables/QUILT139.json'; json.dump(dict(side='both',name='real ink on new shapes',module=QM,module_md5=md(QM),bank=BK,bank_md5=md(BK),block=32),open(tb,'w'),indent=1); print('table',md(tb),'module',md(QM)[:8],'bank',md(BK)[:8])
CI=dict(Ci=dict(path=f'{H}/look6q.py',md5=md(f'{H}/look6q.py'),tab=tb,tab_md5=md(tb))); pg=D5['r5page']; ks=range(924700,924730); E0,E1=run(N,pg,ks),run(N,dict(pg,**CI),ks); tt=run.t; T,mq=N.MODS['Ci'].table(tb,md(tb)); BKd=mq.bank(BK,md(BK)); c=(slice(16,144),)*2
say('(1) spots, letters and labels are r5page\'s',all(np.array_equal(a[0][2],b[0][2]) and np.array_equal(a[0][3],b[0][3]) and a[1]['tyx']==b[1]['tyx'] and a[1]['w']==b[1]['w'] and [q[:3] for q in a[1]['letters']]==[q[:3] for q in b[1]['letters']] for a,b in zip(E0,E1)),f'{len(E1)} pairs')
off=0; npx=0; gi=[]; cnt=collections.Counter(); don=np.load(BK)['donor']; rng=np.random.default_rng
for z,e in E1:
    B=np.asarray(e['B']); want=[np.zeros(B.shape),np.zeros(B.shape)]
    for g,area,q,k,sg,p_ in e['letters']:
        K=e['ID']==g; w=N.w_dv(K,p_['g'],X15); v=0 if g%2 else 1; want[v]+=mq.paint(B,K,w,sg,k,p_['ci'],BK,md(BK)); want[1-v]+=mq.bare(B,K,w,sg,k,p_['ci'],BK,md(BK))
    U=[np.clip(np.rint(B+q),0,255).astype(np.uint8) for q in want]; off+=not(np.array_equal(U[0],e['ua']) and np.array_equal(U[1],e['ub']))
    for v in (0,1): m=(z[2+v]==1)&(z[3-v]==0); npx+=int(m.sum()); gi.append((np.asarray(e['ua' if v==0 else 'ub'],float)-np.asarray(e['ub' if v==0 else 'ua'],float))[(slice(None),)+c][:,m].mean(1))
say("(2) both views = host + the module's own paint() and bare(), byte for byte",off==0,f'{npx} labelled twin px'); print(f'{side}     ink minus its blank twin a layer (grey):',np.mean(gi,0).round(1).tolist())
say("(3) nothing outside the strokes' reach",all(np.array_equal(e[q][:,~(e['Sa']|e['Sb'])],e['B'][:,~(e['Sa']|e['Sb'])]) for _,e in E1 for q in ('ua','ub')))
say('(4) the same draws again: the same bytes',all(all(np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(a[0][:5],b[0][:5])) for a,b in zip(E1[:6],run(N,dict(pg,**CI),range(924700,924706)))))
import cv2; HW=collections.defaultdict(list)
for z,e in E1:
    for g,area,q,k,sg,p_ in e['letters']:
        K=np.asarray(e['ID']==g); dt=cv2.distanceTransform(K.astype(np.uint8),cv2.DIST_L2,5); r=dt[dt>=cv2.dilate(dt,np.ones((3,3)))-1e-6]; r=r[r>1.5]
        if not len(r) or K.sum()<150: continue
        hw=float(np.median(r)); a,b=(('ua','ub') if g%2 else ('ub','ua')); d_=(np.asarray(e[a],float)-np.asarray(e[b],float))[5:10].mean(0); HW['<6' if hw<6 else '6-10' if hw<10 else '10-16' if hw<16 else '16-24' if hw<24 else '24+'].append((d_[K].mean(),d_[dt>=.6*dt.max()].mean()))
for q in ('<6','6-10','10-16','16-24','24+'): HW[q] and print(f'{side} (5) half width {q} px: {len(HW[q])} strokes, ink minus twin {np.mean([x[0] for x in HW[q]]):+.2f} grey over the stroke, {np.mean([x[1] for x in HW[q]]):+.2f} in its middle')
print(f'{side}     CPU s a pair {tt:.2f}; letters a pair {np.mean([len(e["letters"]) for _,e in E1]):.1f}')
rep=[]                    # how often one block comes back: the module's own choice, repeated on the page's strokes (its lines, only the choice)
import cv2
for z,e in E1:
    for g,area,q,k,sg,p_ in e['letters']:
        K=e['ID']==g; w=N.w_dv(K,p_['g'],X15); sd=mq.signed(K); use=(sd<6)&(w>0); ys,xs=np.nonzero(use); G=rng(p_['ci']); oy,ox=G.integers(0,32,2); P=34; t=np.pad(np.clip(sd,-8,6),P,mode='edge').astype(np.float32); u=np.pad(use,P)
        for y in range(ys.min()-oy,ys.max()+1,32):
            for x in range(xs.min()-ox,xs.max()+1,32):
                qq=(slice(y-2+P,y-2+P+36),slice(x-2+P,x-2+P+36)); i=G.integers(0,mq.NEAR)
                if not u[qq].any(): continue
                d_=np.abs(BKd['sd8']-cv2.resize(t[qq],(8,8),interpolation=cv2.INTER_AREA).ravel()).mean(1); j=np.argpartition(d_,mq.NEAR)[:mq.NEAR]; rep.append(int(j[np.argsort(d_[j])][i]))
cnt=collections.Counter(rep); print(f'{side}     FOR the judge: {len(rep)} blocks laid in {len(E1)} pairs; {len(cnt)} different ones of {len(don)}; from {len(set(don[list(cnt)]))} donor letters; one block at most {max(cnt.values())} times, the 1 % used most give {sum(sorted(cnt.values())[::-1][:max(len(don)//100,1)])/len(rep):.2f} of all')
print(f'{side} DONE {"ALL PASS" if not fails else "FAILS "+str(fails)}; {time.time()-T0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB'); sys.exit(1 if fails else 0)
