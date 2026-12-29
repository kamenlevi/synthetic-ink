"""t30 for given films: likeness and texture seen from the face, painted less unpainted, on 5 bare windows"""
import sys,json; sys.path.insert(0,'code'); sys.argv=[sys.argv[0],'0']+sys.argv[1:]; exec(open('code/t30_u.py').read().split("CH={")[0]); CH={'grey':(0,17,0.),'w6':(34,17,0.),'w12':(51,17,0.),'like6':(85,16,.5),'like12':(101,16,.5)}
F=json.load(open(sys.argv[2])); idy,_=fast.pick(int(sys.argv[3]) if len(sys.argv)>3 else 4); O={q:[] for q in F}
real={'grey':[-2.1,-1.4,1.8,4.6,5.0],'w6':[-.121,-.124,-.114,-.067,-.020],'w12':[-.061,-.031,-.040,-.046,-.048],'like6':[-.028,-.036,-.041,-.025,-.002],'like12':[-.032,-.033,-.047,-.041,-.009]}
for i in idy:
    r=W[i]; V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); Bm=ndi.binary_erosion((b==0)&(V.min(0)>0),iterations=3); A,n=full(V); zb=geo(V); ok=(n>.9)&np.isfinite(zb)&(Bm.reshape(64,16,64,16).mean((1,3))>.95)
    for q,p in F.items(): d,_,_=ink.change(V,Bm,fast.tup(p),seed=i); Q=np.clip(np.rint(V+d),1,255); A2,_=full(Q); z2=geo(Q); O[q].append([bins(A2,z2,ok&np.isfinite(z2),*c)-bins(A,zb,ok,*c) for c in CH.values()])
print('u from -1.5 to 2.5 (face beyond the pair of layers)     '+'   '.join(f'{k:^29s}' for k in CH)); print(f'{"REAL":12s}'+'   '.join(' '.join(f'{x:+5.1f}' if k=='grey' else f'{x:+5.2f}' if k[0]=='w' else f'{x:+.3f}' for x in real[k]) for k in CH))
for q in F: m=np.nanmean(O[q],0)[:,3:8]; print(f'{q:12s}'+'   '.join(' '.join(f'{x:+5.1f}' if k=='grey' else f'{x:+5.2f}' if k[0]=='w' else f'{x:+.3f}' for x in m[j]) for j,k in enumerate(CH)))
