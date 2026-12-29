import sys; sys.path.insert(0,'code'); import numpy as np,noise as NZ
z=np.load('out/PAG.npz'); n=128; w=np.hanning(n+2)[1:-1]; W=w[:,None,None]*w[None,:,None]*w[None,None,:]; F=lambda v:np.fft.fftn((v-v.mean())*W); f=np.fft.fftfreq(n); fz,fy,fx=np.meshgrid(f,f,f,indexing='ij'); r=np.hypot(fy,fx); R=np.sqrt(r*r+fz*fz); e=np.array([0,.02,.04,.06,.08,.1,.13,.16,.2,.25,.3,.35,.4,.45,.5]); I=np.digitize(R,e)-1
A={k:0 for k in ('00','55','11','10','50','15')}
for t in ('72_24_24','100_26_30','130_17_32'):
    a,b,c=F(z['0_'+t]),F(z['50_'+t]),F(z['1000_'+t])
    for k,(p,q) in {'00':(a,a),'55':(b,b),'11':(c,c),'10':(c,a),'50':(b,a),'15':(c,b)}.items(): v=(p*np.conj(q)).real; A[k]=A[k]+np.array([v[I==i].sum() for i in range(len(e)-1)])
m=(e[1:]+e[:-1])/2; H10=A['10']/A['00']; H50=A['50']/A['00']; c10=A['10']/np.sqrt(A['11']*A['00']); c50=A['50']/np.sqrt(A['55']*A['00'])
print('wave number (1/px) ',*[f'{v:7.3f}' for v in m]); print('likeness 1000 / 0  ',*[f'{v:7.3f}' for v in c10]); print('likeness 50 / 0    ',*[f'{v:7.3f}' for v in c50]); print('filter 1000 / 0    ',*[f'{v:7.4f}' for v in H10]); print('filter 50 / 0      ',*[f'{v:7.4f}' for v in H50])
for db in (1000,): h=NZ.filt(m,db); print('formula 1000       ',*[f'{v:7.4f}' for v in h]); print('measured / formula ',*[f'{v:7.3f}' for v in H10/h/(H10[0]/h[0])])
h=NZ.filt(m,50.); print('formula 50, unsharp 4',*[f'{v:6.3f}' for v in h]); h=1/(1+np.pi*12.39842/113e10*1.192*50*m**2/NZ.D**2); print('formula 50, none    ',*[f'{v:7.3f}' for v in h])
