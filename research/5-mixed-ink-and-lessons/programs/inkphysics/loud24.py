"""loud24.py : A LOOK, no word: WHAT MAKES A STROKE'S SKIN LOUD? In the test page's answers real ink's skin is as loud on one bare host as on the other (alike .84), so its loudness belongs to the stroke. Here: numbers of the change itself (skin on the host less the untouched host, inside the outline, planes counted from the host's face), stroke by stroke, against that loudness; the same for my plates and their torn-out twins, whose loudness changes with the lot."""
import sys,json,os; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,form4 as A,choose10 as C0,skin22 as S,pair23 as P; from scipy import ndimage as ndi,stats
H=F.H; gs=ndi.gaussian_filter; z=np.load(f'{H}/big/SKIN22_AT.npz'); k0,Ms=z['k'],z['m']; v0=np.load(f'{H}/big/SKIN22_PACK.npz')['v']; g0=A.lo(np.load(f'{H}/big/SKIN22_ANE.npz')['p']); k1=np.load(f'{H}/big/PAIR23_AT.npz')['k']; v1=np.load(f'{H}/big/PAIR23_PACK.npz')['v']; g1=A.lo(np.load(f'{H}/big/PAIR23_ANE.npz')['p']); D=P.donors()
at0=lambda n,a:np.flatnonzero((k0[:,0]==n)&(k0[:,1]==a))[0]; at1=lambda n,a:np.flatnonzero((k1[:,0]==n)&(k1[:,1]==a))[0]
def numbers(v,u,m):
    """v: crop with a skin, u: untouched, both [16,128,128]; m [128,128]: the outline -> plain numbers of the change and of what is left to see"""
    V,U_=np.pad(v,((0,1),(0,0),(0,0)),mode='edge').astype(np.float32),np.pad(u,((0,1),(0,0),(0,0)),mode='edge').astype(np.float32); f,g=F.flat(np.pad(u,((0,1),(16,16),(16,16)),mode='edge'))[:2]; f=f[16:144,16:144]; e=ndi.binary_erosion(m,iterations=2); pl=lambda X:F.cubic(X,(f[None]-np.arange(-2,6)[:,None,None]).astype(np.float32)); a,b=pl(V),pl(U_); d=a-b; hp=lambda X,s1,s2:gs(X,(0,s1,s1))-gs(X,(0,s2,s2)); s=lambda X:X[:,e]
    band=lambda X:[float(np.sqrt((s(hp(X,lo,hi))[1:5]**2).mean())) for lo,hi in ((0,1.2),(1.2,2.4),(2.4,4.8),(4.8,9.6),(9.6,19.))]; ba,bb,bd=band(a),band(b),band(d)
    O={'grey added, all depths':float(s(d).sum(0).mean()),'grey at 1-2 px':float(s(d)[3:5].mean()),'grey at 3-4 px':float(s(d)[5:7].mean()),'grey outside (-2,-1)':float(s(d)[0:2].mean())}
    for q,lb in enumerate(('to 20 um','20-45','45-90','90-180','180-350')): O[f'change, waves {lb}']=bd[q]; O[f'what is seen, {lb}, against untouched']=float(np.log(ba[q]/bb[q]))
    lv=gs(a[2:5].mean(0),1.2); O['skewness of grey']=float(stats.skew(lv[e])); r=np.sqrt(gs(hp(a,0,3.)[1:5]**2,(0,5,5)).mean(0)); r0=np.sqrt(gs(hp(b,0,3.)[1:5]**2,(0,5,5)).mean(0)); O['calmest tenth of the places']=float(np.log(np.percentile(r[e],10)/np.percentile(r0[e],10))); O['likeness of planes 0 and 2']=float(np.corrcoef(hp(a,0,3.)[2][e],hp(a,0,3.)[4][e])[0,1]-np.corrcoef(hp(b,0,3.)[2][e],hp(b,0,3.)[4][e])[0,1]); O['px of ink']=float(m.sum()); return O
sets={'real skin':[],'mine':[],'torn':[],'none':[],'relief only':[],'density only':[]}; T={}
for n,_,i in k0[k0[:,1]==0]:
    m=Ms[n][16:144,16:144]
    for h in (0,1):
        u=v0[at0(n,20+h)]; l0=C0.seen(g0[at0(n,20+h)],Ms[n],False)
        for t,a in (('real skin',22),('relief only',24),('density only',26)): x=at0(n,a+h); sets[t].append((int(i),h,C0.seen(g0[x],Ms[n],False)-l0,numbers(v0[x],u,m)))
        for t,a in (('mine',60),('torn',64),('none',62)): x=at1(n,a+h); sets[t].append((int(i),h,C0.seen(g1[x],Ms[n],False)-l0,numbers(v1[x],u,m)))
K=list(sets['mine'][0][3]); print('likeness (by rank) of each number with the loudness; mean of the number\n'+' '*46+''.join(f'{t:>22s}' for t in sets)+'   real skin, a stroke')
for q in K:
    row=''
    for t in sets: y=np.array([r[2] for r in sets[t]]); x=np.array([r[3][q] for r in sets[t]]); row+=f'{stats.spearmanr(x,y)[0]:+10.2f} ({x.mean():+8.2f}) '
    y=np.array([r[2] for r in sets['real skin']]).reshape(-1,2).mean(1); x=np.array([r[3][q] for r in sets['real skin']]).reshape(-1,2).mean(1); print(f'{q:44s}{row}  {stats.spearmanr(x,y)[0]:+.2f}')
y=np.array([r[2] for r in sets['real skin']]).reshape(-1,2).mean(1); o=np.argsort(-y); print('strokes, loudest first: '+', '.join(f'{sets["real skin"][2*j][0]}:{y[j]:+.2f} (grey {np.mean([sets["real skin"][2*j+h][3]["grey added, all depths"] for h in (0,1)]):+.0f})' for j in o))
json.dump({t:[(a,b,c,d) for a,b,c,d in v] for t,v in sets.items()},open('out/LOUD24.json','w'))
