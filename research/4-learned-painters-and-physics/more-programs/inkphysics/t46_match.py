"""For scrolls without a fine scan: which numbers of the FIRST generator (coarse scan only) come closest to what the SECOND one (ink laid into the 2.4 um papyrus) does to the same coarse papyrus? Strokes of the host patches with cover .6 and more; likeness and size of the change, px by px and layer by layer (layers 4-13), inside the stroke."""
import sys,glob,itertools,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,ink
H='LABS/inkphysics'; S=[]
for f in sorted(glob.glob(f'{H}/big/HOST/*.npz')):
    z=np.load(f)
    if 'bad' in z.files: continue
    for v in range(3):
        if float(z[f'share{v}'])>.6 and z[f'm{v}'].sum()>2500: S.append((z['C'],z[f'm{v}'],z[f'V{v}'].astype(np.float32)-z['C'],float(z[f'share{v}'])))
S=S[:int(sys.argv[1])]; print(len(S),'strokes, mean cover %.2f'%np.mean([s[3] for s in S])); lay=np.s_[4:14]; out=[]
def tryit(p):
    a=b=c=0.; m1=np.zeros(17); m2=np.zeros(17)
    for C,m,D,_ in S: d,_,_=ink.change(C,m,dict(p,edge=1.3),0); x,y=d[lay][:,m].ravel(),D[lay][:,m].ravel(); a+=(x*y).sum(); b+=(x*x).sum(); c+=(y*y).sum(); m1+=d[:,m].mean(1); m2+=D[:,m].mean(1)
    return a/np.sqrt(b*c),a/b,m1/len(S),m2/len(S)
P=[dict(mass=m,depth=-d,soak=s,vary=0.,bind=b,cover=c) for m in (20.,35.,50.) for d in (.2,.6,1.) for s in (.3,.6) for b in (.6,.9) for c in (0.,.6)]
for p in P: r=tryit(p); out.append((r[0],r[1],p,r[2]))
out.sort(key=lambda t:-t[0]); print('likeness, factor for the best size, numbers'); [print(f'  {t[0]:.3f} x{t[1]:.2f}',{k:v for k,v in t[2].items() if k!='vary'}) for t in out[:8]]; print('change by layer 4-13, first :',out[0][3][lay].round(1).tolist()); print('                     second:',r[3][lay].round(1).tolist()); json.dump(out[0][2],open(f'{H}/out/MATCH1.json','w'))
