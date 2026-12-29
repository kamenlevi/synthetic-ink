"""lab ink139 read_fine.py: the filed read of the test page, C"""
import glob,json,numpy as np; H='LABS/ink139'; p=[dict(np.load(f)) for f in sorted(glob.glob(H+'/out/SF_?.npz'))]; Z={k:(np.concatenate([q[k] for q in p]) if k!='arms' else p[0][k]) for k in p[0]}; W={w['win']:w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; pl=np.array([W[w]['comp'] for w in Z['win'].astype(str)]); a=list(Z['arms'].astype(str)); P=Z['P']; g=np.random.default_rng(7); u,ix=np.unique(pl,return_inverse=True); BW=np.stack([np.bincount(g.integers(0,len(u),len(u)),minlength=len(u))[ix] for _ in range(4000)]).astype(float); one=np.ones(len(pl)); print(len(pl),'windows',len(u),'places'); S=Z['sig'].sum(0); print('label px that stay on the label after the move:',round(S[0]/S[1],3)); RO=[a.index(f'R{j}') for j in range(4)]
def r(arm,C,L,w):
    q=np.tensordot(w,P[:,arm][:,C],(0,0)).sum(0); s=q[:8].sum(0); o=q[17:19].sum(0); return .5*np.log((s[L].mean()/s[17])/(o[L].mean()/o[17]))
f=lambda v,b,c=95: f'{v:+.3f} [{np.percentile(b,50-c/2):+.3f}, {np.percentile(b,50+c/2):+.3f}]'
for nm,L in (('8-12',[8,9,10,11,12]),('4-7',[4,5,6,7]),('13-16',[13,14,15,16])):
    for cn,C in (('all',[0,1,2]),('5-10 px',[0]),('10-16 px',[1]),('over 16',[2])):
        R=lambda w: np.mean([r(i,C,L,w) for i in RO]); rb=np.array([R(w) for w in BW]); o=[]
        for k in ('MOVED','LIE','WRONG','PLANT'):
            i=a.index(k); b=np.array([r(i,C,L,w) for w in BW]); v=r(i,C,L,one); o.append(f'{k} {f(v-R(one),b-rb)}'+(f' (97.5 %: {f(v-R(one),b-rb,97.5)})' if k=='MOVED' else '')); 
            if k=='MOVED': m,mb=v,b
            else: o[-1]+=f' [- MOVED {f(v-m,b-mb)}]'
        print(f'layers {nm} width {cn}: '+' | '.join(o)+f' | rolled alone {f(R(one),rb)}')
