import sys,glob,json; sys.path.insert(0,'LABS/ink139/code'); import numpy as np, warnings; warnings.simplefilter('ignore'); H='LABS/ink139'
p=[dict(np.load(f)) for f in sorted(glob.glob(H+'/out/ST_?.npz'))]; Z={k:(np.concatenate([q[k] for q in p]) if k!='arms' else p[0][k]) for k in p[0]}; W={w['win']:w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; win=Z['win'].astype(str); pl=np.array([W[w]['comp'] for w in win]); seg=np.array([W[w]['seg'] for w in win]); arms=list(Z['arms'].astype(str)); OFF=json.load(open(H+'/out/OFFSET_0139.json')); print(len(win),'windows',len(set(pl)),'places',len(set(seg)),'pieces')
ED=[-99,-22,-16,-13,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,15,20,26,34]; g=np.random.default_rng(7); u,ix=np.unique(pl,return_inverse=True); BW=np.stack([np.bincount(g.integers(0,len(u),len(u)),minlength=len(u))[ix] for _ in range(2000)]).astype(float)
R=24; ax=np.arange(-R,R+1)
def sc(S,w): a=np.tensordot(w,S,(0,0)); return a[0]/np.maximum(a[1],1)-a[2]/np.maximum(a[3],1)
def best(m): i=np.unravel_index(np.nanargmax(m),m.shape); return ax[i[0]],ax[i[1]]
print('A. MOVES BY INK (px up, px left; score = label px minus px beside, grey)')
for li,nm in enumerate(('8-12','4-9')):
    for a,b in enumerate(('real','planted +4','rolled on bare')):
        S=Z['SC'][:,li*3+a]; m=sc(S,np.ones(len(win))); q=np.array([best(sc(S,w)) for w in BW[:400]]); i=best(m); at=lambda y,x: m[y+R,x+R]; print(f'  layers {nm} {b:14s} best {tuple(int(v) for v in i)} {m.max():+.2f} | as it lies {at(0,0):+.2f} | (9,9) {at(9,9):+.2f} | (-9,-9) {at(-9,-9):+.2f} (9,-9) {at(9,-9):+.2f} (-9,9) {at(-9,9):+.2f} | best move, places redrawn: up {np.percentile(q[:,0],(2.5,50,97.5))} left {np.percentile(q[:,1],(2.5,50,97.5))}')
        if a==0:
            D=np.array([sc(S,w)[[R+9,R]*1,[R+9,R]*1] for w in BW]); dd=D[:,0]-D[:,1]; print(f'      (9,9) minus as it lies {at(9,9)-at(0,0):+.2f} [{np.percentile(dd,2.5):+.2f}, {np.percentile(dd,97.5):+.2f}]'); 
            for s in sorted(set(seg)): k=(seg==s).astype(float); n=sc(S,k); o=OFF['pieces'][s]; print(f'      {s} {int(k.sum()):2d} win best {tuple(int(v) for v in best(n))} {n.max():+.2f} | at the scans\' move {n[R+round(o["dy"]),R+round(o["dx"])]:+.2f} lies {n[R,R]:+.2f} | scans say ({o["dy"]:.1f}, {o["dx"]:.1f})')
print('\nB. PROFILE ACROSS THE STROKE, grey above the ground 20-34 px outside; px weighted by window')
P=Z['P']; nb=len(ED)-1
def prof(a,c,L,w): q=np.tensordot(w,P[:,a,c],(0,0)); m=q[:,L].mean(1)/np.maximum(q[:,17],1); o=(q[17:19][:,L].mean(1).sum())/max(q[17:19,17].sum(),1); m=m-o; m[q[:,17]<300]=np.nan; return m
LS={'4-6':[4,5,6],'7-9':[7,8,9],'4-9':[4,5,6,7,8,9],'8-12':[8,9,10,11,12]}; one=np.ones(len(win)); RO=[i for i,a in enumerate(arms) if a[0]=='R']
for c,nm in enumerate(('half-width 5-10 px','10-16 px','over 16 px')):
    print(' ',nm,'| label px (thousand)',int(P[:,1,c,:9,17].sum()/1e3))
    for ln,L in LS.items():
        for a in (0,1,2,3): m=prof(a,c,L,one); print(f'    layers {ln:5s} {arms[a]:6s}',' '.join('  .  ' if not np.isfinite(x) else f'{x:+5.1f}' for x in m))
        z=np.nanmean([prof(a,c,L,one) for a in RO],0); print(f'    layers {ln:5s} rolled',' '.join('  .  ' if not np.isfinite(x) else f'{x:+5.1f}' for x in z))
    print('       px from edge   ',' '.join(f'{x:5d}' for x in ED[1:]))
    core=lambda a,w: (lambda q: q[:17]/max(q[17],1))(np.tensordot(w,P[:,a,c,:9 if c==0 else 8].sum(1),(0,0)))-(lambda q: q[:17]/max(q[17],1))(np.tensordot(w,P[:,a,c,17:19].sum(1),(0,0)))
    A,B=[np.array([core(a,w) for w in BW]) for a in (0,1)]; print('    whole stroke by layer LIE  ',core(0,one).round(1).tolist()); print('    whole stroke by layer MOVED',core(1,one).round(1).tolist()); n=np.mean([core(a,one) for a in RO],0); print('    rolled on bare             ',n.round(1).tolist())
    for ln,L in LS.items(): d=(B-A)[:,L].mean(1); f=lambda x: f'{np.percentile(x,2.5):+.1f}, {np.percentile(x,97.5):+.1f}'; print(f'    layers {ln}: LIE {core(0,one)[L].mean():+.2f} [{f(A[:,L].mean(1))}] MOVED {core(1,one)[L].mean():+.2f} [{f(B[:,L].mean(1))}] change {(core(1,one)-core(0,one))[L].mean():+.2f} [{f(d)}] WRONG {core(3,one)[L].mean():+.2f}')

print('\nC. LAYERS LINED UP WITH THE LABEL SCAN (each window moved by its own mesh offset, "layers" in OFFSET_0139.json): middle of the stroke by layer of the label scan')
n0=np.array([OFF['windows'][w]['layers'] for w in win]); A=np.arange(17)
def al(Q):
    """Q (win, ..., 18): sums by layer -> the same on the label scan's layers; outside = nan-safe by weight"""
    o=np.zeros(Q.shape[:-1]+(17,2))
    for i,n in enumerate(n0):
        f=A-n; lo=np.floor(f).astype(int); r=f-lo; k=(lo>=0)&(lo+1<=16)
        o[i][...,k,0]=Q[i][...,lo[k]]*(1-r[k])+Q[i][...,lo[k]+1]*r[k]; o[i][...,k,1]=Q[i][...,17:18]
    return o
for c,nm in enumerate(('half-width 5-10 px','10-16 px','over 16 px')):
    for a in (0,1): q=al(P[:,a,c,:9].sum(1)); g_=al(P[:,a,c,17:19].sum(1)); f=lambda w: (lambda u,v: u[:,0]/np.maximum(u[:,1],1)-v[:,0]/np.maximum(v[:,1],1))(np.tensordot(w,q,(0,0)),np.tensordot(w,g_,(0,0))); b=np.array([f(w) for w in BW]); print(f'  {nm:19s} {arms[a]:6s}',' '.join(f'{x:+5.1f}' for x in f(one)),'| peak layer',int(np.argmax(f(one)[3:14])+3),'95 %',np.percentile(b[:,3:14].argmax(1)+3,(2.5,97.5)),f'| peak {f(one)[3:14].max():.1f}')
