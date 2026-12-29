"""lab ink139 crops.py: lab fine's 0139 patches cut again, the same outline in four places. LIE | MOVED (scan-to-scan shift, whole px, one a window) | M88 (8, 8) | WRONG (MOVED mirrored). One set of bare spots for all four: bare under every version's labels, picked by lab fine's clear2.pick, so a difference between versions comes from the letter crop alone.
"""
import sys, json; sys.path[:0]=['LABS/ink139/code','LABS/fine/code']; import scroll as S; from clear2 import *; HERE='LABS/ink139'; VER=('LIE','MOVED','M88','WRONG')
def shifts(): return json.load(open(f'{HERE}/out/OFFSET_0139.json'))['windows']
def mv(t,a,b,fill):
    """content of t moved UP by a and LEFT by b px"""
    o=np.full_like(t,fill); H,W=t.shape; o[max(0,-a):min(H,H-a),max(0,-b):min(W,W-b)]=t[max(0,a):min(H,H+a),max(0,b):min(W,W+b)]; return o
def cut(K,N):
    M=dict(np.load('LABS/fine/big/FM_clearS.npz')); sh=shifts(); w0=M['win'].astype(str); keep=M['scroll'].astype(str)=='PHerc0139'; W={w:s for w,sc,m,s in S.windows() if sc=='PHerc0139'}; A=[]; X={v:[] for v in VER}; B=[]; drop={}
    for w in sorted(set(w0[keep]))[K::N]:
        s=W[w]; v=S.rows(f'{S.PK}/sv_{s[0]}.npy')(s[1]); t,Pp=S.tp(s); vz=(v==0).mean(0); d=dict(LIE=(0,0),MOVED=tuple(sh[w]['move']),M88=(8,8)); d['WRONG']=(-d['MOVED'][0],-d['MOVED'][1]); T={k:mv(t,*q,100) for k,q in d.items()}; free=~np.any([T[k]>=64 for k in VER],0)&Pp&(vz<.5)
        for i in np.flatnonzero(w0==w):
            sd=M['sd'][i]; ins=sd<=0; cy,cx=M['yx'][i][0]; z={k:(cy-d[k][0],cx-d[k][1]) for k in VER}
            if any(min(q)<C or max(q)>1024-C for q in z.values()): drop['border']=drop.get('border',0)+1; continue
            need=(sd<=FAR)&cen(PAD); u=pick(free,vz,need,cy,cx,np.random.default_rng([911390,int(i)]))
            if len(u)<3: drop['no bare']=drop.get('no bare',0)+1; continue
            sl=lambda a,b: (slice(a-C,a+C),slice(b-C,b+C)); e={k:sl(*z[k]) for k in VER}
            if max(vz[e[k]][ins&cen(BOX)].mean() for k in VER)>=.01: drop['holes']=drop.get('holes',0)+1; continue
            bad=np.zeros(sd.shape,bool)
            for k in VER: bad|=((T[k][e[k]]>=64)|~Pp[e[k]]|(vz[e[k]]>=.5))
            for a,b in u: q=sl(a,b); bad|=(T['LIE'][q]>=64)|(T['MOVED'][q]>=64)|~Pp[q]|(vz[q]>=.5)
            for k in VER: X[k].append(v[(slice(None),)+e[k]])
            B.append(np.stack([v[(slice(None),)+sl(a,b)] for a,b in u])); A.append(dict(i=i,sd=sd,bad=bad&~ins,yx=[z[k] for k in VER]+u,win=w,place=str(M['place'][i]),t=t[sl(cy,cx)],tmed=M['tmed'][i],zero=[vz[e[k]][ins].mean() for k in VER]))
    np.savez(f'{HERE}/big/P_{K}.npz',B=np.array(B,np.uint8),**{'X_'+k:np.array(X[k],np.uint8) for k in VER},**{k:np.array([a[k] for a in A]) for k in A[0]}); print(K,'patches',len(A),'dropped',drop,'peak GB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,2))
def join(N):
    Z=[np.load(f'{HERE}/big/P_{k}.npz') for k in range(N)]; o=np.argsort(np.concatenate([z['i'] for z in Z]))
    for k in ['X_'+v for v in VER]+['B']: a=np.concatenate([z[k] for z in Z])[o]; np.save(f"{HERE}/big/{'X_bare' if k=='B' else k}.npy",a); del a
    np.savez_compressed(f'{HERE}/big/META.npz',**{k:np.concatenate([z[k] for z in Z])[o] for k in ('i','sd','bad','yx','win','place','t','tmed','zero')}); print('joined',len(o),'patches',len(set(np.load(f'{HERE}/big/META.npz')['place'])),'places')
if __name__=='__main__':
    a=sys.argv[1:]; cut(int(a[1]),int(a[2])) if a[0]=='cut' else join(int(a[1]))
