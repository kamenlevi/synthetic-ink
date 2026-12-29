"""known answers of the repair; differences only, no score. faint: START against DEV_P4A (processor), my arms against my own GPU run at the windows where no fault is known"""
import sys, os, glob, numpy as np; H='LABS/redteam/gpurepeat'; F='LABS/first_painters/loop/ft'; sys.path.insert(0, F); import ft2 as T, json
D=np.load(f'{T.Q.P4D}/devscores/DEV_P4A.npz'); ld=lambda f: np.load(f, allow_pickle=False); nm=lambda z: [str(x) for x in z['names']]; d=lambda a,i,ka,b,j,kb: max(np.abs(a[q][i][ka]-b[q][j][kb]).max() for q in ('letter','bare'))
for f in sorted(glob.glob(H+'/redo/*_all.npz')):
    k,s,_=os.path.basename(f)[:-4].split('_'); z=ld(f); pl=set(map(str,z['place'])); R=ld(f"{H}/../gpu/scores/{'R' if k=='faint' else 'C'}_P4A_{s}.npz"); O=ld(f"{F}/first/scores/F_P4A_{s}.npz" if k=='faint' else f"{F}/clear/scores/F_CLEAR_{s}.npz"); m=np.isin(R['place'].astype(str),list(pl)); assert m.sum()==len(z['place']) and (R['place'][m]==z['place']).all(); a=slice(None); out=[]
    if k=='faint': w=[str(x) for x in D['weight']]; out.append(f"START - DEV {d(z,0,a,D,w.index(str(z['weight'][0])),m):.1e}")
    else: out.append(f"START - my GPU run {d(z,0,a,R,nm(R).index('START'),m):.1e}")
    out+= [f"{n.split('_')[0]} - my GPU run {d(z,i,a,R,nm(R).index(n),m):.1e}" for i,n in enumerate(nm(z)) if n.startswith('DVA4.')]; o=nm(O)
    out+= [f"{os.path.basename(n).split('_')[0]} - PAINTERS's GPU run {d(z,i,a,O,o.index(os.path.basename(n)),m):.1e}" for i,n in enumerate(nm(z)) if 'r4' in n]; print(k,s,len(z['place']),'letters,',len(pl),'places |',' | '.join(out))
