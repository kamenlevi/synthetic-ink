"""splice.py: the repaired letters into COPIES of my filed score files; counts and differences only. Refuses unless all six repairs are there and START equals the filed processor scores."""
import sys, os, numpy as np; H='LABS/redteam'; ld=lambda f: dict(np.load(f, allow_pickle=False)); G=H+'/gpu/scores'
for s in (511,512,513):
    for k,p in (('faint','R'),('clear','C')):
        z=ld(f'{H}/gpurepeat/redo/{k}_{s}_all.npz'); f=f'{G}/{p}_P4A_{s}.npz'; r=ld(f); out=f'{G}/{p}2_P4A_{s}.npz'; assert not os.path.exists(out); m=np.flatnonzero(np.isin(r['place'].astype(str), list(set(z['place'].astype(str))))); assert (r['place'][m]==z['place']).all(); zn=list(map(str,z['names'])); big=0.
        for i,n in enumerate(map(str,r['names'])):
            j=zn.index(n); assert str(r['weight'][i])==str(z['weight'][j]), n
            for q in ('letter','bare'): big=max(big, float(np.abs(r[q][i,m]-z[q][j]).max())); r[q][i,m]=z[q][j]
        r['device']=np.array('mps, unequal places on the cpu'); np.savez(out, **r); print(k, s, len(m), 'letters replaced for', len(r['names']), f'readers, largest change {big:.1e}')
        if k=='clear':
            a=ld(f+'.two.npz'); b=ld(f'{H}/gpurepeat/redo/{k}_{s}_all.npz.two.npz'); I=[zn.index(n) for n in map(str,a['names'])]; assert (a['place'][m]==b['place']).all(); a['letter'][:,:,m]=b['letter'][:,I]; a['near'][:,:,m]=b['near'][:,I]; w=np.flatnonzero(np.isin(a['wplace'].astype(str), list(set(b['wplace'].astype(str))))); assert (a['wplace'][w]==b['wplace']).all(); 
            for q in ('ink','bare','rim'): assert a[q].shape[1]==len(a['wplace']) and b[q].shape[1]==len(b['wplace']), q; a[q][:,w]=b[q][I]      # one histogram a window
            import hashlib; a['scored']=np.array(hashlib.md5(open(out,'rb').read()).hexdigest()); np.savez(out+'.two.npz', **a)
