""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob, warnings; warnings.simplefilter('ignore'); import read_clear as R
USED=('a FINE','a MID','b band','b tilt','brightness, core','d FINE link','d MID link','g correlation','f tails','f dark tail','f skew','g patchiness of FINE','c coherence','e FINE'); L=[]; T=[]
for q in sys.argv[1:]:
    tag,name=q.split('='); c={}
    for s in 'AB':
        fs=sorted(glob.glob(f'{HERE}/out/M{tag}_{s}_*.npz')); 
        if not fs: continue
        p=[np.load(f) for f in fs]; Z={k:np.concatenate([z[k] for z in p]) for k in p[0].files}; P=R.props(Z); B=R.Boot(Z['place']); n=ok=ns=nk=0
        for k,v in P.items():
            r,d,g=B(v[:,0]-v[:,1]),B(v[:,4]-v[:,1]),B(v[:,0]-v[:,4]); i=r[1]<=d[0]<=r[2]; n+=1; ok+=i; shown=abs(r[3])>=3; ns+=shown; nk+=shown and i; L.append([k[0],k[1],s,name,*(f'{x:+.4f}' for x in (*r[:3],d[0],*g[:3])),f'{abs(g[0])/max(float(np.nanstd(v[:,1])),1e-9):.2f}','inside' if i else 'OUTSIDE','yes' if shown else 'no','set by us' if k[0].startswith(USED) else 'free',len(Z['place'])])
        T.append(f'{name:28s} side {s}: {ok} of {n} rows inside real\'s interval; of the {ns} where real differs from bare papyrus (|z| >= 3): {nk}')
L.sort(key=lambda r:(r[0],r[1],r[2])); open(f'{HERE}/GAPS.tsv','w').write('property\tlayers\tside\tversion\treal\treal_lo\treal_hi\tours\tgap\tgap_lo\tgap_hi\tgap_in_bare_spot_sd\tverdict\treal_differs_from_bare\tdial\tpatches\n'+''.join('\t'.join(map(str,r))+'\n' for r in L)); print('\n'.join(T))
