"""lab ink139 fetch1.py: small public files for the cause of the shift: meshes (old and -t2) on the 9.362 um scan of the 14 training pieces of 0139, transforms r1 / r2 and, for one piece, the 2.399 um mesh. Read as data only."""
import sys, os, json; sys.path.insert(0,'LABS/ink139/code'); from s3 import *; from concurrent.futures import ThreadPoolExecutor as T
P='LABS/ink139/pub'; S=json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments']
L=[l.split('\t')[0] for l in open('LABS/checks/work/ext2b/LIST_764.tsv')][1:]
W={w['win']:w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}
seg={W[w]['seg'] for w in L}; J=[]; D={}
for s in S:
    if s['sample']=='PHerc0139' and s['split']=='TRAIN' and s['seg'] in seg:
        D[s['seg']]=s['long']; b=f"PHerc0139/segments/{s['long']}/"
        for t in ('','-t2'): J+=[(b+f"mesh/{s['seg']}-on-PLACE-9.362um{t}.tifxyz/{f}",f"{s['seg']}/m9{t}_{f}") for f in ('x.tif','y.tif','z.tif','meta.json')]
        J+=[(b+f"mesh/{s['seg']}-on-{v}.tifxyz/meta.json",f"{s['seg']}/{n}_meta.json") for v,n in (('PLACE-2.399um','m24'),('PLACE-1.129um','m1'),('PLACE-1.129um-t2','m1-t2'))]
        J+=[(s['sv'].rstrip('/')+'/0/.zarray',f"{s['seg']}/sv9.json"),(s['sv'].rstrip('/')+'/.zattrs',f"{s['seg']}/sv9_attrs.json"),(b+'surface-volumes/1.129um-0.22m-59keV-volume-PLACE-L1.zarr/0/.zarray',f"{s['seg']}/sv1.json")]
t='PHerc0139/transforms/'; J+=[(t+f'{a}-{r}/fit/transform.json',f'T_{n}_{r}.json') for a,n in (('PLACE-to-PLACE','24to9'),('PLACE-to-PLACE','1to24')) for r in ('r1','r2')]
s='PLACE'; J+=[(f"PHerc0139/segments/{D[s]}/mesh/{s}-on-PLACE-2.399um.tifxyz/{f}",f"{s}/m24_{f}") for f in ('x.tif','y.tif','z.tif')]
def g(j):
    p=f'{P}/{j[1]}'; os.makedirs(os.path.dirname(p),exist_ok=True)
    if os.path.exists(p): return None
    try: b=get(j[0]); open(p,'wb').write(b); return len(b)
    except Exception as e: return j[1]+' '+repr(e)
R=list(T(12).map(g,J)); print(len(J),'files',sum(r for r in R if isinstance(r,int))/1e6,'MB'); print([r for r in R if isinstance(r,str)]); json.dump(D,open(f'{P}/PIECES.json','w'))
