import sys; sys.path.insert(0,'LABS/ink139/code'); from s3 import *; from concurrent.futures import ThreadPoolExecutor as T
s='PHerc0139/segments/PLACE-w056_2026011514/'
K=[s+f'mesh/PLACE-on-{v}.tifxyz/meta.json' for v in ('PLACE-9.362um-t2','PLACE-9.362um','PLACE-2.399um','PLACE-1.129um-t2','PLACE-1.129um','PLACE-2.399um','PLACE-2.403um','PLACE-2.403um-t2')]
K+=[s+f'surface-volumes/{v}.zarr/{f}' for v in ('9.362um-1.2m-113keV-volume-PLACE','9.362um-1.2m-113keV-volume-PLACE-t2','1.129um-0.22m-59keV-volume-PLACE-L1','1.129um-0.22m-59keV-volume-PLACE-L1-t2','2.399um-0.22m-78keV-volume-PLACE') for f in ('.zattrs','0/.zarray')]
t='PHerc0139/transforms/'
K+=[t+x for x in ('PLACE-to-PLACE-r1/fit/transform.json','PLACE-to-PLACE-r1/provenance.json','PLACE-to-PLACE-r1/fit/transform.json','PLACE-to-PLACE-r2/pair.json','PLACE-to-PLACE-r2/final-review.json','PLACE-to-PLACE-r2/pair.json')]
K+=[t+'PLACE-to-PLACE-r2/fit/transform.json']
def g(k):
    try: return get(k)
    except Exception as e: return repr(e).encode()
for k,b in zip(K,T(8).map(g,K)): print('##',k.replace(s,''),'\n',b.decode()[:2600])
