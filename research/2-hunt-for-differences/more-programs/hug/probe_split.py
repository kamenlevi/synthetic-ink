import sys, os, json
LB='LABS/'; sys.path[:0]=[f'{LB}/tratio2',f'{LB}/tratio',f'{LB}/tplant',f'{LB}/efree']
import tr2 as T2
TR,E,np,cg5=T2.TR,T2.E,T2.np,T2.cg5
z,K=T2.load_letters('i',T2.LET_MD5['i'])
P=cg5.Pack(E.PACK,0,'train')
ws=sorted(set(int(w) for w in z['w']))
SP=json.load(open(E.SPLIT)); cells=SP['cells']
names=[P.names[w] for w in ws]
for c in cells:
    for part in cells[c]:
        v=cells[c][part]
        if not isinstance(v,(list,tuple)): continue
        s=set(v); n=sum(nm in s for nm in names)
        if n: print(c,part,n,'of',len(names))
sel=set(json.load(open(E.LIST_ea1))['windows']); print('in LIST_ea1',sum(n in sel for n in names))
import glob
c0=set(os.path.basename(f) for f in glob.glob(f'{LB}/efree/out/cache/EFW__*'))
c1=set(os.path.basename(f) for f in glob.glob(f'{LB}/tplant/out/cache/EFW__*'))
print('windows',len(ws),ws[:50])
for nm in ['T3__RP__1B__s131','T3__RP__1A__s121']:
    have=[w for w in ws if f'EFW__{nm}__{w}.npz' in (c0|c1)]; print(nm,'cache for',len(have),'of',len(ws))
print('letters',len(z['w']),'keys',list(z.keys()))
